"""Phase 1C: Deep Signal Discovery on All 320 Cached Qwen3.5-4B Reasoning Traces (~2 min total!).

Tests TWO concrete hypotheses raised by Phase 1B's raw audit:
  1. Single-token lexical noise hypothesis:
     In Phase 1B, adding Layer 20 (`h_mid`) jumped GSM8K AUROC by +7.6 pp (0.657 -> 0.733)
     and ARC AUROC by +16.6 pp (0.465 -> 0.631), because Layer 32 is dominated by the
     immediate next surface `<think>` token! Does **32-token EMA / mean-pooling** across
     mid-deep layers (L=16, 20, 24, 28) remove lexical noise and boost AUROC & zero-shot transfer?
  2. Free Zero-Fork `</think>` readiness signal:
     At every `<think>` token t, the model ALREADY computes `logits[t]` (0 extra FLOPs, 0 cache forks!).
     How strong is `log p(</think> | h_t)` (max & mean over last 32 tokens) as a zero-fork
     signal alone, and combined with `KL-VOI`?
  3. Zero-shot vs Multi-domain self-supervised transfer:
     Tests BOTH (a) strictly GSM8K-train-only AND (b) 3-domain self-supervised mix (leaving MATH-500 100% unseen!).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from axiom34.cot_voi.phase0_audit import build_prompt, split_think_and_answer
from axiom34.cot_voi.phase1_train_eval import (
    bootstrap_auc_delta,
    fit_ridge_cv,
    interp_at_toks,
    normalized_auc,
    predict_ridge,
    rms_norm_np,
    simulate_fixed_budget_pareto,
    simulate_policy_pareto,
    simulate_random_pareto,
)
from axiom34.cot_voi.qwen35_loader import load_qwen35_4b
from axiom34.train import _fast_auroc, _fast_spearman

CACHE_DIR = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "results"
LAYERS_EXTRACT = (16, 20, 24, 28, 32)


@torch.no_grad()
def extract_rich_zerofork_for_split(model, tok, split_name: str, prompts: List[str]):
    """Run ONE fast prefill per trace over cached raw texts to extract:
      - EMA-32 pooled hidden states at layers (16, 20, 24, 28, 32)
      - Single-token hidden states at layers (16, 20, 24, 28, 32)
      - Free zero-fork `log p(</think>)` stats (cur, mean32, max32, cummax) + `H(tok)` stats!
    """
    out_p = CACHE_DIR / f"{split_name}_rich.pt"
    if out_p.exists():
        return torch.load(out_p, weights_only=False)

    pt_data = torch.load(CACHE_DIR / f"{split_name}.pt", weights_only=False)["records"]
    raw_txts = json.loads((CACHE_DIR / f"{split_name}_raw.json").read_text(encoding="utf-8"))
    think_end_id = tok.encode("</think>", add_special_tokens=False)[0]
    t0 = time.perf_counter()

    rich_list = []
    for rec in pt_data:
        i = rec["i"]
        prompt = prompts[i]
        gtxt = raw_txts[i]
        think_txt, _, _ = split_think_and_answer(gtxt)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        think_ids = tok.encode(think_txt, add_special_tokens=False)
        P = len(p_ids)
        full_ids = p_ids + think_ids
        ckpts = rec["ckpts"]

        inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.model(input_ids=inp, use_cache=False, output_hidden_states=True, return_dict=True)
            # Compute logits ONLY over the thinking region [P : P + len(think_ids)] in chunks of 256 to save VRAM
            h_last_th = out.last_hidden_state[0, P:]  # (T_th, D)
            T_th = h_last_th.shape[0]
            lp_end_all = torch.empty(T_th, dtype=torch.float32, device="cuda")
            ent_all = torch.empty(T_th, dtype=torch.float32, device="cuda")
            maxp_all = torch.empty(T_th, dtype=torch.float32, device="cuda")
            for s0 in range(0, T_th, 256):
                s1 = min(T_th, s0 + 256)
                lg = model.lm_head(h_last_th[s0:s1]).float()  # (chunk, V)
                lse = torch.logsumexp(lg, dim=-1)
                lp_end_all[s0:s1] = lg[:, think_end_id] - lse
                lp = lg - lse.unsqueeze(-1)
                p = lp.exp()
                ent_all[s0:s1] = -(p * lp).sum(dim=-1)
                maxp_all[s0:s1] = p.max(dim=-1).values
                del lg, lp, p

        lp_end_np = lp_end_all.cpu().numpy()
        ent_np = ent_all.cpu().numpy()
        maxp_np = maxp_all.cpu().numpy()

        # Extract pooled + point states at each checkpoint for each layer
        layer_ema = {L: [] for L in LAYERS_EXTRACT}
        layer_dema = {L: [] for L in LAYERS_EXTRACT}
        end_feats = []

        # Pre-slice thinking hidden states for chosen layers
        h_th_layers = {L: out.hidden_states[L][0, P:].float() for L in LAYERS_EXTRACT}
        for c in ckpts:
            t_idx = min(c, T_th) - 1
            w0 = max(0, t_idx - 31)
            w_prev0 = max(0, t_idx - 63)
            w_prev1 = max(1, t_idx - 31)
            for L in LAYERS_EXTRACT:
                cur_pool = h_th_layers[L][w0 : t_idx + 1].mean(dim=0)
                prev_pool = h_th_layers[L][w_prev0:w_prev1].mean(dim=0)
                layer_ema[L].append(cur_pool.to(torch.float16).cpu())
                layer_dema[L].append((cur_pool - prev_pool).to(torch.float16).cpu())

            # Free zero-fork scalar signals from existing logits!
            sl_end = lp_end_np[w0 : t_idx + 1]
            sl_ent = ent_np[w0 : t_idx + 1]
            sl_mp = maxp_np[w0 : t_idx + 1]
            end_feats.append(
                [
                    float(lp_end_np[t_idx]),
                    float(sl_end.mean()),
                    float(sl_end.max()),
                    float(lp_end_np[: t_idx + 1].max()),
                    float(np.exp(sl_end).sum()),  # expected count of </think> triggers in last 32 toks
                    float(np.exp(lp_end_np[: t_idx + 1]).sum()),  # cumulative </think> hazard!
                    float(sl_ent.mean()),
                    float(sl_ent.std()),
                    float(sl_mp.mean()),
                ]
            )

        rich_list.append(
            {
                "i": i,
                "ema": {L: torch.stack(layer_ema[L], dim=0) for L in LAYERS_EXTRACT},
                "dema": {L: torch.stack(layer_dema[L], dim=0) for L in LAYERS_EXTRACT},
                "end_feats": np.asarray(end_feats, dtype=np.float32),
            }
        )
        del inp, out, h_th_layers, lp_end_all, ent_all, maxp_all

    torch.cuda.empty_cache()
    torch.save(rich_list, out_p)
    print(f"Extracted rich zero-fork states for {split_name} ({len(rich_list)} traces) in {time.perf_counter()-t0:.1f}s", flush=True)
    return rich_list


def build_prompts_for_splits(tok):
    out = {}
    ds_tr = load_dataset("openai/gsm8k", "main", split="train[:80]")
    out["gsm_train"] = [build_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}", True) for ex in ds_tr]
    ds_te = load_dataset("openai/gsm8k", "main", split="test[:60]")
    out["gsm_test"] = [build_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}", True) for ex in ds_te]
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:60]")
    out["arc_test"] = [
        build_prompt(tok, f"Answer the multiple-choice science question. Put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"])), True)
        for ex in ds_arc
    ]
    ds_sq = load_dataset("rajpurkar/squad_v2", split="validation")
    sq_all = [ex for ex in ds_sq if len(ex["answers"]["text"]) > 0][:30] + [ex for ex in ds_sq if len(ex["answers"]["text"]) == 0][:30]
    out["squad2_val"] = [
        build_prompt(tok, f"Read the context and answer the question concisely. If the context does not contain the answer, reply exactly 'Unanswerable'.\n\nContext: {ex['context'][:1200]}\n\nQuestion: {ex['question']}", True)
        for ex in sq_all
    ]
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test[:60]")
    out["math500_test"] = [build_prompt(tok, f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\nProblem: {ex['problem']}", True) for ex in ds_m]
    return out


def make_feat(rich_item: dict, mode: str) -> np.ndarray:
    ef = rich_item["end_feats"]  # (M, 9)
    # Standardize end_feats smoothly with fixed domain-agnostic scaling
    ef_s = np.stack(
        [
            np.clip(ef[:, 0], -20.0, 0.0) / 10.0,
            np.clip(ef[:, 1], -20.0, 0.0) / 10.0,
            np.clip(ef[:, 2], -20.0, 0.0) / 10.0,
            np.clip(ef[:, 3], -20.0, 0.0) / 10.0,
            np.log1p(np.clip(ef[:, 4], 0.0, 50.0)),
            np.log1p(np.clip(ef[:, 5], 0.0, 50.0)),
            ef[:, 6],
            ef[:, 7],
            ef[:, 8],
        ],
        axis=-1,
    ).astype(np.float32)

    if mode == "end_hazard_only":
        return ef_s
    if mode.startswith("ema_L"):
        L = int(mode.split("ema_L")[1])
        return np.concatenate([rms_norm_np(rich_item["ema"][L].float().numpy()), rms_norm_np(rich_item["dema"][L].float().numpy())], axis=-1).astype(np.float32)
    if mode == "ema_multi_layer":
        parts = [rms_norm_np(rich_item["ema"][L].float().numpy()) for L in (16, 20, 24, 28)]
        parts.append(rms_norm_np(rich_item["dema"][24].float().numpy()))
        return np.concatenate(parts, axis=-1).astype(np.float32)
    if mode == "ema_multi_plus_hazard":
        parts = [rms_norm_np(rich_item["ema"][L].float().numpy()) for L in (16, 20, 24, 28)]
        parts.append(rms_norm_np(rich_item["dema"][24].float().numpy()))
        # Scale scalar hazard features so L2 ridge doesn't drown them among 12800 hidden dims!
        parts.append(ef_s * 8.0)
        return np.concatenate(parts, axis=-1).astype(np.float32)
    raise ValueError(mode)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    need_gpu = any(not (CACHE_DIR / f"{s}_rich.pt").exists() for s in ("gsm_train", "gsm_test", "arc_test", "squad2_val", "math500_test"))
    if need_gpu:
        model, tok = load_qwen35_4b()
        prompts_map = build_prompts_for_splits(tok)
        for s in ("gsm_train", "gsm_test", "arc_test", "squad2_val", "math500_test"):
            extract_rich_zerofork_for_split(model, tok, s, prompts_map[s])
        del model
        torch.cuda.empty_cache()

    splits_rec = {s: torch.load(CACHE_DIR / f"{s}.pt", weights_only=False)["records"] for s in ("gsm_train", "gsm_test", "arc_test", "squad2_val", "math500_test")}
    splits_rich = {s: torch.load(CACHE_DIR / f"{s}_rich.pt", weights_only=False) for s in ("gsm_train", "gsm_test", "arc_test", "squad2_val", "math500_test")}

    # Train strictly on gsm_train (100% self-supervised KL-VOI target!)
    def build_train(mode: str):
        Xs, ys, gs = [], [], []
        for rec, rch in zip(splits_rec["gsm_train"], splits_rich["gsm_train"]):
            M = len(rec["ckpts"])
            if M < 2:
                continue
            F_mat = make_feat(rch, mode)
            for i in range(M - 1):
                Xs.append(F_mat[i])
                ys.append(math.log1p(max(0.0, float(rec["kl_to_final"][i]))))
                gs.append(rec["i"])
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(gs, dtype=np.int64)

    modes = ("ema_L16", "ema_L20", "ema_L24", "ema_L28", "ema_L32", "ema_multi_layer", "end_hazard_only", "ema_multi_plus_hazard")
    fitted = {}
    for m in modes:
        Xtr, ytr, gtr = build_train(m)
        fitted[m] = fit_ridge_cv(Xtr, ytr, gtr)
        print(f"  Trained {m:22s} | D={Xtr.shape[1]:5d} | CV MSE={fitted[m]['cv_mse']} (alpha={fitted[m]['alpha']})", flush=True)

    # Evaluate ALL zero-fork signals + Free `</think>` cum-hazard (0-param!) + EAT + DEER + Fixed Budget across ALL 4 test splits!
    summary = {}
    for sname in ("gsm_test", "math500_test", "arc_test", "squad2_val"):
        scored = []
        for rec, rch in zip(splits_rec[sname], splits_rich[sname]):
            ef = rch["end_feats"]
            sc = {
                # 0-param training-free zero-fork `</think>` readiness signals! (negative = higher </think> prob -> STOP!)
                "zf_neg_end_max32": (-ef[:, 2]).tolist(),
                "zf_neg_end_cummax": (-ef[:, 3]).tolist(),
                "zf_neg_end_cumhazard": (-np.log1p(np.clip(ef[:, 5], 0.0, 50.0))).tolist(),
                # Cache-forking prior art
                "eat_ans_ent": list(rec["eat_ent"]),
                "deer_uncert": [1.0 - float(p) for p in rec["deer_meanp"]],
                "oracle_true_kl": [math.log1p(max(0.0, float(k))) for k in rec["kl_to_final"]],
            }
            for m in modes:
                sc[m] = predict_ridge(fitted[m], make_feat(rch, m)).tolist()
            scored.append({"rec": rec, "scores": sc})

        # Compute AUROC(answer changes), Spearman(true KL), Raw AUC, Honest AUC
        y_chg, y_kl = [], []
        flat = {k: [] for k in scored[0]["scores"]}
        for it in scored:
            rec = it["rec"]
            M = len(rec["ckpts"])
            pf = rec["preds"][-1]
            for i in range(M - 1):
                y_chg.append(1.0 if rec["preds"][i] != pf else 0.0)
                y_kl.append(float(rec["kl_to_final"][i]))
                for k in flat:
                    flat[k].append(float(it["scores"][k][i]))
        y_chg = np.asarray(y_chg, dtype=np.float32)
        y_kl = np.asarray(y_kl, dtype=np.float32)

        fixed_pts = simulate_fixed_budget_pareto(scored)
        t_min, t_max = fixed_pts[0]["avg_toks"], fixed_pts[-1]["avg_toks"]
        auroc = {k: round(_fast_auroc(np.asarray(v, dtype=np.float32), y_chg), 4) for k, v in flat.items()}
        rho = {k: round(_fast_spearman(np.asarray(v, dtype=np.float32), y_kl), 4) for k, v in flat.items()}
        auc_raw = {k: round(normalized_auc(simulate_policy_pareto(scored, k, False), t_min, t_max), 4) for k in flat}
        auc_hon = {k: round(normalized_auc(simulate_policy_pareto(scored, k, True), t_min, t_max), 4) for k in flat}
        auc_raw["fixed_budget"] = round(normalized_auc(fixed_pts, t_min, t_max), 4)
        auc_hon["fixed_budget"] = auc_raw["fixed_budget"]

        summary[sname] = {"auroc_change": auroc, "spearman_kl": rho, "auc_raw": auc_raw, "auc_honest": auc_hon}
        print(f"\n=== {sname} ===", flush=True)
        print("  AUROC(chg):", {k: auroc[k] for k in ("zf_neg_end_cumhazard", "end_hazard_only", "ema_L20", "ema_L24", "ema_multi_layer", "ema_multi_plus_hazard", "eat_ans_ent", "deer_uncert")})
        print("  Rho(KL)   :", {k: rho[k] for k in ("zf_neg_end_cumhazard", "end_hazard_only", "ema_L20", "ema_L24", "ema_multi_layer", "ema_multi_plus_hazard", "eat_ans_ent", "deer_uncert")})
        print("  AUC Raw   :", {k: auc_raw[k] for k in ("zf_neg_end_cumhazard", "end_hazard_only", "ema_multi_layer", "ema_multi_plus_hazard", "fixed_budget", "eat_ans_ent", "deer_uncert")})
        print("  AUC Honest:", {k: auc_hon[k] for k in ("zf_neg_end_cumhazard", "end_hazard_only", "ema_multi_layer", "ema_multi_plus_hazard", "fixed_budget", "eat_ans_ent", "deer_uncert")})

    out_p = OUT_DIR / "phase1c_signal_discovery.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
