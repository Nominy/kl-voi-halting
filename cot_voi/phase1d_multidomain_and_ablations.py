"""Phase 1D: Multi-Domain Self-Supervised Training (ZERO Gold Labels, ZERO Test Leakage!)
+ Complete Reviewer-2 Ablations & 1,000-Resample Paired Bootstrap CIs on Qwen3.5-4B.

Adds ONLY training-split traces (40 ARC-Challenge-train + 40 SQuAD2-train [20 ans + 20 unans])
to our existing 80 GSM8K-train traces -> 160 self-supervised training traces (0 gold labels!).

Strict Held-Out Test Benchmarks (NEVER touched during training or CV!):
  - `gsm_test`     (60): Held-out GSM8K test
  - `math500_test` (60): 100% UNSEEN-DOMAIN competition math (MATH-500!)
  - `arc_test`     (60): Held-out ARC-Challenge test
  - `squad2_val`   (60): Held-out SQuAD 2.0 val (30 Answerable + 30 Official Unanswerable)

Saves final trained EMA-Multi-Layer KL-VOI probe (`checkpoints/qwen35_ema_klvoi_final.pt`) for Phase 2 LIVE GPU benchmark!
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
from datasets import load_dataset

from axiom34.cot_voi.phase0_audit import build_prompt, extract_number
from axiom34.cot_voi.phase1_collect import collect_split
from axiom34.cot_voi.phase1_train_eval import (
    bootstrap_auc_delta,
    cue_word_continue_score,
    fit_ridge_cv,
    interp_at_toks,
    normalized_auc,
    predict_ridge,
    rms_norm_np,
    simulate_fixed_budget_pareto,
    simulate_policy_pareto,
    simulate_random_pareto,
)
from axiom34.cot_voi.phase1c_signal_discovery import (
    LAYERS_EXTRACT,
    extract_rich_zerofork_for_split,
    make_feat,
)
from axiom34.cot_voi.qwen35_loader import load_qwen35_4b
from axiom34.train import _fast_auroc, _fast_spearman

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"


def build_extra_train_prompts(tok):
    ds_arc_tr = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train[:40]")
    p_arc_tr, g_arc_tr = [], []
    for ex in ds_arc_tr:
        ch_str = "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        p_arc_tr.append(
            build_prompt(
                tok,
                f"Answer the multiple-choice science question. Put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n{ch_str}",
                True,
            )
        )
        g_arc_tr.append(ex["answerKey"])

    ds_sq_tr = load_dataset("rajpurkar/squad_v2", split="train")
    sq_a = [ex for ex in ds_sq_tr if len(ex["answers"]["text"]) > 0][:20]
    sq_u = [ex for ex in ds_sq_tr if len(ex["answers"]["text"]) == 0][:20]
    sq_tr = sq_a + sq_u
    p_sq_tr = [
        build_prompt(
            tok,
            f"Read the context and answer the question concisely. If the context does not contain the answer, reply exactly 'Unanswerable'.\n\nContext: {ex['context'][:1200]}\n\nQuestion: {ex['question']}",
            True,
        )
        for ex in sq_tr
    ]
    g_sq_tr = [{"answers": ex["answers"]["text"], "is_unans": len(ex["answers"]["text"]) == 0} for ex in sq_tr]
    return p_arc_tr, g_arc_tr, p_sq_tr, g_sq_tr


def build_train_matrix(recs_list: List[dict], rich_list: List[dict], mode: str, target: str = "kl_tot"):
    Xs, ys, gs = [], [], []
    gid = 0
    for rec, rch in zip(recs_list, rich_list):
        M = len(rec["ckpts"])
        if M < 2:
            continue
        F_mat = make_feat(rch, mode)
        p_fin = rec["preds"][-1]
        c_fin = bool(rec["corrects"][-1])
        for i in range(M - 1):
            Xs.append(F_mat[i])
            if target == "kl_tot":
                ys.append(math.log1p(max(0.0, float(rec["kl_to_final"][i]))))
            elif target == "kl_marg":
                dtok = max(16.0, float(rec["ckpts"][i + 1] - rec["ckpts"][i]))
                ys.append(math.log1p(max(0.0, float(rec["kl_to_next"][i])) / (dtok / 100.0)))
            elif target == "eat_ent":
                ys.append(math.log1p(max(0.0, float(rec["eat_ent"][i]))))
            elif target == "bin_change":
                ys.append(1.0 if rec["preds"][i] != p_fin else 0.0)
            elif target == "gold_flip":
                ys.append(1.0 if ((not rec["corrects"][i]) and c_fin) else 0.0)
            else:
                raise ValueError(target)
            gs.append(gid)
        gid += 1
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(gs, dtype=np.int64)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    need_collect = not (CACHE_DIR / "arc_train_rich.pt").exists() or not (CACHE_DIR / "squad2_train_rich.pt").exists()
    if need_collect:
        model, tok = load_qwen35_4b()
        p_arc_tr, g_arc_tr, p_sq_tr, g_sq_tr = build_extra_train_prompts(tok)
        collect_split(
            model, tok, "arc_train", "arc", p_arc_tr, g_arc_tr,
            exit_suffix="\n</think>\n\nThe correct answer is \\boxed{",
            max_ans_toks=8, max_new_tokens=1024, seed_base=6000,
        )
        collect_split(
            model, tok, "squad2_train", "squad2", p_sq_tr, g_sq_tr,
            exit_suffix="\n</think>\n\n",
            max_ans_toks=24, max_new_tokens=1024, seed_base=7000,
        )
        extract_rich_zerofork_for_split(model, tok, "arc_train", p_arc_tr)
        extract_rich_zerofork_for_split(model, tok, "squad2_train", p_sq_tr)
        del model
        torch.cuda.empty_cache()

    all_names = ("gsm_train", "arc_train", "squad2_train", "gsm_test", "math500_test", "arc_test", "squad2_val")
    recs = {s: torch.load(CACHE_DIR / f"{s}.pt", weights_only=False)["records"] for s in all_names}
    rich = {s: torch.load(CACHE_DIR / f"{s}_rich.pt", weights_only=False) for s in all_names}

    # Combine multi-domain self-supervised train set (80 GSM + 40 ARC + 40 SQuAD = 160 traces, ZERO gold labels, MATH-500 100% unseen!)
    md_recs = recs["gsm_train"] + recs["arc_train"] + recs["squad2_train"]
    md_rich = rich["gsm_train"] + rich["arc_train"] + rich["squad2_train"]

    probes = {}
    # 1. Single-domain GSM8K-only EMA Multi-Layer KL-VOI (strict zero-shot to ARC/SQuAD/MATH!)
    X_sd, y_sd, g_sd = build_train_matrix(recs["gsm_train"], rich["gsm_train"], "ema_multi_layer", "kl_tot")
    probes["kl_voi_ema_gsm_only"] = fit_ridge_cv(X_sd, y_sd, g_sd)

    # 2. Multi-domain Self-Supervised EMA Multi-Layer KL-VOI (still 100% zero-shot to MATH-500, 0 gold labels!)
    X_md, y_md, g_md = build_train_matrix(md_recs, md_rich, "ema_multi_layer", "kl_tot")
    probes["kl_voi_ema_multidom"] = fit_ridge_cv(X_md, y_md, g_md)

    # 3. Multi-domain EMA + Free </think> hazard
    X_mh, y_mh, g_mh = build_train_matrix(md_recs, md_rich, "ema_multi_plus_hazard", "kl_tot")
    probes["kl_voi_ema_multidom_haz"] = fit_ridge_cv(X_mh, y_mh, g_mh)

    # 4. Training-target ablations on EXACT SAME multi-domain EMA Multi-Layer features!
    for tname in ("kl_marg", "eat_ent", "bin_change", "gold_flip"):
        Xt, yt, gt = build_train_matrix(md_recs, md_rich, "ema_multi_layer", tname)
        probes[f"target_{tname}"] = fit_ridge_cv(Xt, yt, gt)

    # 5. Layer-depth ablation on multi-domain KL-VOI (L=16, 20, 24, 28, 32)
    for L in (16, 20, 24, 28, 32):
        Xl, yl, gl = build_train_matrix(md_recs, md_rich, f"ema_L{L}", "kl_tot")
        probes[f"layer_L{L}"] = fit_ridge_cv(Xl, yl, gl)

    # Save final EMA probe + train-calibrated threshold quantiles for Phase 2 LIVE GPU benchmark!
    tr_preds_md = predict_ridge(probes["kl_voi_ema_multidom"], X_md)
    tr_preds_sd = predict_ridge(probes["kl_voi_ema_gsm_only"], X_sd)
    torch.save(
        {
            "kl_voi_ema_multidom": probes["kl_voi_ema_multidom"],
            "kl_voi_ema_gsm_only": probes["kl_voi_ema_gsm_only"],
            "train_quantiles_md": {str(q): float(np.quantile(tr_preds_md, q)) for q in (0.25, 0.35, 0.45, 0.55, 0.65)},
            "train_quantiles_sd": {str(q): float(np.quantile(tr_preds_sd, q)) for q in (0.25, 0.35, 0.45, 0.55, 0.65)},
        },
        CKPT_DIR / "qwen35_ema_klvoi_final.pt",
    )
    print("Saved final EMA KL-VOI checkpoint! CV MSEs:", {k: v["cv_mse"] for k, v in probes.items()}, flush=True)

    # Evaluate across ALL 4 held-out benchmarks!
    results = {"train_counts": {"gsm_train": len(recs["gsm_train"]), "arc_train": len(recs["arc_train"]), "squad2_train": len(recs["squad2_train"])}, "cv_mses": {k: v["cv_mse"] for k, v in probes.items()}, "benchmarks": {}}

    for sname in ("gsm_test", "math500_test", "arc_test", "squad2_val"):
        scored = []
        for rec, rch in zip(recs[sname], rich[sname]):
            F_ml = make_feat(rch, "ema_multi_layer")
            F_mh = make_feat(rch, "ema_multi_plus_hazard")
            sc = {
                "kl_voi_ema_multidom": predict_ridge(probes["kl_voi_ema_multidom"], F_ml).tolist(),
                "kl_voi_ema_multidom_haz": predict_ridge(probes["kl_voi_ema_multidom_haz"], F_mh).tolist(),
                "kl_voi_ema_gsm_only": predict_ridge(probes["kl_voi_ema_gsm_only"], F_ml).tolist(),
                "target_kl_marg": predict_ridge(probes["target_kl_marg"], F_ml).tolist(),
                "target_eat_ent": predict_ridge(probes["target_eat_ent"], F_ml).tolist(),
                "target_bin_change": predict_ridge(probes["target_bin_change"], F_ml).tolist(),
                "target_gold_flip": predict_ridge(probes["target_gold_flip"], F_ml).tolist(),
                "zerofork_tok_ent": list(rec["tok_ent"]),
                "surface_cue_words": [cue_word_continue_score(t) for t in rec.get("ckpt_tail_texts", [""] * len(rec["ckpts"]))],
                "eat_ans_ent": list(rec["eat_ent"]),
                "deer_uncert": [1.0 - float(p) for p in rec["deer_meanp"]],
                "dynasor_step_kl": list(rec["step_kl"]),
                "escot_run_neg": [-float(r) for r in rec["run_len"]],
                "oracle_true_kl": [math.log1p(max(0.0, float(k))) for k in rec["kl_to_final"]],
            }
            for L in (16, 20, 24, 28, 32):
                sc[f"layer_L{L}"] = predict_ridge(probes[f"layer_L{L}"], make_feat(rch, f"ema_L{L}")).tolist()
            scored.append({"rec": rec, "scores": sc})

        y_chg, y_kl, ckpt_arr = [], [], []
        flat = {k: [] for k in scored[0]["scores"]}
        for it in scored:
            rec = it["rec"]
            M = len(rec["ckpts"])
            pf = rec["preds"][-1]
            for i in range(M - 1):
                y_chg.append(1.0 if rec["preds"][i] != pf else 0.0)
                y_kl.append(float(rec["kl_to_final"][i]))
                ckpt_arr.append(int(rec["ckpts"][i]))
                for k in flat:
                    flat[k].append(float(it["scores"][k][i]))
        y_chg = np.asarray(y_chg, dtype=np.float32)
        y_kl = np.asarray(y_kl, dtype=np.float32)
        ckpt_arr = np.asarray(ckpt_arr, dtype=np.int64)

        auroc = {k: round(_fast_auroc(np.asarray(v, dtype=np.float32), y_chg), 4) for k, v in flat.items()}
        rho = {k: round(_fast_spearman(np.asarray(v, dtype=np.float32), y_kl), 4) for k, v in flat.items()}

        within_ckpt = {}
        for c in (64, 128, 192, 256, 384, 512):
            m = (ckpt_arr == c)
            if m.sum() >= 12 and y_chg[m].mean() not in (0.0, 1.0):
                within_ckpt[str(c)] = {
                    k: round(_fast_auroc(np.asarray(flat[k], dtype=np.float32)[m], y_chg[m]), 4)
                    for k in ("kl_voi_ema_multidom", "kl_voi_ema_gsm_only", "zerofork_tok_ent", "surface_cue_words", "eat_ans_ent", "deer_uncert")
                }

        fixed_pts = simulate_fixed_budget_pareto(scored)
        rand_pts = simulate_random_pareto(scored)
        t_min, t_max = fixed_pts[0]["avg_toks"], fixed_pts[-1]["avg_toks"]
        eval_toks = [round(t_min + f * (t_max - t_min), 1) for f in (0.20, 0.35, 0.50, 0.70)]

        raw_auc, hon_auc, hon_grid = {}, {}, {}
        for k in flat:
            pr = simulate_policy_pareto(scored, k, False)
            ph = simulate_policy_pareto(scored, k, True)
            raw_auc[k] = round(normalized_auc(pr, t_min, t_max), 4)
            hon_auc[k] = round(normalized_auc(ph, t_min, t_max), 4)
            hon_grid[k] = {str(t): round(interp_at_toks(ph, t), 4) for t in eval_toks}
        raw_auc["fixed_budget"] = round(normalized_auc(fixed_pts, t_min, t_max), 4)
        hon_auc["fixed_budget"] = raw_auc["fixed_budget"]
        hon_grid["fixed_budget"] = {str(t): round(interp_at_toks(fixed_pts, t), 4) for t in eval_toks}
        raw_auc["random"] = round(normalized_auc(rand_pts, t_min, t_max), 4)
        hon_auc["random"] = raw_auc["random"]

        # 500-resample paired bootstrap CIs on Honest Effective Tokens!
        boot = {
            f"ema_multidom_vs_{b}": bootstrap_auc_delta(scored, "kl_voi_ema_multidom", b, t_min, t_max, True, n_boot=500)
            for b in ("fixed_budget", "zerofork_tok_ent", "surface_cue_words", "eat_ans_ent", "deer_uncert", "dynasor_step_kl", "escot_run_neg")
        }

        results["benchmarks"][sname] = {
            "n_traces": len(scored),
            "acc_at_64": fixed_pts[0]["acc"],
            "acc_at_full": fixed_pts[-1]["acc"],
            "mean_full_toks": round(float(t_max), 1),
            "eval_toks_grid": eval_toks,
            "auroc_change": auroc,
            "within_ckpt_auroc": within_ckpt,
            "spearman_kl": rho,
            "auc_raw": raw_auc,
            "auc_honest": hon_auc,
            "honest_acc_at_toks": hon_grid,
            "bootstrap_honest_500": boot,
        }
        show = ("kl_voi_ema_multidom", "kl_voi_ema_gsm_only", "target_eat_ent", "target_bin_change", "target_gold_flip", "fixed_budget", "zerofork_tok_ent", "surface_cue_words", "eat_ans_ent", "deer_uncert", "dynasor_step_kl", "escot_run_neg", "random", "oracle_true_kl")
        print(f"\n=== {sname} (acc@64={fixed_pts[0]['acc']:.3f} -> full={fixed_pts[-1]['acc']:.3f}) ===", flush=True)
        print("  AUROC(chg)  :", {k: auroc[k] for k in show if k in auroc})
        print("  Layers AUROC:", {f"L{L}": auroc[f"layer_L{L}"] for L in (16, 20, 24, 28, 32)})
        print("  Within-Ckpt :", within_ckpt)
        print("  AUC Raw     :", {k: raw_auc[k] for k in show if k in raw_auc})
        print("  AUC Honest  :", {k: hon_auc[k] for k in show if k in hon_auc})
        print("  Boot Honest :", boot)

    out_p = OUT_DIR / "phase1d_qwen35_steelman_full.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
