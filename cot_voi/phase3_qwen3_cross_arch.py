"""Phase 3: Cross-Architecture Validation of Zero-Fork CoT KL-VOI on Pure-Transformer Qwen3-4B-Instruct-2507!

Tests whether Zero-Fork KL-VOI generalizes beyond:
  - Hybrid SSM+Attention `<think>` models (Qwen3.5-4B) and
  - Vertical recurrent transformers (Huginn-3.5B)
to a standard 36-layer pure GQA Transformer (`Qwen3ForCausalLM`) doing plain step-by-step CoT!

Protocol (Zero Benchmark Leakage, 100% Self-Supervised):
  - Collect CoT traces (max 512 tokens, ckpts = [48, 96, 144, 192, 256, 384, 512]) on:
      * GSM8K-train (60) -> ONLY split used to fit the zero-fork KL-VOI Ridge probe!
      * GSM8K-test (60) -> in-domain math
      * MATH-500 (60) -> 100% zero-shot competition math
      * ARC-Challenge (60) -> 100% zero-shot science reasoning
  - Compare Zero-Fork KL-VOI vs Fixed Budget, EAT, DEER, Dynasor/Step-KL, ES-CoT, Zero-Fork Token Entropy,
    Surface Cue Words, and Random (with both Raw Tokens and Honest Effective Tokens + Bootstrap 95% CIs).
"""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path
from typing import List

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn.functional as F
import transformers.integrations.sdpa_attention as _sdpa_attn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from axiom34.cot_voi.phase0_audit import batched_generate, extract_mc_letter, extract_number
from axiom34.cot_voi.phase1_collect import extract_zerofork_states, probe_checkpoints_for_trace
from axiom34.cot_voi.phase1_train_eval import (
    evaluate_split,
    extract_train_arrays,
    fit_bottleneck_mlp,
    fit_ridge_cv,
    score_records,
)

_sdpa_attn.use_gqa_in_sdpa = lambda *args, **kwargs: False

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
CACHE_HUB = r"D:\Models\hf_cache\hub"
CACHE_DIR = Path(__file__).resolve().parent / "cache_qwen3"
OUT_DIR = Path(__file__).resolve().parent / "results"
Q3_CKPTS = [48, 96, 144, 192, 256, 384, 512]


def load_qwen3_4b(device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=CACHE_HUB,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def build_q3_prompt(tok, user_msg: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)


def collect_q3_split(model, tok, name: str, task: str, prompts: List[str], golds: List, exit_suffix: str, max_ans_toks: int, seed_base: int):
    out_p = CACHE_DIR / f"{name}.pt"
    if out_p.exists():
        return torch.load(out_p, weights_only=False)["records"]

    t0 = time.perf_counter()
    print(f"\n=== [Qwen3-4B] Collecting {name} (N={len(prompts)}) ===", flush=True)
    all_gtxt = []
    for b0 in range(0, len(prompts), 12):
        sub = prompts[b0 : b0 + 12]
        gids, gtxt, dt = batched_generate(model, tok, sub, max_new_tokens=512, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, seed=seed_base + b0)
        all_gtxt.extend(gtxt)
        torch.cuda.empty_cache()
        print(f"  [{name}] gen {min(b0+12, len(prompts)):3d}/{len(prompts)} | {sum(len(x) for x in gids)/max(dt,1e-6):.1f} agg tok/s | {time.perf_counter()-t0:.1f}s", flush=True)

    records = []
    for i, (prompt, gtxt, gold) in enumerate(zip(prompts, all_gtxt, golds)):
        # Strip any final \boxed{...} tail so checkpoints measure reasoning prefix before final box
        cot_txt = gtxt.split("\\boxed{")[0] if "\\boxed{" in gtxt else gtxt
        cot_ids = tok.encode(cot_txt, add_special_tokens=False)
        tlen = len(cot_ids)
        if tlen < 24:
            continue
        active_ckpts = [c for c in Q3_CKPTS if c < tlen] + [tlen]
        h_mat, dh_mat, hmid_mat, tok_ents = extract_zerofork_states(model, tok, prompt, cot_ids, active_ckpts)
        # Also extract EMA-32 pooled multi-layer states (L=18, 22, 26, 30 out of 36) in ONE pass!
        p_ids = tok.encode(prompt, add_special_tokens=False)
        P = len(p_ids)
        inp = torch.tensor([p_ids + cot_ids], dtype=torch.long, device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mout = model.model(input_ids=inp, use_cache=False, output_hidden_states=True, return_dict=True)
        ema_layers = (18, 22, 26, 30)
        h_th_l = {L: mout.hidden_states[L][0, P:].float() for L in ema_layers}
        T_th = len(cot_ids)
        ema_vecs = []
        for c in active_ckpts:
            t_idx = min(c, T_th) - 1
            w0 = max(0, t_idx - 31)
            wp0, wp1 = max(0, t_idx - 63), max(1, t_idx - 31)
            parts = []
            for L in ema_layers:
                cur = h_th_l[L][w0 : t_idx + 1].mean(dim=0)
                parts.append(cur * torch.rsqrt(cur.pow(2).mean() + 1e-6))
            c26 = h_th_l[26][w0 : t_idx + 1].mean(dim=0)
            p26 = h_th_l[26][wp0:wp1].mean(dim=0)
            d26 = c26 - p26
            parts.append(d26 * torch.rsqrt(d26.pow(2).mean() + 1e-6))
            ema_vecs.append(torch.cat(parts, dim=0).to(torch.float16).cpu())
        ema_mat = torch.stack(ema_vecs, dim=0)
        del inp, mout, h_th_l
        probe = probe_checkpoints_for_trace(model, tok, prompt, cot_ids, active_ckpts, exit_suffix, max_ans_toks, task, gold)
        ckpt_texts = [tok.decode(cot_ids[max(0, c - 48) : c], skip_special_tokens=False) for c in active_ckpts]
        records.append(
            {
                "i": i, "task": task, "gold": gold, "think_len": tlen, "closed": True,
                "ckpts": active_ckpts, "ckpt_tail_texts": ckpt_texts,
                "h": h_mat, "dh": dh_mat, "h_mid": hmid_mat, "ema_ml": ema_mat, "tok_ent": tok_ents, **probe,
            }
        )
    torch.save({"split": name, "task": task, "records": records}, out_p)
    print(f"  SAVED {out_p} ({len(records)} traces, acc@first={np.mean([r['corrects'][0] for r in records]):.3f} -> fin={np.mean([r['corrects'][-1] for r in records]):.3f})", flush=True)
    return records


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, tok = load_qwen3_4b()
    print(f"Loaded Pure-Transformer Qwen3-4B-Instruct-2507! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    ds_tr = load_dataset("openai/gsm8k", "main", split="train[:60]")
    gsm_tr = collect_q3_split(
        model, tok, "gsm_train", "gsm",
        [build_q3_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}") for ex in ds_tr],
        [extract_number(ex["answer"]) for ex in ds_tr],
        "\n\nTherefore, the final answer is \\boxed{", 16, 11000,
    )

    ds_te = load_dataset("openai/gsm8k", "main", split="test[:60]")
    gsm_te = collect_q3_split(
        model, tok, "gsm_test", "gsm",
        [build_q3_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}") for ex in ds_te],
        [extract_number(ex["answer"]) for ex in ds_te],
        "\n\nTherefore, the final answer is \\boxed{", 16, 12000,
    )

    ds_m = load_dataset("HuggingFaceH4/MATH-500", split="test[:60]")
    math_te = collect_q3_split(
        model, tok, "math500_test", "math",
        [build_q3_prompt(tok, f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\nProblem: {ex['problem']}") for ex in ds_m],
        [ex["answer"] for ex in ds_m],
        "\n\nTherefore, the final answer is \\boxed{", 20, 13000,
    )

    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:60]")
    p_arc, g_arc = [], []
    for ex in ds_arc:
        ch_str = "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"]))
        p_arc.append(build_q3_prompt(tok, f"Reason step by step and put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n{ch_str}"))
        g_arc.append(ex["answerKey"])
    arc_te = collect_q3_split(model, tok, "arc_test", "arc", p_arc, g_arc, "\n\nThe correct answer is \\boxed{", 8, 14000)

    # Train strictly on gsm_tr (100% self-supervised!) and evaluate across all 3 test sets
    X_lv, tgts, grp = extract_train_arrays(gsm_tr, view="last_vel")
    X_lo, _, _ = extract_train_arrays(gsm_tr, view="last_only")
    X_mo, _, _ = extract_train_arrays(gsm_tr, view="mid_only")
    X_mlv, _, _ = extract_train_arrays(gsm_tr, view="mid_last_vel")
    X_pos, _, _ = extract_train_arrays(gsm_tr, view="last_vel_pos")
    X_ema = np.asarray([r["ema_ml"][i].float().numpy() for r in gsm_tr if len(r["ckpts"]) >= 2 for i in range(len(r["ckpts"]) - 1)], dtype=np.float32)

    probes = {
        "kl_tot_last_vel": fit_ridge_cv(X_lv, tgts["kl_tot"], grp),
        "kl_marg_last_vel": fit_ridge_cv(X_lv, tgts["kl_marg"], grp),
        "kl_tot_mid_last": fit_ridge_cv(X_mlv, tgts["kl_tot"], grp),
        "kl_tot_mid_only": fit_ridge_cv(X_mo, tgts["kl_tot"], grp),
        "kl_tot_last_only": fit_ridge_cv(X_lo, tgts["kl_tot"], grp),
        "kl_tot_pos": fit_ridge_cv(X_pos, tgts["kl_tot"], grp),
        "kl_tot_ema_ml": fit_ridge_cv(X_ema, tgts["kl_tot"], grp),
        "target_eat": fit_ridge_cv(X_lv, tgts["eat_ent"], grp),
        "target_binchg": fit_ridge_cv(X_lv, tgts["bin_change"], grp),
        "target_gold": fit_ridge_cv(X_lv, tgts["gold_flip"], grp),
    }
    mlp_net, mlp_mux = fit_bottleneck_mlp(X_lv, tgts["kl_tot"], grp, d_hid=64)
    probes["mlp_net"] = mlp_net
    probes["mlp_mux"] = mlp_mux

    from axiom34.cot_voi.phase1_train_eval import predict_ridge
    res = {"model": MODEL_ID, "n_train_traces": len(gsm_tr), "benchmarks": {}}
    for name, recs in [("gsm8k_test", gsm_te), ("math500_0shot", math_te), ("arc_challenge_0shot", arc_te)]:
        scored = score_records(recs, probes)
        for it in scored:
            it["scores"]["kl_voi_ema_ml"] = predict_ridge(probes["kl_tot_ema_ml"], it["rec"]["ema_ml"].float().numpy()).tolist()
        ev = evaluate_split(name, scored)
        res["benchmarks"][name] = ev
        print(f"\n=== [Qwen3-4B] {name} (acc@first={ev['acc_at_64']:.3f} -> full={ev['acc_at_full']:.3f}, full_toks={ev['mean_full_think_toks']}) ===", flush=True)
        print("  AUROC(ans changes):", {k: ev["auroc_answer_will_change"][k] for k in ("kl_voi_ema_ml", "kl_voi_mid_last", "kl_voi_ridge", "zerofork_tok_ent", "surface_cue_words", "eat_ans_ent", "deer_uncert", "dynasor_step_kl")})
        print("  AUC Raw Think Toks:", {k: ev["view_raw_think_toks"][k]["auc"] for k in ("kl_voi_ema_ml", "kl_voi_mid_last", "fixed_budget", "zerofork_tok_ent", "eat_ans_ent", "deer_uncert", "dynasor_step_kl", "random")})
        print("  AUC Honest Eff Tok:", {k: ev["view_honest_eff_toks"][k]["auc"] for k in ("kl_voi_ema_ml", "kl_voi_mid_last", "fixed_budget", "zerofork_tok_ent", "eat_ans_ent", "deer_uncert", "dynasor_step_kl", "random")})

    out_p = OUT_DIR / "phase3_qwen3_cross_arch.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
