"""Phase 2: LIVE End-to-End GPU Wall-Clock Decoding Benchmark on Frozen Qwen3.5-4B.

Uses our winning **Zero-Fork EMA-32 Multi-Layer KL-VOI** probe (`L=16, 20, 24, 28`, 1.6 MB ring buffer,
<0.05 ms/step, ZERO cache forks, ZERO extra forwards!) live inside the decode loop via 4 lightweight hooks.

Compares REAL GPU WALL-CLOCK SECONDS, REAL TOTAL TOKENS, and REAL EXACT-MATCH ACCURACY across:
  1. `live_kl_voi`  : OURS — live Zero-Fork EMA Multi-Layer KL-VOI (threshold calibrated strictly on train!)
  2. `fixed_budget` : Uniform cap matched to `live_kl_voi`'s exact average thinking tokens
  3. `live_eat_fork`: Prior Art EAT (`arXiv:2509.26522`) — pays REAL GPU cost of `</think>` answer-entropy probe
  4. `full_qwen35`  : Untouched native `<think>...</think>` generation (up to 1024 tokens)

Evaluates on 4 real external benchmarks: GSM8K (20), MATH-500 (20, unseen domain!), ARC-Challenge (20), SQuAD 2.0 Unanswerable (15).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import List

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from axiom34.cot_voi.phase0_audit import build_prompt, extract_mc_letter, extract_number
from axiom34.cot_voi.phase1_collect import score_squad2
from axiom34.cot_voi.qwen35_loader import load_qwen35_4b

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
OUT_DIR = Path(__file__).resolve().parent / "results"
LIVE_CKPTS = {64, 128, 192, 256, 384, 512, 768}
HOOK_LAYERS = (16, 20, 24, 28)


def rms_norm_1d(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean() + eps)


@torch.no_grad()
def live_decode_single(
    model,
    tok,
    prompt: str,
    exit_suffix: str,
    max_ans_toks: int,
    mode: str,
    max_think_toks: int = 1024,
    voi_w: torch.Tensor | None = None,
    voi_mux: torch.Tensor | None = None,
    voi_muy: float = 0.0,
    tau: float = 0.0,
    seed: int = 42,
):
    think_end_id = tok.encode("</think>", add_special_tokens=False)[0]
    eos_id = tok.eos_token_id
    p_ids = tok.encode(prompt, add_special_tokens=False)
    inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")

    captured = {}
    handles = []
    if mode == "live_kl_voi":
        for L in HOOK_LAYERS:
            def _make_hook(layer_id):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[layer_id] = h[0, -1].detach().float()
                return _hook
            handles.append(model.model.layers[L - 1].register_forward_hook(_make_hook(L)))

    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    gen_ids: List[int] = []
    rings = {L: deque(maxlen=(64 if L == 24 else 32)) for L in HOOK_LAYERS}
    closed_naturally = False
    halted_early = False
    probe_calls = 0

    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()

        for step in range(1, max_think_toks + 1):
            scaled = logits / 0.6
            top_v, top_i = torch.topk(scaled, 20)
            probs = F.softmax(top_v, dim=-1)
            cdf = torch.cumsum(probs, dim=-1)
            keep = cdf <= 0.95
            keep[0] = True
            probs = probs * keep.float()
            probs = probs / probs.sum()
            nxt = int(top_i[torch.multinomial(probs, 1)].item())
            gen_ids.append(nxt)

            if nxt == think_end_id or nxt == eos_id:
                closed_naturally = (nxt == think_end_id)
                break

            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            logits = out.logits[0, -1].float()

            if mode == "live_kl_voi":
                for L in HOOK_LAYERS:
                    rings[L].append(captured[L])
                if step in LIVE_CKPTS:
                    parts = []
                    for L in HOOK_LAYERS:
                        buf = list(rings[L])[-32:]
                        parts.append(rms_norm_1d(torch.stack(buf, dim=0).mean(dim=0)))
                    r24 = list(rings[24])
                    cur24 = torch.stack(r24[-32:], dim=0).mean(dim=0)
                    prev24 = torch.stack(r24[:-32], dim=0).mean(dim=0) if len(r24) > 32 else r24[0]
                    parts.append(rms_norm_1d(cur24 - prev24))
                    feat = torch.cat(parts, dim=0)
                    score = float(torch.dot(feat - voi_mux, voi_w).item() + voi_muy)
                    probe_calls += 1
                    if score <= tau:
                        halted_early = True
                        break
            elif mode == "live_eat_fork" and step in LIVE_CKPTS:
                probe_calls += 1
                suf_ids = tok.encode(exit_suffix, add_special_tokens=False)
                probe_inp = torch.tensor([p_ids + gen_ids + suf_ids], dtype=torch.long, device="cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_out = model(input_ids=probe_inp, use_cache=False, return_dict=True)
                p_lg = p_out.logits[0, -1].float()
                lp = F.log_softmax(p_lg, dim=-1)
                ent = float(-(lp.exp() * lp).sum().item())
                del probe_inp, p_out, p_lg, lp
                if ent <= tau:
                    halted_early = True
                    break

        clean_suf = exit_suffix.split("</think>", 1)[-1] if closed_naturally else exit_suffix
        suf_ids = tok.encode(clean_suf, add_special_tokens=False)
        if suf_ids:
            suf_t = torch.tensor([suf_ids], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=suf_t, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            logits = out.logits[0, -1].float()

        ans_ids = []
        for _ in range(max_ans_toks):
            nxt = int(logits.argmax(dim=-1).item())
            if nxt == eos_id:
                break
            ans_ids.append(nxt)
            if "}" in tok.decode([nxt]) and "\\boxed{" in exit_suffix:
                break
            nxt_t = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=nxt_t, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            logits = out.logits[0, -1].float()
    finally:
        for h in handles:
            h.remove()

    torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    ans_txt = tok.decode(ans_ids, skip_special_tokens=True)
    del past, out
    torch.cuda.empty_cache()
    return {
        "think_toks": len(gen_ids),
        "ans_toks": len(ans_ids),
        "wall_sec": wall_sec,
        "halted_early": halted_early,
        "closed_naturally": closed_naturally,
        "probe_calls": probe_calls,
        "ans_txt": ans_txt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm_n", type=int, default=20)
    ap.add_argument("--math_n", type=int, default=20)
    ap.add_argument("--arc_n", type=int, default=20)
    ap.add_argument("--squad_unans_n", type=int, default=15)
    ap.add_argument("--voi_quantile", type=str, default="0.45")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(CKPT_DIR / "qwen35_ema_klvoi_final.pt", weights_only=False)
    ridge = ckpt["kl_voi_ema_multidom"]
    voi_w = torch.from_numpy(ridge["w"]).float().cuda()
    voi_mux = torch.from_numpy(ridge["mu_x"]).float().cuda()
    voi_muy = float(ridge["mu_y"])
    tau_voi = float(ckpt["train_quantiles_md"][args.voi_quantile])

    # Calibrate EAT threshold strictly on the exact same train splits!
    tr_eat = []
    for s in ("gsm_train", "arc_train", "squad2_train"):
        for r in torch.load(CACHE_DIR / f"{s}.pt", weights_only=False)["records"]:
            tr_eat.extend(r["eat_ent"][:-1])
    tau_eat = float(np.quantile(tr_eat, float(args.voi_quantile)))
    print(f"Calibrated strictly on train splits (q={args.voi_quantile}): tau_voi={tau_voi:.4f}, tau_eat={tau_eat:.4f}", flush=True)

    model, tok = load_qwen35_4b()
    print(f"Loaded Qwen3.5-4B for LIVE GPU wall-clock benchmark! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # CUDA warmup
    _ = live_decode_single(model, tok, build_prompt(tok, "What is 2+2?", True), "\n</think>\n\n\\boxed{", 4, "fixed_budget", max_think_toks=16)

    ds_gsm = load_dataset("openai/gsm8k", "main", split=f"test[:{args.gsm_n}]")
    ds_m = load_dataset("HuggingFaceH4/MATH-500", split=f"test[:{args.math_n}]")
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{args.arc_n}]")
    ds_sq = load_dataset("rajpurkar/squad_v2", split="validation")
    sq_unans = [ex for ex in ds_sq if len(ex["answers"]["text"]) == 0][: args.squad_unans_n]

    tasks_cfg = [
        (
            "gsm8k_live", "gsm", "\n</think>\n\nTherefore, the final answer is \\boxed{", 16,
            [(build_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}", True), extract_number(ex["answer"])) for ex in ds_gsm],
        ),
        (
            "math500_live_0shot", "math", "\n</think>\n\nTherefore, the final answer is \\boxed{", 20,
            [(build_prompt(tok, f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\nProblem: {ex['problem']}", True), ex["answer"]) for ex in ds_m],
        ),
        (
            "arc_live", "arc", "\n</think>\n\nThe correct answer is \\boxed{", 8,
            [(build_prompt(tok, f"Answer the multiple-choice science question. Put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n" + "\n".join(f"{l}. {t}" for l, t in zip(ex["choices"]["label"], ex["choices"]["text"])), True), ex["answerKey"]) for ex in ds_arc],
        ),
        (
            "squad2_unans_live", "squad2", "\n</think>\n\n", 20,
            [(build_prompt(tok, f"Read the context and answer the question concisely. If the context does not contain the answer, reply exactly 'Unanswerable'.\n\nContext: {ex['context'][:1200]}\n\nQuestion: {ex['question']}", True), {"answers": [], "is_unans": True}) for ex in sq_unans],
        ),
    ]

    def check_ok(task: str, ans_txt: str, gold):
        if task == "gsm":
            return extract_number("\\boxed{" + ans_txt) == gold
        if task == "math":
            raw_box = ans_txt.split("}", 1)[0].strip() if "}" in ans_txt else ans_txt.strip()
            pred = raw_box.replace(" ", "").replace("$", "")
            g_norm = str(gold).strip().replace(" ", "").replace("$", "")
            p_num = extract_number("\\boxed{" + ans_txt)
            g_num = extract_number("\\boxed{" + str(gold) + "}")
            return (pred == g_norm) or (p_num is not None and g_num is not None and p_num == g_num and g_norm == g_num)
        if task == "arc":
            return extract_mc_letter("\\boxed{" + ans_txt) == gold
        return score_squad2(ans_txt, gold["answers"], gold["is_unans"])

    results = {"tau_voi": round(tau_voi, 4), "tau_eat": round(tau_eat, 4), "voi_quantile": args.voi_quantile, "tasks": {}}

    for tname, ttype, suf, max_a, items in tasks_cfg:
        print(f"\n=== LIVE BENCHMARK: {tname} (N={len(items)}) ===", flush=True)
        task_res = {}
        for mode in ("live_kl_voi", "fixed_budget", "live_eat_fork", "full_qwen35"):
            cap = max(64, int(round(task_res["live_kl_voi"]["mean_think_toks"]))) if mode == "fixed_budget" else 1024
            accs, toks, secs = [], [], []
            for idx, (prompt, gold) in enumerate(items):
                r = live_decode_single(
                    model, tok, prompt, suf, max_a, mode=mode, max_think_toks=cap,
                    voi_w=voi_w, voi_mux=voi_mux, voi_muy=voi_muy,
                    tau=(tau_voi if mode == "live_kl_voi" else tau_eat),
                    seed=9000 + idx,
                )
                accs.append(1.0 if check_ok(ttype, r["ans_txt"], gold) else 0.0)
                toks.append(r["think_toks"])
                secs.append(r["wall_sec"])
            task_res[mode] = {
                "cap": cap,
                "acc": round(float(np.mean(accs)), 4),
                "mean_think_toks": round(float(np.mean(toks)), 1),
                "mean_wall_sec": round(float(np.mean(secs)), 2),
                "total_wall_sec": round(float(np.sum(secs)), 1),
            }
            print(f"  [{tname:18s} | {mode:13s}] acc={task_res[mode]['acc']:.3f} | mean_toks={task_res[mode]['mean_think_toks']:6.1f} | wall={task_res[mode]['mean_wall_sec']:5.2f}s/q (tot {task_res[mode]['total_wall_sec']}s)", flush=True)

        full_sec = task_res["full_qwen35"]["mean_wall_sec"]
        task_res["live_kl_voi_speedup_vs_full"] = round(full_sec / max(task_res["live_kl_voi"]["mean_wall_sec"], 1e-6), 2)
        task_res["live_kl_voi_speedup_vs_eat"] = round(task_res["live_eat_fork"]["mean_wall_sec"] / max(task_res["live_kl_voi"]["mean_wall_sec"], 1e-6), 2)
        results["tasks"][tname] = task_res

    out_p = OUT_DIR / "phase2_live_wallclock_qwen35.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
