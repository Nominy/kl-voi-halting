"""Phase 0 Feasibility & Kill-Gate Audit (Batched + Official Qwen3.5 Thinking Sampling).

Fixes from initial probe:
  1. Official Qwen3.5 Thinking sampling (`temperature=0.6, top_p=0.95, top_k=20`, seed=42)
     instead of greedy `do_sample=False` (which triggers Qwen3.5 repetition loops!).
  2. Left-padded batched generation (`batch_size=10`) -> ~8-10x faster throughput on
     pure-PyTorch GatedDeltaNet fallback!
  3. Evaluates GSM8K (10), ARC-Challenge (10), and SQuAD 2.0 (5 Answerable + 5 Unanswerable)
     + forced `\n</think>\n` early exits at B = {64, 128, 256, 512}.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
from datasets import load_dataset

from axiom34.cot_voi.qwen35_loader import load_qwen35_4b

OUT_DIR = Path(__file__).resolve().parent / "results"


def build_prompt(tok, user_msg: str, enable_thinking: bool = True) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


def extract_number(text: str) -> str | None:
    m = re.search(r"\\boxed\{([^{}]+)\}", text)
    if m:
        s = m.group(1).replace(",", "").replace("$", "").strip()
        m2 = re.search(r"-?\d+(?:\.\d+)?", s)
        if m2:
            return m2.group(0).rstrip("0").rstrip(".") if "." in m2.group(0) else m2.group(0)
    m = re.search(r"####\s*([-\d,\.]+)", text)
    if m:
        s = m.group(1).replace(",", "").strip()
        return s.rstrip("0").rstrip(".") if "." in s else s
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    if not nums:
        return None
    s = nums[-1].replace(",", "")
    return s.rstrip("0").rstrip(".") if "." in s else s


def extract_mc_letter(text: str) -> str | None:
    m = re.search(r"\\boxed\{\s*([A-E])\s*\}", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:answer(?:\s+is)?|choice)\s*[:\s\*]*\(?([A-E])\)?\b", text, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", text.strip()[:40])
    return m.group(1).upper() if m else None


def split_think_and_answer(gen_txt: str):
    if "</think>" in gen_txt:
        think_part, ans_part = gen_txt.split("</think>", 1)
        return think_part, ans_part, True
    return gen_txt, "", False


@torch.no_grad()
def batched_generate(
    model,
    tok,
    prompts: List[str],
    max_new_tokens: int = 1024,
    do_sample: bool = True,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
) -> Tuple[List[List[int]], List[str], float]:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    in_len = enc.input_ids.shape[1]
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if do_sample:
        kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)
    out = model.generate(**enc, **kwargs)
    dt = time.perf_counter() - t0

    id_lists, texts = [], []
    eos_id = tok.eos_token_id
    for b in range(out.shape[0]):
        g = out[b, in_len:].cpu().tolist()
        # Trim trailing pad/eos after first eos
        if eos_id in g:
            g = g[: g.index(eos_id) + 1]
        id_lists.append(g)
        texts.append(tok.decode(g, skip_special_tokens=False))
    return id_lists, texts, dt


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    model, tok = load_qwen35_4b()
    print(f"Loaded Qwen3.5-4B text backbone in {time.perf_counter()-t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 1. GSM8K Test (10 problems batched!)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test[:10]")
    gsm_prompts = [
        build_prompt(
            tok,
            f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}",
            enable_thinking=True,
        )
        for ex in ds_gsm
    ]
    gsm_golds = [extract_number(ex["answer"]) for ex in ds_gsm]
    print("\n=== Phase 0.1: GSM8K (10 test problems, batched official sampling) ===", flush=True)
    gids_list, gtxt_list, dt_gsm = batched_generate(model, tok, gsm_prompts, max_new_tokens=1536, do_sample=True, seed=42)
    torch.cuda.empty_cache()
    tot_toks_gsm = sum(len(g) for g in gids_list)
    print(f"Generated 10 GSM8K traces ({tot_toks_gsm} toks) in {dt_gsm:.1f}s ({tot_toks_gsm/dt_gsm:.1f} agg tok/s)", flush=True)

    budgets = [64, 128, 256, 512]
    gsm_records = []
    forced_prompts, forced_meta = [], []
    for i, (gids, gtxt, gold, prompt) in enumerate(zip(gids_list, gtxt_list, gsm_golds, gsm_prompts)):
        think_txt, ans_txt, closed = split_think_and_answer(gtxt)
        think_ids = tok.encode(think_txt, add_special_tokens=False)
        full_pred = extract_number(ans_txt if closed else gtxt)
        full_ok = (full_pred == gold)
        b_res = {}
        for B in budgets:
            if len(think_ids) <= B and closed:
                b_res[str(B)] = {"pred": full_pred, "ok": full_ok, "toks": len(think_ids), "forced": False}
            else:
                prefix_think = tok.decode(think_ids[:B], skip_special_tokens=False)
                forced_prompts.append(prompt + prefix_think + "\n</think>\n\nTherefore, the final answer is \\boxed{")
                forced_meta.append((i, B, gold))
        gsm_records.append(
            {
                "i": i,
                "gold": gold,
                "think_toks": len(think_ids),
                "total_toks": len(gids),
                "closed": closed,
                "full_pred": full_pred,
                "full_ok": full_ok,
                "budgets": b_res,
            }
        )

    if forced_prompts:
        # Run forced answer completion in batches of 4 (keeps chunked GatedDeltaNet prefill VRAM low!)
        for s0 in range(0, len(forced_prompts), 4):
            _, f_txts, _ = batched_generate(model, tok, forced_prompts[s0 : s0 + 4], max_new_tokens=16, do_sample=False)
            for (i, B, gold), f_txt in zip(forced_meta[s0 : s0 + 4], f_txts):
                f_pred = extract_number("\\boxed{" + f_txt)
                gsm_records[i]["budgets"][str(B)] = {"pred": f_pred, "ok": (f_pred == gold), "toks": B, "forced": True}
        torch.cuda.empty_cache()

    for r in gsm_records:
        print(
            f"  GSM[{r['i']}] gold={str(r['gold']):>6} | think={r['think_toks']:4d} closed={int(r['closed'])} | full={r['full_pred']}({int(r['full_ok'])}) | "
            + " ".join(f"B{B}={r['budgets'][str(B)]['pred']}({int(r['budgets'][str(B)]['ok'])})" for B in budgets),
            flush=True,
        )

    # 2. ARC-Challenge (10 problems batched!)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:10]")
    arc_prompts, arc_golds = [], []
    for ex in ds_arc:
        labs, txts = ex["choices"]["label"], ex["choices"]["text"]
        ch_str = "\n".join(f"{l}. {t}" for l, t in zip(labs, txts))
        arc_prompts.append(
            build_prompt(
                tok,
                f"Answer the multiple-choice science question. Put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n{ch_str}",
                enable_thinking=True,
            )
        )
        arc_golds.append(ex["answerKey"])
    print("\n=== Phase 0.2: ARC-Challenge (10 test problems, batched) ===", flush=True)
    a_ids_list, a_txt_list, dt_arc = batched_generate(model, tok, arc_prompts, max_new_tokens=1536, do_sample=True, seed=43)
    torch.cuda.empty_cache()
    print(f"Generated 10 ARC traces ({sum(len(g) for g in a_ids_list)} toks) in {dt_arc:.1f}s", flush=True)

    arc_budgets = [64, 128, 256]
    arc_records, af_prompts, af_meta = [], [], []
    for i, (gids, gtxt, gold, prompt) in enumerate(zip(a_ids_list, a_txt_list, arc_golds, arc_prompts)):
        think_txt, ans_txt, closed = split_think_and_answer(gtxt)
        think_ids = tok.encode(think_txt, add_special_tokens=False)
        full_pred = extract_mc_letter(ans_txt if closed else gtxt)
        b_res = {}
        for B in arc_budgets:
            if len(think_ids) <= B and closed:
                b_res[str(B)] = {"pred": full_pred, "ok": (full_pred == gold), "toks": len(think_ids)}
            else:
                af_prompts.append(prompt + tok.decode(think_ids[:B], skip_special_tokens=False) + "\n</think>\n\nThe correct answer is \\boxed{")
                af_meta.append((i, B, gold))
        arc_records.append({"i": i, "gold": gold, "think_toks": len(think_ids), "closed": closed, "full_pred": full_pred, "full_ok": full_pred == gold, "budgets": b_res})

    if af_prompts:
        for s0 in range(0, len(af_prompts), 4):
            _, f_txts, _ = batched_generate(model, tok, af_prompts[s0 : s0 + 4], max_new_tokens=8, do_sample=False)
            for (i, B, gold), f_txt in zip(af_meta[s0 : s0 + 4], f_txts):
                f_pred = extract_mc_letter("\\boxed{" + f_txt)
                arc_records[i]["budgets"][str(B)] = {"pred": f_pred, "ok": (f_pred == gold), "toks": B}
        torch.cuda.empty_cache()

    for r in arc_records:
        print(
            f"  ARC[{r['i']}] gold={r['gold']} | think={r['think_toks']:4d} closed={int(r['closed'])} | full={r['full_pred']}({int(r['full_ok'])}) | "
            + " ".join(f"B{B}={r['budgets'][str(B)]['pred']}({int(r['budgets'][str(B)]['ok'])})" for B in arc_budgets),
            flush=True,
        )

    # 3. SQuAD 2.0 (5 Answerable + 5 Unanswerable, batched!)
    ds_sq = load_dataset("rajpurkar/squad_v2", split="validation")
    sq_ans = [ex for ex in ds_sq if len(ex["answers"]["text"]) > 0][:5]
    sq_unans = [ex for ex in ds_sq if len(ex["answers"]["text"]) == 0][:5]
    sq_all = [( "answerable", ex) for ex in sq_ans] + [("unanswerable", ex) for ex in sq_unans]
    sq_prompts = [
        build_prompt(
            tok,
            f"Read the context and answer the question concisely. If the context does not contain the answer, reply exactly 'Unanswerable'.\n\nContext: {ex['context'][:1200]}\n\nQuestion: {ex['question']}",
            enable_thinking=True,
        )
        for _, ex in sq_all
    ]
    print("\n=== Phase 0.3: SQuAD 2.0 (5 Answerable vs 5 Unanswerable, batched) ===", flush=True)
    sq_ids_list, sq_txt_list, dt_sq = batched_generate(model, tok, sq_prompts, max_new_tokens=1536, do_sample=True, seed=44)
    torch.cuda.empty_cache()
    print(f"Generated 10 SQuAD traces ({sum(len(g) for g in sq_ids_list)} toks) in {dt_sq:.1f}s", flush=True)
    sq_summary = {"answerable": {"lens": [], "closed": 0}, "unanswerable": {"lens": [], "closed": 0}}
    for (gname, _), gtxt in zip(sq_all, sq_txt_list):
        think_txt, ans_txt, closed = split_think_and_answer(gtxt)
        tlen = len(tok.encode(think_txt, add_special_tokens=False))
        sq_summary[gname]["lens"].append(tlen)
        sq_summary[gname]["closed"] += int(closed)
        print(f"  SQuAD[{gname:12s}] think={tlen:4d} closed={int(closed)} ans={ans_txt.strip()[:60]!r}", flush=True)
    for k in sq_summary:
        sq_summary[k]["mean_think_toks"] = round(float(np.mean(sq_summary[k]["lens"])), 1)

    summary = {
        "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gsm_agg_tok_per_sec": round(tot_toks_gsm / max(dt_gsm, 1e-6), 1),
        "gsm_mean_think_toks": round(float(np.mean([r["think_toks"] for r in gsm_records])), 1),
        "gsm_closed_rate": round(float(np.mean([r["closed"] for r in gsm_records])), 3),
        "gsm_full_acc": round(float(np.mean([r["full_ok"] for r in gsm_records])), 3),
        "gsm_budget_acc": {str(B): round(float(np.mean([r["budgets"][str(B)]["ok"] for r in gsm_records])), 3) for B in budgets},
        "gsm_budget_parse_rate": {str(B): round(float(np.mean([r["budgets"][str(B)]["pred"] is not None for r in gsm_records])), 3) for B in budgets},
        "arc_mean_think_toks": round(float(np.mean([r["think_toks"] for r in arc_records])), 1),
        "arc_closed_rate": round(float(np.mean([r["closed"] for r in arc_records])), 3),
        "arc_full_acc": round(float(np.mean([r["full_ok"] for r in arc_records])), 3),
        "arc_budget_acc": {str(B): round(float(np.mean([r["budgets"][str(B)]["ok"] for r in arc_records])), 3) for B in arc_budgets},
        "squad2": sq_summary,
        "gsm_records": gsm_records,
        "arc_records": arc_records,
    }
    out_p = OUT_DIR / "phase0_qwen35_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== PHASE 0 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("gsm_records", "arc_records")}, indent=2), flush=True)
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
