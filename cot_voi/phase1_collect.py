"""Phase 1A: Self-Supervised CoT Reasoning Trajectory & Forced-Exit Probe Collector on Frozen Qwen3.5-4B.

Collects & caches to `axiom34/cot_voi/cache/<split>.pt`:
  - `gsm_train`  (80 problems): ONLY split used to train the Zero-Fork KL-VOI probe (100% self-supervised!)
  - `gsm_test`   (60 problems): In-domain math reasoning eval
  - `arc_test`   (60 problems): 100% zero-shot science reasoning eval
  - `squad2_val` (60 problems = 30 Answerable + 30 Official Unanswerable): 100% zero-shot aleatoric eval

At every checkpoint c in [64, 128, 192, 256, 384, 512, 768, 1024] (up to trace end):
  1. Zero-Fork features (from a SINGLE prefill over [prompt, think]):
       - h_t (2560D fp16), dh_t = h_t - h_{t-32} (2560D fp16)
       - tok_ent (zero-fork mean Shannon entropy of last 16 <think> tokens)
  2. Forced-exit probes (for exact self-supervised KL-VOI targets & Prior-Art baselines):
       - EXACT 248,320-vocab KL(p_fin || p_c)  [Rao-Blackwellized total remaining KL-VOI target]
       - EXACT 248,320-vocab KL(p_next || p_c) [Rao-Blackwellized marginal KL-VOI target]
       - EAT (arXiv:2509.26522): exact answer entropy H(p_c) after </think>
       - DEER (arXiv:2504.15895): trial-answer confidence (first-token max prob & mean answer token prob)
       - Dynasor/Step-KL: exact KL(p_c || p_prev) + consecutive identical answer run-length
       - Exact parsed answer & correctness at every checkpoint c
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from axiom34.cot_voi.phase0_audit import (
    batched_generate,
    build_prompt,
    extract_mc_letter,
    extract_number,
    split_think_and_answer,
)
from axiom34.cot_voi.qwen35_loader import load_qwen35_4b

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CKPTS = [64, 128, 192, 256, 384, 512, 768, 1024]


def normalize_squad_text(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score_squad2(pred: str, gold_answers: List[str], is_unanswerable: bool) -> bool:
    p = pred.strip().lower()
    says_unans = ("unanswerable" in p) or ("not contain" in p) or ("cannot be determined" in p) or ("no answer" in p)
    if is_unanswerable:
        return bool(says_unans)
    if says_unans:
        return False
    pn = normalize_squad_text(pred)
    if not pn:
        return False
    ptoks = set(pn.split())
    for g in gold_answers:
        gn = normalize_squad_text(g)
        if not gn:
            continue
        if gn in pn or pn in gn:
            return True
        gtoks = set(gn.split())
        common = len(ptoks & gtoks)
        if common > 0:
            f1 = 2 * common / (len(ptoks) + len(gtoks))
            if f1 >= 0.5:
                return True
    return False


@torch.no_grad()
def extract_zerofork_states(model, tok, prompt: str, think_ids: List[int], active_ckpts: List[int]):
    """ONE single forward pass over [prompt, think] -> exact h_t, dh_t, and zero-fork token entropy at all checkpoints!"""
    p_ids = tok.encode(prompt, add_special_tokens=False)
    full_ids = p_ids + think_ids
    P = len(p_ids)
    inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.model(input_ids=inp, use_cache=False, output_hidden_states=True, return_dict=True)
        h_all = out.last_hidden_state[0]  # (L, D) final layer (L=32)
        h_mid_all = out.hidden_states[20][0]  # (L, D) mid-deep layer (L=20)

    # Compute logits ONLY at needed positions (16-token windows ending at each ckpt) -> tiny memory!
    win_positions = set()
    for c in active_ckpts:
        idx_end = P + min(c, len(think_ids)) - 1
        for pos in range(max(P, idx_end - 15), idx_end + 1):
            win_positions.add(pos)
    pos_list = sorted(win_positions)
    pos_t = torch.tensor(pos_list, dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg = model.lm_head(h_all[pos_t]).float()
    lp = F.log_softmax(lg, dim=-1)
    ent_vec = -(lp.exp() * lp).sum(dim=-1).cpu().numpy()
    ent_map = {pos: float(e) for pos, e in zip(pos_list, ent_vec)}

    hs, dhs, hmids, tok_ents = [], [], [], []
    for c in active_ckpts:
        idx = P + min(c, len(think_ids)) - 1
        idx_prev = max(P, idx - 32)
        h_t = h_all[idx].detach().to(torch.float16).cpu()
        dh_t = (h_all[idx].float() - h_all[idx_prev].float()).to(torch.float16).cpu()
        h_mid_t = h_mid_all[idx].detach().to(torch.float16).cpu()
        w_ents = [ent_map[pos] for pos in range(max(P, idx - 15), idx + 1) if pos in ent_map]
        hs.append(h_t)
        dhs.append(dh_t)
        hmids.append(h_mid_t)
        tok_ents.append(float(np.mean(w_ents)) if w_ents else 0.0)

    del inp, out, h_all, h_mid_all, lg, lp
    return torch.stack(hs, dim=0), torch.stack(dhs, dim=0), torch.stack(hmids, dim=0), tok_ents


@torch.no_grad()
def probe_checkpoints_for_trace(
    model,
    tok,
    prompt: str,
    think_ids: List[int],
    active_ckpts: List[int],
    exit_suffix: str,
    max_ans_toks: int,
    task: str,
    gold_meta,
):
    """Evaluate forced-exit answer distributions + exact 248K-vocab KL(p_fin || p_c), EAT, DEER, Step-KL."""
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    forced_prompts = [
        prompt + tok.decode(think_ids[:c], skip_special_tokens=False) + exit_suffix
        for c in active_ckpts
    ]

    # Run in micro-batches of 4 (low VRAM, zero OOM!)
    logp_first_list = []
    eat_ent = []
    deer_maxp = []
    deer_meanp = []
    preds = []
    corrects = []
    raw_answers = []

    for s0 in range(0, len(forced_prompts), 4):
        sub = forced_prompts[s0 : s0 + 4]
        enc = tok(sub, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        in_len = enc.input_ids.shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_ans_toks,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        # First answer token distribution (exact 248,320-vocab log_softmax!)
        sc0 = out.scores[0].float()  # (B, V)
        lp0 = F.log_softmax(sc0, dim=-1)
        p0 = lp0.exp()
        ent0 = (-(p0 * lp0).sum(dim=-1)).cpu().tolist()
        maxp0 = p0.max(dim=-1).values.cpu().tolist()

        # Mean token confidence across generated answer tokens (DEER!)
        seqs = out.sequences[:, in_len:]  # (B, T_gen)
        step_probs = []
        for t, sc_t in enumerate(out.scores):
            pt = F.softmax(sc_t.float(), dim=-1)
            tok_t = seqs[:, t]
            step_probs.append(pt[torch.arange(seqs.shape[0], device="cuda"), tok_t])
        step_probs_t = torch.stack(step_probs, dim=1)  # (B, T_gen)

        eos_id = tok.eos_token_id
        for b in range(seqs.shape[0]):
            g = seqs[b].cpu().tolist()
            if eos_id in g:
                cut = g.index(eos_id)
                g_clean = g[:cut]
                mp = step_probs_t[b, : max(1, cut)].mean().item()
            else:
                g_clean = g
                mp = step_probs_t[b].mean().item()
            ans_txt = tok.decode(g_clean, skip_special_tokens=True)
            # For GSM8K/ARC where exit_suffix ends with `\boxed{`, stop before `}` for clean DEER confidence
            if "}" in ans_txt and task in ("gsm", "arc"):
                ans_prefix = ans_txt.split("}", 1)[0]
                n_box = max(1, len(tok.encode(ans_prefix, add_special_tokens=False)))
                mp = step_probs_t[b, : min(n_box, step_probs_t.shape[1])].mean().item()

            if task == "gsm":
                pred = extract_number("\\boxed{" + ans_txt)
                ok = (pred == gold_meta)
            elif task == "math":
                # Clean normalized match for MATH-500 (exact string or numeric match inside \boxed{})
                raw_box = ans_txt.split("}", 1)[0].strip() if "}" in ans_txt else ans_txt.strip()
                pred = raw_box.replace(" ", "").replace("$", "")
                g_norm = str(gold_meta).strip().replace(" ", "").replace("$", "")
                p_num = extract_number("\\boxed{" + ans_txt)
                g_num = extract_number("\\boxed{" + str(gold_meta) + "}")
                ok = (pred == g_norm) or (p_num is not None and g_num is not None and p_num == g_num and g_norm == g_num)
            elif task == "arc":
                pred = extract_mc_letter("\\boxed{" + ans_txt)
                ok = (pred == gold_meta)
            else:
                pred = ans_txt.strip()
                ok = score_squad2(pred, gold_meta["answers"], gold_meta["is_unans"])

            logp_first_list.append(lp0[b].cpu())  # keep briefly on CPU for exact KL across checkpoints
            eat_ent.append(float(ent0[b]))
            deer_maxp.append(float(maxp0[b]))
            deer_meanp.append(float(mp))
            preds.append(pred)
            corrects.append(bool(ok))
            raw_answers.append(ans_txt[:60])

        del enc, out, sc0, lp0, p0, step_probs_t
        torch.cuda.empty_cache()

    # Exact 248,320-vocab KL divergences across the checkpoint trajectory!
    lp_mat = torch.stack(logp_first_list, dim=0)  # (M, V) fp32 on CPU
    M = lp_mat.shape[0]
    lp_fin = lp_mat[-1]
    p_fin = lp_fin.exp()
    kl_to_final = []
    kl_to_next = []
    step_kl = []
    run_len = []
    cur_run = 1
    for i in range(M):
        kl_f = float((p_fin * (lp_fin - lp_mat[i])).sum().clamp(0.0, 20.0).item())
        kl_to_final.append(kl_f)
        if i + 1 < M:
            p_nx = lp_mat[i + 1].exp()
            kl_n = float((p_nx * (lp_mat[i + 1] - lp_mat[i])).sum().clamp(0.0, 20.0).item())
            kl_to_next.append(kl_n)
        else:
            kl_to_next.append(0.0)
        if i == 0:
            step_kl.append(float(eat_ent[0]))  # no prev step
            run_len.append(1)
        else:
            p_cur = lp_mat[i].exp()
            sk = float((p_cur * (lp_mat[i] - lp_mat[i - 1])).sum().clamp(0.0, 20.0).item())
            step_kl.append(sk)
            if preds[i] is not None and preds[i] == preds[i - 1]:
                cur_run += 1
            else:
                cur_run = 1
            run_len.append(cur_run)

    return {
        "kl_to_final": kl_to_final,
        "kl_to_next": kl_to_next,
        "eat_ent": eat_ent,
        "deer_maxp": deer_maxp,
        "deer_meanp": deer_meanp,
        "step_kl": step_kl,
        "run_len": run_len,
        "preds": preds,
        "corrects": corrects,
        "raw_answers": raw_answers,
    }


def collect_split(
    model,
    tok,
    split_name: str,
    task: str,
    prompts: List[str],
    golds: List,
    exit_suffix: str,
    max_ans_toks: int,
    max_new_tokens: int = 1024,
    batch_size: int = 10,
    seed_base: int = 100,
):
    out_p = CACHE_DIR / f"{split_name}.pt"
    raw_p = CACHE_DIR / f"{split_name}_raw.json"
    if out_p.exists():
        print(f"[SKIP] {split_name} already cached at {out_p}", flush=True)
        return

    t0 = time.perf_counter()
    N = len(prompts)
    if raw_p.exists():
        raw_saved = json.loads(raw_p.read_text(encoding="utf-8"))
        if len(raw_saved) == N:
            all_gtxt = raw_saved
            print(f"\n=== Resuming {split_name} from cached raw texts ({raw_p}) ===", flush=True)
        else:
            all_gtxt = None
    else:
        all_gtxt = None

    if all_gtxt is None:
        print(f"\n=== Collecting {split_name} (N={N}, task={task}, max_new_tokens={max_new_tokens}) ===", flush=True)
        all_gtxt = []
        for b0 in range(0, N, batch_size):
            sub_p = prompts[b0 : b0 + batch_size]
            gids, gtxt, dt = batched_generate(
                model, tok, sub_p, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, seed=seed_base + b0
            )
            all_gtxt.extend(gtxt)
            torch.cuda.empty_cache()
            print(
                f"  [{split_name}] gen {min(b0+batch_size, N):3d}/{N} | {sum(len(x) for x in gids)/max(dt,1e-6):.1f} agg tok/s | elapsed {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        raw_p.write_text(json.dumps(all_gtxt), encoding="utf-8")

    records = []
    t_pr = time.perf_counter()
    for i, (prompt, gtxt, gold) in enumerate(zip(prompts, all_gtxt, golds)):
        think_txt, ans_txt, closed = split_think_and_answer(gtxt)
        think_ids = tok.encode(think_txt, add_special_tokens=False)
        tlen = len(think_ids)
        if tlen == 0:
            continue
        # Active checkpoints strictly < tlen, plus exact final endpoint tlen!
        active_ckpts = [c for c in CKPTS if c < tlen] + [tlen]
        h_mat, dh_mat, hmid_mat, tok_ents = extract_zerofork_states(model, tok, prompt, think_ids, active_ckpts)
        probe = probe_checkpoints_for_trace(
            model, tok, prompt, think_ids, active_ckpts, exit_suffix, max_ans_toks, task, gold
        )
        # Save prefix text snippets at each checkpoint for Reviewer-2 cue-word baseline!
        ckpt_texts = [tok.decode(think_ids[max(0, c - 48) : c], skip_special_tokens=False) for c in active_ckpts]
        records.append(
            {
                "i": i,
                "task": task,
                "gold": gold,
                "think_len": tlen,
                "closed": closed,
                "ckpts": active_ckpts,
                "ckpt_tail_texts": ckpt_texts,
                "h": h_mat,        # (M, 2560) fp16 layer 32
                "dh": dh_mat,      # (M, 2560) fp16 velocity
                "h_mid": hmid_mat, # (M, 2560) fp16 layer 20
                "tok_ent": tok_ents,
                **probe,
            }
        )
        if (i + 1) % 20 == 0 or (i + 1) == N:
            fin_acc = np.mean([r["corrects"][-1] for r in records])
            b64_acc = np.mean([r["corrects"][0] for r in records])
            mean_tl = np.mean([r["think_len"] for r in records])
            print(
                f"  [{split_name}] probed {i+1:3d}/{N} | mean_think={mean_tl:.0f} | acc@first={b64_acc:.3f} -> acc@final={fin_acc:.3f} | probe_time={time.perf_counter()-t_pr:.1f}s",
                flush=True,
            )

    torch.save({"split": split_name, "task": task, "ckpts_grid": CKPTS, "records": records}, out_p)
    print(f"SAVED {out_p} ({len(records)} traces, total {time.perf_counter()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm_train_n", type=int, default=80)
    ap.add_argument("--gsm_test_n", type=int, default=60)
    ap.add_argument("--arc_test_n", type=int, default=60)
    ap.add_argument("--squad_each_n", type=int, default=30)
    ap.add_argument("--math_test_n", type=int, default=60)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.gsm_train_n = 2
        args.gsm_test_n = 0
        args.arc_test_n = 0
        args.squad_each_n = 0
        args.math_test_n = 0
        args.max_new_tokens = 256

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model, tok = load_qwen35_4b()
    print(f"Loaded Qwen3.5-4B! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 1. GSM8K Train (ONLY split used to train KL-VOI probe — 100% self-supervised!)
    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split=f"train[:{args.gsm_train_n}]")
    p_gsm_tr = [
        build_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}", True)
        for ex in ds_gsm_tr
    ]
    g_gsm_tr = [extract_number(ex["answer"]) for ex in ds_gsm_tr]
    collect_split(
        model, tok, "gsm_train", "gsm", p_gsm_tr, g_gsm_tr,
        exit_suffix="\n</think>\n\nTherefore, the final answer is \\boxed{",
        max_ans_toks=16, max_new_tokens=args.max_new_tokens, seed_base=1000,
    )

    # 2. GSM8K Test
    if args.gsm_test_n > 0:
        ds_gsm_te = load_dataset("openai/gsm8k", "main", split=f"test[:{args.gsm_test_n}]")
        p_gsm_te = [
            build_prompt(tok, f"Please reason step by step, and put your final numeric answer within \\boxed{{}}.\n\nProblem: {ex['question']}", True)
            for ex in ds_gsm_te
        ]
        g_gsm_te = [extract_number(ex["answer"]) for ex in ds_gsm_te]
        collect_split(
            model, tok, "gsm_test", "gsm", p_gsm_te, g_gsm_te,
            exit_suffix="\n</think>\n\nTherefore, the final answer is \\boxed{",
            max_ans_toks=16, max_new_tokens=args.max_new_tokens, seed_base=2000,
        )

    # 3. ARC-Challenge Test (100% ZERO-SHOT!)
    if args.arc_test_n > 0:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=f"test[:{args.arc_test_n}]")
        p_arc, g_arc = [], []
        for ex in ds_arc:
            labs, txts = ex["choices"]["label"], ex["choices"]["text"]
            ch_str = "\n".join(f"{l}. {t}" for l, t in zip(labs, txts))
            p_arc.append(
                build_prompt(
                    tok,
                    f"Answer the multiple-choice science question. Put only the single option letter in \\boxed{{}}.\n\nQuestion: {ex['question']}\n{ch_str}",
                    True,
                )
            )
            g_arc.append(ex["answerKey"])
        collect_split(
            model, tok, "arc_test", "arc", p_arc, g_arc,
            exit_suffix="\n</think>\n\nThe correct answer is \\boxed{",
            max_ans_toks=8, max_new_tokens=args.max_new_tokens, seed_base=3000,
        )

    # 4. SQuAD 2.0 Validation (Answerable + Official Unanswerable — 100% ZERO-SHOT!)
    if args.squad_each_n > 0:
        ds_sq = load_dataset("rajpurkar/squad_v2", split="validation")
        sq_ans = [ex for ex in ds_sq if len(ex["answers"]["text"]) > 0][: args.squad_each_n]
        sq_unans = [ex for ex in ds_sq if len(ex["answers"]["text"]) == 0][: args.squad_each_n]
        sq_all = sq_ans + sq_unans
        p_sq = [
            build_prompt(
                tok,
                f"Read the context and answer the question concisely. If the context does not contain the answer, reply exactly 'Unanswerable'.\n\nContext: {ex['context'][:1200]}\n\nQuestion: {ex['question']}",
                True,
            )
            for ex in sq_all
        ]
        g_sq = [{"answers": ex["answers"]["text"], "is_unans": len(ex["answers"]["text"]) == 0} for ex in sq_all]
        collect_split(
            model, tok, "squad2_val", "squad2", p_sq, g_sq,
            exit_suffix="\n</think>\n\n",
            max_ans_toks=24, max_new_tokens=args.max_new_tokens, seed_base=4000,
        )

    # 5. MATH-500 Competition Math (100% ZERO-SHOT hard reasoning!)
    if args.math_test_n > 0:
        ds_m = load_dataset("HuggingFaceH4/MATH-500", split=f"test[:{args.math_test_n}]")
        p_m = [
            build_prompt(tok, f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\nProblem: {ex['problem']}", True)
            for ex in ds_m
        ]
        g_m = [ex["answer"] for ex in ds_m]
        collect_split(
            model, tok, "math500_test", "math", p_m, g_m,
            exit_suffix="\n</think>\n\nTherefore, the final answer is \\boxed{",
            max_ans_toks=20, max_new_tokens=args.max_new_tokens, seed_base=5000,
        )
    print("\nALL REQUESTED SPLITS COLLECTED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
