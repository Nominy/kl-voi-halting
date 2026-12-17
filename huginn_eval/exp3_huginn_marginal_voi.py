"""Theorem 2 Validation on Huginn-3.5B: Marginal KL-VOI (dKL / dk) vs Total KL-VOI vs Fixed k=8.

Motivation from Test #2A:
  Huginn's fixed-k FineWeb curve has a 10:1 concavity cliff from k=4->8 (0.096 nats/step)
  to k=8->16 (0.0095 nats/step). Total KL-VOI predicted remaining KL to k=32 without accounting
  for step cost delta_k, so at the exact corner k=8 it tied Fixed k=8 (2.9616 vs 2.9571).
  By Lagrangian optimization, optimal adaptive halting compares MARGINAL KL gain per step:
      mVOI(k) = E[ KL(p^(k + delta) || p^(k)) / delta ] <= lambda.

Protocol (100% Zero-Shot, Zero Benchmark Leakage):
  - Freeze Huginn-3.5B (7.14 GB bf16).
  - Train a 5.4M-param Marginal KL-VOI head strictly on FineWeb (300 steps, predicting
    log1p(KL(p^(k+delta) || p^(k)) / delta) for delta in {1, 2, 4}).
  - Evaluate 100% ZERO-SHOT on FineWeb Val, LAMBADA-OpenAI (400), and ARC-Challenge (300, right-padded batched)
    across BOTH grid (4, 8, 16) AND fine-grained grid (4, 6, 8, 10, 12, 16)!
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from axiom34.huginn_eval.exp1_huginn_klvoi import (
    CKPT_DIR,
    OUT_DIR,
    HuginnVOIHead,
    _compute_pareto_grid,
    _interp_at_k,
    huginn_unroll_trajectory,
    load_fineweb_text_chunks,
    load_huginn,
)
from axiom34.train import _fast_auroc, _fast_spearman, wsd_lr_mult


def train_marginal_voi_head_on_fineweb(model, tok, steps: int = 300, batch_size: int = 2, seq_len: int = 256, device: str = "cuda") -> HuginnVOIHead:
    """Train 5.4M Marginal KL-VOI head strictly on FineWeb predicting log1p(KL(p^(k+d)||p^(k)) / d)."""
    head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=0.01, fused=True)

    train_seqs = load_fineweb_text_chunks(tok, n_chunks=steps * batch_size + 32, seq_len=seq_len, offset_toks=0, is_val=False)
    # Sample pairs (k, k+delta) covering k in [2..14] and delta in {2, 4}
    pairs = [(2, 4), (3, 5), (4, 6), (4, 8), (6, 8), (6, 10), (8, 10), (8, 12), (8, 16), (10, 14), (12, 16), (16, 20)]
    rng = np.random.default_rng(2027)
    t0 = time.perf_counter()
    print(f"[Train Marginal KL-VOI on Frozen Huginn-3.5B] steps={steps} bs={batch_size} T={seq_len}", flush=True)

    for step in range(steps):
        mult = wsd_lr_mult(step, steps, warmup_frac=0.08, decay_frac=0.25)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * mult

        b_seqs = [train_seqs[(step * batch_size + j) % len(train_seqs)] for j in range(batch_size)]
        xb = torch.stack([s[:-1] for s in b_seqs]).to(device)

        # Pick 2 pairs per step -> 1 single unroll up to max(k2)
        p1 = pairs[int(rng.integers(0, len(pairs)))]
        p2 = pairs[int(rng.integers(0, len(pairs)))]
        chosen_pairs = [p1, p2]
        rec_ks = tuple(sorted(set([p1[0], p1[1], p2[0], p2[1]])))
        traj = huginn_unroll_trajectory(model, xb, rec_ks, seed=step + 5000)

        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for (k1, k2) in chosen_pairs:
            with torch.no_grad():
                lp1 = F.log_softmax(traj["logits"][k1], dim=-1)
                lp2 = F.log_softmax(traj["logits"][k2], dim=-1)
                kl = (lp2.exp() * (lp2 - lp1)).sum(dim=-1).clamp(0.0, 20.0)
                # Marginal KL per step, log1p-scaled for smooth regression across 10:1 slope range
                tgt = torch.log1p(kl / float(k2 - k1))
            pred = head(traj["z"][k1], traj["dz"][k1])
            loss = loss + F.smooth_l1_loss(pred, tgt, beta=0.25)
        loss = loss / len(chosen_pairs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        if (step + 1) % 60 == 0 or (step + 1) == steps:
            print(f"  step {step+1:3d}/{steps} | mvoi_loss={loss.item():.5f} | {time.perf_counter()-t0:.1f}s", flush=True)

    return head.eval()


def summarize_grid(metric_k: np.ndarray, scores: Dict[str, np.ndarray], ks: Tuple[int, ...], higher_is_better: bool):
    p = _compute_pareto_grid(metric_k, scores, ks, higher_is_better=higher_is_better)
    return {
        "ks": list(ks),
        "fixed_k": {str(k): round(float(metric_k[i].mean()), 5) for i, k in enumerate(ks)},
        "at_k6": {n: _interp_at_k(pts, 6.0) for n, pts in p.items()},
        "at_k8": {n: _interp_at_k(pts, 8.0) for n, pts in p.items()},
        "at_k10": {n: _interp_at_k(pts, 10.0) for n, pts in p.items()},
        "at_k12": {n: _interp_at_k(pts, 12.0) for n, pts in p.items()},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model, tok = load_huginn()
    print(f"Loaded Huginn-3.5B! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Load cached Total KL-VOI head from Test #2A
    tot_head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).cuda().eval()
    tot_head.load_state_dict(torch.load(CKPT_DIR / "huginn_klvoi_head.pt", map_location="cuda", weights_only=True))

    # Train or load Marginal KL-VOI head
    m_ckpt = CKPT_DIR / "huginn_marginal_klvoi_head.pt"
    if m_ckpt.exists():
        marg_head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).cuda().eval()
        marg_head.load_state_dict(torch.load(m_ckpt, map_location="cuda", weights_only=True))
    else:
        marg_head = train_marginal_voi_head_on_fineweb(model, tok, steps=300)
        torch.save({k: v.cpu() for k, v in marg_head.state_dict().items()}, m_ckpt)

    # Evaluate on fine-grained grid ks_fine = (4, 6, 8, 10, 12, 16) AND subset (4, 8, 16)!
    torch.set_grad_enabled(False)
    ks_fine = (4, 6, 8, 10, 12, 16)
    rec_all = (3, 4, 6, 8, 10, 12, 16)
    sub_idx = [0, 2, 5]  # indices of (4, 8, 16) inside ks_fine

    # 1. FineWeb Val (32 x 256)
    print("\n1. FineWeb Val (Marginal vs Total KL-VOI vs Baselines)...", flush=True)
    val_seqs = load_fineweb_text_chunks(tok, n_chunks=32, seq_len=256, offset_toks=50_000_000, is_val=True)
    K, N = len(ks_fine), len(val_seqs) * 256
    ce_k = np.empty((K, N), dtype=np.float32)
    sc = {n: np.empty((K - 1, N), dtype=np.float32) for n in ("marg_kl_voi", "total_kl_voi", "latent_diff", "entropy", "step_kl")}
    off = 0
    for idx, seq in enumerate(val_seqs):
        xb = seq[:-1].unsqueeze(0).cuda()
        yb = seq[1:].cuda()
        tr = huginn_unroll_trajectory(model, xb, rec_all, seed=10000 + idx)
        prev_lp = F.log_softmax(tr["logits"][3][0], dim=-1)
        for ki, k in enumerate(ks_fine):
            lg = tr["logits"][k][0]
            ce_k[ki, off : off + 256] = F.cross_entropy(lg, yb, reduction="none").cpu().numpy()
            lp = F.log_softmax(lg, dim=-1)
            if ki < K - 1:
                zk, dzk = tr["z"][k][0], tr["dz"][k][0]
                sc["marg_kl_voi"][ki, off : off + 256] = marg_head(zk, dzk).cpu().numpy()
                sc["total_kl_voi"][ki, off : off + 256] = tot_head(zk, dzk).cpu().numpy()
                sc["latent_diff"][ki, off : off + 256] = (dzk.float().norm(dim=-1) / (zk.float().norm(dim=-1) + 1e-6)).cpu().numpy()
                sc["entropy"][ki, off : off + 256] = (-(lp.exp() * lp).sum(dim=-1)).cpu().numpy()
                sc["step_kl"][ki, off : off + 256] = (lp.exp() * (lp - prev_lp)).sum(dim=-1).cpu().numpy()
            prev_lp = lp
        off += 256
    sc["random"] = np.random.default_rng(42).random((K - 1, N), dtype=np.float32)
    res_fw = {
        "grid_fine_4_6_8_10_12_16": summarize_grid(ce_k, sc, ks_fine, higher_is_better=False),
        "grid_coarse_4_8_16": summarize_grid(ce_k[sub_idx], {n: arr[[0, 2]] for n, arr in sc.items()}, (4, 8, 16), higher_is_better=False),
    }
    print("  FineWeb Fine Grid @k=8  :", res_fw["grid_fine_4_6_8_10_12_16"]["at_k8"])
    print("  FineWeb Coarse Grid @k=8:", res_fw["grid_coarse_4_8_16"]["at_k8"])
    print("  FineWeb Fixed k         :", res_fw["grid_fine_4_6_8_10_12_16"]["fixed_k"])

    # 2. LAMBADA-OpenAI (400)
    print("\n2. LAMBADA-OpenAI (400)...", flush=True)
    ds_lam = load_dataset("EleutherAI/lambada_openai", "en", split="test[:400]")
    acc_k = np.zeros((K, 400), dtype=np.float32)
    lce_k = np.zeros((K, 400), dtype=np.float32)
    lsc = {n: np.zeros((K - 1, 400), dtype=np.float32) for n in ("marg_kl_voi", "total_kl_voi", "latent_diff", "entropy", "step_kl")}
    valid = 0
    for idx, ex in enumerate(ds_lam):
        parts = ex["text"].rstrip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        c_ids = tok.encode(parts[0], add_special_tokens=True)
        w_ids = tok.encode(" " + parts[1], add_special_tokens=False)
        if not w_ids:
            continue
        full = c_ids + w_ids
        start = len(c_ids)
        xb = torch.tensor([full], dtype=torch.long, device="cuda")
        tgt = torch.tensor(w_ids, dtype=torch.long, device="cuda")
        tr = huginn_unroll_trajectory(model, xb, rec_all, seed=20000 + idx)
        prev_lp = F.log_softmax(tr["logits"][3][0, start - 1], dim=-1)
        for ki, k in enumerate(ks_fine):
            lg = tr["logits"][k][0, start - 1 : len(full) - 1]
            lce_k[ki, valid] = F.cross_entropy(lg, tgt, reduction="sum").item()
            acc_k[ki, valid] = float((lg.argmax(-1) == tgt).all().item())
            lp0 = F.log_softmax(lg[0], dim=-1)
            if ki < K - 1:
                zk, dzk = tr["z"][k][0, start - 1], tr["dz"][k][0, start - 1]
                lsc["marg_kl_voi"][ki, valid] = marg_head(zk, dzk).item()
                lsc["total_kl_voi"][ki, valid] = tot_head(zk, dzk).item()
                lsc["latent_diff"][ki, valid] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                lsc["entropy"][ki, valid] = -(lp0.exp() * lp0).sum().item()
                lsc["step_kl"][ki, valid] = (lp0.exp() * (lp0 - prev_lp)).sum().item()
            prev_lp = lp0
        valid += 1
    acc_k, lce_k = acc_k[:, :valid], lce_k[:, :valid]
    lsc = {n: arr[:, :valid] for n, arr in lsc.items()}
    lsc["random"] = np.random.default_rng(42).random((K - 1, valid), dtype=np.float32)
    res_lam = {
        "n": valid,
        "acc_fine": summarize_grid(acc_k, lsc, ks_fine, higher_is_better=True),
        "ce_fine": summarize_grid(lce_k, lsc, ks_fine, higher_is_better=False),
        "acc_coarse": summarize_grid(acc_k[sub_idx], {n: arr[[0, 2]] for n, arr in lsc.items()}, (4, 8, 16), higher_is_better=True),
        "ce_coarse": summarize_grid(lce_k[sub_idx], {n: arr[[0, 2]] for n, arr in lsc.items()}, (4, 8, 16), higher_is_better=False),
    }
    print("  LAMBADA Fine Acc @k=8  :", res_lam["acc_fine"]["at_k8"])
    print("  LAMBADA Fine CE  @k=8  :", res_lam["ce_fine"]["at_k8"])
    print("  LAMBADA Fixed k Acc    :", res_lam["acc_fine"]["fixed_k"])

    # 3. ARC-Challenge (300, right-padded batched choices -> 3.5x faster!)
    print("\n3. ARC-Challenge (300, right-padded batched)...", flush=True)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds_arc:
        labs = ex["choices"]["label"]
        if ex["answerKey"] in labs:
            c_ids = tok.encode(f"Question: {ex['question']}\nAnswer:", add_special_tokens=True)
            ch_ids = [tok.encode(" " + c.strip(), add_special_tokens=False) for c in ex["choices"]["text"]]
            items.append((c_ids, ch_ids, labs.index(ex["answerKey"])))
        if len(items) >= 300:
            break
    Na = len(items)
    a_acc = np.zeros((K, Na), dtype=np.float32)
    asc = {n: np.zeros((K - 1, Na), dtype=np.float32) for n in ("marg_kl_voi", "total_kl_voi", "latent_diff", "entropy", "step_kl")}
    for idx, (c_ids, ch_ids_list, label) in enumerate(items):
        seqs = [c_ids + ch for ch in ch_ids_list]
        max_l = max(len(s) for s in seqs)
        xb = torch.zeros((len(seqs), max_l), dtype=torch.long, device="cuda")
        for b, s in enumerate(seqs):
            xb[b, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
        tr = huginn_unroll_trajectory(model, xb, rec_all, seed=30000 + idx)
        start = len(c_ids)
        prev_lp = F.log_softmax(tr["logits"][3][0, start - 1], dim=-1)
        for ki, k in enumerate(ks_fine):
            scores_ch = []
            for b, ch in enumerate(ch_ids_list):
                if not ch:
                    scores_ch.append(-1e9)
                    continue
                tgt = torch.tensor(ch, dtype=torch.long, device="cuda")
                lp = F.log_softmax(tr["logits"][k][b, start - 1 : start - 1 + len(ch)], dim=-1)
                scores_ch.append(lp[torch.arange(len(ch), device="cuda"), tgt].mean().item())
            a_acc[ki, idx] = 1.0 if int(np.argmax(scores_ch)) == label else 0.0
            lp_q = F.log_softmax(tr["logits"][k][0, start - 1], dim=-1)
            if ki < K - 1:
                zk, dzk = tr["z"][k][0, start - 1], tr["dz"][k][0, start - 1]
                asc["marg_kl_voi"][ki, idx] = marg_head(zk, dzk).item()
                asc["total_kl_voi"][ki, idx] = tot_head(zk, dzk).item()
                asc["latent_diff"][ki, idx] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                asc["entropy"][ki, idx] = -(lp_q.exp() * lp_q).sum().item()
                asc["step_kl"][ki, idx] = (lp_q.exp() * (lp_q - prev_lp)).sum().item()
            prev_lp = lp_q
    asc["random"] = np.random.default_rng(42).random((K - 1, Na), dtype=np.float32)
    res_arc = {
        "n": Na,
        "acc_fine": summarize_grid(a_acc, asc, ks_fine, higher_is_better=True),
        "acc_coarse": summarize_grid(a_acc[sub_idx], {n: arr[[0, 2]] for n, arr in asc.items()}, (4, 8, 16), higher_is_better=True),
    }
    print("  ARC-C Fine Acc @k=8    :", res_arc["acc_fine"]["at_k8"])
    print("  ARC-C Fixed k Acc      :", res_arc["acc_fine"]["fixed_k"])

    out = {"fineweb_val": res_fw, "lambada": res_lam, "arc_challenge": res_arc}
    out_p = OUT_DIR / "test2c_huginn_marginal_klvoi.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
