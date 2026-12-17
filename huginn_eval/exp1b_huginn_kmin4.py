"""Test #2A Follow-Up: k_min = 4 Halting Check on Huginn-3.5B (Zero Retraining!).
Uses the EXACT cached FineWeb-only `huginn_klvoi_head.pt` from Test #2A and tests whether
forbidding exits during Huginn's random-init denoising floor (k=1..2) allows KL-VOI to
beat Uniform Fixed k=8 and Huginn's LatentDiff/Cosine/Step-KL/Entropy on:
  - FineWeb Val (32 x 256)
  - LAMBADA-OpenAI (400)
  - ARC-Challenge (300)
Evaluates BOTH grid A: ks=(4, 8, 16) and grid B: ks=(4, 8, 16, 32) from the same unroll!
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
from axiom34.train import _fast_auroc, _fast_spearman


def summarize_grid(metric_k: np.ndarray, scores: Dict[str, np.ndarray], ks: Tuple[int, ...], higher_is_better: bool):
    p = _compute_pareto_grid(metric_k, scores, ks, higher_is_better=higher_is_better)
    out = {
        "ks": list(ks),
        "fixed_k": {str(k): round(float(metric_k[i].mean()), 5) for i, k in enumerate(ks)},
        "at_k6": {n: _interp_at_k(pts, 6.0) for n, pts in p.items()},
        "at_k8": {n: _interp_at_k(pts, 8.0) for n, pts in p.items()},
        "at_k10": {n: _interp_at_k(pts, 10.0) for n, pts in p.items()},
        "at_k12": {n: _interp_at_k(pts, 12.0) for n, pts in p.items()},
    }
    return out


@torch.no_grad()
def eval_fineweb_kmin4(model, voi_head: HuginnVOIHead, tok, n_seqs: int = 32, seq_len: int = 256, device: str = "cuda"):
    ks_all = (4, 8, 16, 32)
    val_seqs = load_fineweb_text_chunks(tok, n_chunks=n_seqs, seq_len=seq_len, offset_toks=50_000_000, is_val=True)
    K = len(ks_all)
    N = len(val_seqs) * seq_len
    ce_k = np.empty((K, N), dtype=np.float32)
    sc = {name: np.empty((K - 1, N), dtype=np.float32) for name in ("kl_voi", "latent_diff", "cosine", "entropy", "step_kl")}

    off = 0
    for idx, seq in enumerate(val_seqs):
        xb = seq[:-1].unsqueeze(0).to(device)
        yb = seq[1:].to(device)
        # Include k=3 so Step-KL at k=4 has a real previous step (no uniform-init artifact!)
        traj = huginn_unroll_trajectory(model, xb, (3, 4, 8, 16, 32), seed=10000 + idx)
        lp3 = F.log_softmax(traj["logits"][3][0], dim=-1)
        prev_lp = lp3
        for ki, k in enumerate(ks_all):
            lg = traj["logits"][k][0]
            ce_k[ki, off : off + seq_len] = F.cross_entropy(lg, yb, reduction="none").cpu().numpy()
            lp = F.log_softmax(lg, dim=-1)
            if ki < K - 1:
                zk = traj["z"][k][0]
                dzk = traj["dz"][k][0]
                sc["kl_voi"][ki, off : off + seq_len] = voi_head(zk, dzk).cpu().numpy()
                sc["latent_diff"][ki, off : off + seq_len] = (dzk.float().norm(dim=-1) / (zk.float().norm(dim=-1) + 1e-6)).cpu().numpy()
                sc["cosine"][ki, off : off + seq_len] = (1.0 - F.cosine_similarity(zk.float(), (zk - dzk).float(), dim=-1)).cpu().numpy()
                sc["entropy"][ki, off : off + seq_len] = (-(lp.exp() * lp).sum(dim=-1)).cpu().numpy()
                sc["step_kl"][ki, off : off + seq_len] = (lp.exp() * (lp - prev_lp)).sum(dim=-1).cpu().numpy()
            prev_lp = lp
        off += seq_len

    rng = np.random.default_rng(42)
    sc["random"] = rng.random((K - 1, N), dtype=np.float32)
    gain_4_16 = ce_k[0] - ce_k[2]
    top20 = (gain_4_16 >= np.quantile(gain_4_16, 0.80)).astype(np.float32)
    return {
        "auroc20_k4_to_16": {n: round(_fast_auroc(arr[0], top20), 4) for n, arr in sc.items() if n != "random"},
        "spearman_k4_to_16": {n: round(_fast_spearman(arr[0], gain_4_16), 4) for n, arr in sc.items() if n != "random"},
        "grid_4_8_16": summarize_grid(ce_k[:3], {n: arr[:2] for n, arr in sc.items()}, (4, 8, 16), higher_is_better=False),
        "grid_4_8_16_32": summarize_grid(ce_k, sc, (4, 8, 16, 32), higher_is_better=False),
    }


@torch.no_grad()
def eval_lambada_kmin4(model, voi_head: HuginnVOIHead, tok, n_items: int = 400, device: str = "cuda"):
    ks_all = (4, 8, 16, 32)
    ds = load_dataset("EleutherAI/lambada_openai", "en", split=f"test[:{n_items}]")
    K = len(ks_all)
    acc_k = np.zeros((K, n_items), dtype=np.float32)
    ce_k = np.zeros((K, n_items), dtype=np.float32)
    sc = {name: np.zeros((K - 1, n_items), dtype=np.float32) for name in ("kl_voi", "latent_diff", "cosine", "entropy", "step_kl")}

    valid = 0
    for idx, ex in enumerate(ds):
        parts = ex["text"].rstrip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        c_ids = tok.encode(parts[0], add_special_tokens=True)
        w_ids = tok.encode(" " + parts[1], add_special_tokens=False)
        if not w_ids:
            continue
        full = c_ids + w_ids
        start = len(c_ids)
        xb = torch.tensor([full], dtype=torch.long, device=device)
        tgt = torch.tensor(w_ids, dtype=torch.long, device=device)
        traj = huginn_unroll_trajectory(model, xb, (3, 4, 8, 16, 32), seed=20000 + idx)
        prev_lp = F.log_softmax(traj["logits"][3][0, start - 1], dim=-1)
        for ki, k in enumerate(ks_all):
            lg = traj["logits"][k][0, start - 1 : len(full) - 1]
            ce_k[ki, valid] = F.cross_entropy(lg, tgt, reduction="sum").item()
            acc_k[ki, valid] = float((lg.argmax(-1) == tgt).all().item())
            lp0 = F.log_softmax(lg[0], dim=-1)
            if ki < K - 1:
                zk = traj["z"][k][0, start - 1]
                dzk = traj["dz"][k][0, start - 1]
                sc["kl_voi"][ki, valid] = voi_head(zk, dzk).item()
                sc["latent_diff"][ki, valid] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                sc["cosine"][ki, valid] = (1.0 - F.cosine_similarity(zk.float(), (zk - dzk).float(), dim=-1)).item()
                sc["entropy"][ki, valid] = -(lp0.exp() * lp0).sum().item()
                sc["step_kl"][ki, valid] = (lp0.exp() * (lp0 - prev_lp)).sum().item()
            prev_lp = lp0
        valid += 1

    acc_k, ce_k = acc_k[:, :valid], ce_k[:, :valid]
    sc = {n: arr[:, :valid] for n, arr in sc.items()}
    rng = np.random.default_rng(42)
    sc["random"] = rng.random((K - 1, valid), dtype=np.float32)
    return {
        "n": valid,
        "acc_grid_4_8_16": summarize_grid(acc_k[:3], {n: arr[:2] for n, arr in sc.items()}, (4, 8, 16), higher_is_better=True),
        "ce_grid_4_8_16": summarize_grid(ce_k[:3], {n: arr[:2] for n, arr in sc.items()}, (4, 8, 16), higher_is_better=False),
        "acc_grid_4_8_16_32": summarize_grid(acc_k, sc, (4, 8, 16, 32), higher_is_better=True),
        "ce_grid_4_8_16_32": summarize_grid(ce_k, sc, (4, 8, 16, 32), higher_is_better=False),
    }


@torch.no_grad()
def eval_arc_kmin4(model, voi_head: HuginnVOIHead, tok, n_items: int = 300, device: str = "cuda"):
    ks_all = (4, 8, 16, 32)
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds:
        labs = ex["choices"]["label"]
        if ex["answerKey"] in labs:
            items.append((f"Question: {ex['question']}\nAnswer:", ex["choices"]["text"], labs.index(ex["answerKey"])))
        if len(items) >= n_items:
            break

    K, N = len(ks_all), len(items)
    acc_k = np.zeros((K, N), dtype=np.float32)
    sc = {name: np.zeros((K - 1, N), dtype=np.float32) for name in ("kl_voi", "latent_diff", "cosine", "entropy", "step_kl")}

    for idx, (ctx, choices, label) in enumerate(items):
        c_ids = tok.encode(ctx, add_special_tokens=True)
        traj_c = huginn_unroll_trajectory(model, torch.tensor([c_ids], device=device), (3, 4, 8, 16, 32), seed=30000 + idx)
        prev_lp = F.log_softmax(traj_c["logits"][3][0, -1], dim=-1)
        for ki, k in enumerate(ks_all):
            lp = F.log_softmax(traj_c["logits"][k][0, -1], dim=-1)
            if ki < K - 1:
                zk = traj_c["z"][k][0, -1]
                dzk = traj_c["dz"][k][0, -1]
                sc["kl_voi"][ki, idx] = voi_head(zk, dzk).item()
                sc["latent_diff"][ki, idx] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                sc["cosine"][ki, idx] = (1.0 - F.cosine_similarity(zk.float(), (zk - dzk).float(), dim=-1)).item()
                sc["entropy"][ki, idx] = -(lp.exp() * lp).sum().item()
                sc["step_kl"][ki, idx] = (lp.exp() * (lp - prev_lp)).sum().item()
            prev_lp = lp

        ch_scores = np.full((K, len(choices)), -1e9, dtype=np.float64)
        for ci, ch in enumerate(choices):
            ch_ids = tok.encode(" " + ch.strip(), add_special_tokens=False)
            if not ch_ids:
                continue
            full = c_ids + ch_ids
            start = len(c_ids)
            traj = huginn_unroll_trajectory(model, torch.tensor([full], device=device), ks_all, seed=30000 + idx)
            tgt = torch.tensor(ch_ids, device=device)
            ar = torch.arange(len(ch_ids), device=device)
            for ki, k in enumerate(ks_all):
                lp = F.log_softmax(traj["logits"][k][0, start - 1 : len(full) - 1], dim=-1)
                ch_scores[ki, ci] = lp[ar, tgt].mean().item()
        for ki in range(K):
            acc_k[ki, idx] = 1.0 if int(np.argmax(ch_scores[ki])) == label else 0.0

    rng = np.random.default_rng(42)
    sc["random"] = rng.random((K - 1, N), dtype=np.float32)
    return {
        "n": N,
        "acc_grid_4_8_16": summarize_grid(acc_k[:3], {n: arr[:2] for n, arr in sc.items()}, (4, 8, 16), higher_is_better=True),
        "acc_grid_4_8_16_32": summarize_grid(acc_k, sc, (4, 8, 16, 32), higher_is_better=True),
    }


def main():
    t0 = time.perf_counter()
    model, tok = load_huginn()
    print(f"Loaded Huginn-3.5B! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    # Also log Core block linear module names for Test #2B LoRA setup
    core_linears = [
        (name, tuple(m.weight.shape))
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and ("core_block" in name or "adapter" in name)
    ]
    print("Core/Adapter Linear layers:", core_linears, flush=True)

    voi_head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).cuda().eval()
    voi_head.load_state_dict(torch.load(CKPT_DIR / "huginn_klvoi_head.pt", map_location="cuda", weights_only=True))

    res = {}
    print("\n1. FineWeb Val (k_min=4)...", flush=True)
    res["fineweb_val"] = eval_fineweb_kmin4(model, voi_head, tok)
    print("  AUROC20 k4->16:", res["fineweb_val"]["auroc20_k4_to_16"])
    print("  Grid (4,8,16) @k=8:", res["fineweb_val"]["grid_4_8_16"]["at_k8"])
    print("  Fixed k:", res["fineweb_val"]["grid_4_8_16"]["fixed_k"])

    print("\n2. LAMBADA-OpenAI (400, k_min=4)...", flush=True)
    res["lambada"] = eval_lambada_kmin4(model, voi_head, tok, n_items=400)
    print("  Grid (4,8,16) Acc @k=8:", res["lambada"]["acc_grid_4_8_16"]["at_k8"])
    print("  Grid (4,8,16) CE  @k=8:", res["lambada"]["ce_grid_4_8_16"]["at_k8"])
    print("  Fixed k Acc:", res["lambada"]["acc_grid_4_8_16"]["fixed_k"])

    print("\n3. ARC-Challenge (300, k_min=4)...", flush=True)
    res["arc_challenge"] = eval_arc_kmin4(model, voi_head, tok, n_items=300)
    print("  Grid (4,8,16) Acc @k=8:", res["arc_challenge"]["acc_grid_4_8_16"]["at_k8"])
    print("  Fixed k Acc:", res["arc_challenge"]["acc_grid_4_8_16"]["fixed_k"])

    out_p = OUT_DIR / "test2a_kmin4_huginn.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSAVED: {out_p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
