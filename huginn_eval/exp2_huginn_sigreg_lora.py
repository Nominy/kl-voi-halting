"""Test #2B: SIGReg LoRA Stabilization Ablation on Production 800B-Token Huginn-3.5B Core!

Motivation from Test #2A:
  Pretrained Huginn-3.5B peaks at k=16 and DEGRADES at k=32 on real external benchmarks
  (LAMBADA: 56.25% -> 54.50%; ARC-Challenge: 37.67% -> 36.33%).

Controlled 3-Arm Experiment (exact same batches, depths, seeds, LR, and LoRA topology):
  1. base_huginn   : Untouched pretrained tomg-group-umd/huginn-0125 (k = 4, 8, 16, 32, 48, 64)
  2. lora_nosig    : r=16 LoRA on adapter + 4 core_blocks (6.40M params = 0.18%), trained on
                     50% GSM8K-train + 50% FineWeb-train, K_tot in {8..32}, k_grad=4, SIGReg=0.0
  3. lora_sigreg   : Identical LoRA & data/seeds + LeJEPA SIGReg on recurrent states z^(k)

Real External Benchmarks Evaluated Across k = (4, 8, 16, 32, 48, 64) [48 & 64 are OOD depths!]:
  - FineWeb Val (16 x 256): CE + latent health (rms, sigreg, mean_abs_cos, rel_dz)
  - LAMBADA-OpenAI (200, 100% zero-shot): exact word accuracy & word CE
  - ARC-Challenge (200, 100% zero-shot): 4-way choice accuracy (right-padded batched, verified exact)
  - GSM8K Test (200, in-domain math): answer-token NLL & exact final-number token accuracy
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.checkpoint import checkpoint

from axiom34.huginn_eval.exp1_huginn_klvoi import (
    CKPT_DIR,
    OUT_DIR,
    load_fineweb_text_chunks,
    load_huginn,
)
from axiom34.model import sigreg_loss
from axiom34.train import wsd_lr_mult


class LoRALinear(nn.Module):
    """Zero-dependency LoRA wrapper with exact 0.000e+00 identity at init."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, in_f, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))
        self.enabled = True
        self.reset_lora()

    def reset_lora(self, seed: int | None = None):
        if seed is not None:
            g = torch.Generator(device=self.lora_A.device)
            g.manual_seed(seed)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=g)
        else:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # Compute LoRA delta in bf16/autocast cleanly
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_core_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> List[LoRALinear]:
    """Attach r=16 LoRA to Huginn's adapter + 4 recurrent core_blocks (17 Linear layers, 6.40M params)."""
    loras: List[LoRALinear] = []
    # Adapter
    model.transformer.adapter = LoRALinear(model.transformer.adapter, r=r, alpha=alpha)
    loras.append(model.transformer.adapter)
    # 4 Core SandwichBlocks
    for blk in model.transformer.core_block:
        blk.attn.Wqkv = LoRALinear(blk.attn.Wqkv, r=r, alpha=alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, r=r, alpha=alpha)
        blk.mlp.fc = LoRALinear(blk.mlp.fc, r=r, alpha=alpha)
        blk.mlp.proj = LoRALinear(blk.mlp.proj, r=r, alpha=alpha)
        loras.extend([blk.attn.Wqkv, blk.attn.proj, blk.mlp.fc, blk.mlp.proj])
    return loras


def set_lora_enabled(loras: List[LoRALinear], enabled: bool):
    for m in loras:
        m.enabled = enabled


def reset_all_loras(loras: List[LoRALinear], seed: int = 1234):
    for i, m in enumerate(loras):
        m.reset_lora(seed=seed + i)


def huginn_core_step_differentiable(model, emb: torch.Tensor, z: torch.Tensor, freqs_cis: torch.Tensor, step_idx: int) -> torch.Tensor:
    """Differentiable single Huginn recurrent core step (adapter + 4 SandwichBlocks)."""
    x = model.transformer.adapter(torch.cat([z, emb], dim=-1))
    bidx = torch.tensor(2 + 4 * step_idx, device="cpu", dtype=torch.long)
    for blk in model.transformer.core_block:
        x = blk(x, freqs_cis, bidx, None, None)
        bidx = bidx + 1
    return x


@torch.no_grad()
def huginn_unroll_deep(
    model,
    input_ids: torch.Tensor,
    record_ks: Tuple[int, ...],
    seed: int = 0,
    want_latents: bool = False,
) -> Dict[str, object]:
    """Unroll Huginn cleanly up to max(record_ks) (supports k=48, 64 OOD!)."""
    max_k = max(record_ks)
    rec_set = set(record_ks)
    torch.manual_seed(seed)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        emb, block_idx = model.embed_inputs(input_ids)
        z = model.initialize_state(emb, scale=1.0)
        logits_k = {}
        z_k, dz_k = {}, {}
        for k in range(1, max_k + 1):
            z_prev = z
            z, block_idx, _ = model.iterate_one_step(emb, z, block_idx=block_idx, current_step=k - 1)
            if k in rec_set:
                if want_latents:
                    z_k[k] = z.detach()
                    dz_k[k] = (z - z_prev).detach()
                logits_k[k] = model.predict_from_latents(z).logits.float()
    return {"logits": logits_k, "z": z_k, "dz": dz_k}


def load_gsm8k_formatted(tok, split: str = "train", max_items: int = 2000, max_len: int = 256) -> List[Tuple[torch.Tensor, int]]:
    """Return list of (token_ids, answer_start_idx) for GSM8K train or test."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for ex in ds:
        prompt = f"Question: {ex['question'].strip()}\nAnswer:"
        ans = " " + ex["answer"].strip()
        p_ids = tok.encode(prompt, add_special_tokens=True)
        a_ids = tok.encode(ans, add_special_tokens=False)
        full = p_ids + a_ids
        if len(full) > max_len:
            if split == "test":
                # Keep full prompt + end of answer if slightly long, or skip
                continue
            full = full[:max_len]
        if len(full) <= len(p_ids) + 2:
            continue
        out.append((torch.tensor(full, dtype=torch.long), len(p_ids)))
        if len(out) >= max_items:
            break
    return out


def load_gsm8k_final_answer_items(tok, n_items: int = 200, max_len: int = 384):
    """Load GSM8K test items with exact span of the final number after '#### '."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = []
    for ex in ds:
        raw_ans = ex["answer"].strip()
        if "####" not in raw_ans:
            continue
        cot_part, final_num = raw_ans.rsplit("####", 1)
        prefix = f"Question: {ex['question'].strip()}\nAnswer: {cot_part.strip()}\n####"
        target_str = " " + final_num.strip()
        p_ids = tok.encode(prefix, add_special_tokens=True)
        t_ids = tok.encode(target_str, add_special_tokens=False)
        if not t_ids or len(p_ids) + len(t_ids) > max_len:
            continue
        items.append((p_ids, t_ids))
        if len(items) >= n_items:
            break
    return items


@torch.no_grad()
def measure_z_rms_baseline(model, val_seqs: List[torch.Tensor], device: str = "cuda") -> float:
    """Measure global RMS of Huginn's pretrained z^(8) so SIGReg doesn't fight global scale."""
    vals = []
    for idx, seq in enumerate(val_seqs[:8]):
        xb = seq[:-1].unsqueeze(0).to(device)
        tr = huginn_unroll_deep(model, xb, (8,), seed=999 + idx, want_latents=True)
        vals.append(float(tr["z"][8].float().pow(2).mean().sqrt().item()))
    return float(np.mean(vals))


@torch.no_grad()
def eval_all_benchmarks(
    model,
    tok,
    val_seqs: List[torch.Tensor],
    lambada_items: List[Tuple[List[int], List[int]]],
    arc_items: List[Tuple[List[int], List[List[int]], int]],
    gsm_items: List[Tuple[List[int], List[int]]],
    z0_rms: float,
    ks: Tuple[int, ...] = (4, 8, 16, 32, 48, 64),
    device: str = "cuda",
) -> Dict[str, object]:
    """Evaluate 1 arm across FineWeb Val + Latent Health, LAMBADA, ARC-Challenge, and GSM8K Test."""
    t0 = time.perf_counter()
    # 1. FineWeb Val + Latent Health
    fw_ce = {k: [] for k in ks}
    lat_rms = {k: [] for k in ks}
    lat_sig = {k: [] for k in ks}
    lat_cos = {k: [] for k in ks}
    lat_rdz = {k: [] for k in ks}
    for idx, seq in enumerate(val_seqs):
        xb = seq[:-1].unsqueeze(0).to(device)
        yb = seq[1:].to(device)
        tr = huginn_unroll_deep(model, xb, ks, seed=10000 + idx, want_latents=True)
        for k in ks:
            fw_ce[k].append(F.cross_entropy(tr["logits"][k][0], yb).item())
            zf = tr["z"][k][0].float()
            dzf = tr["dz"][k][0].float()
            lat_rms[k].append(zf.pow(2).mean().sqrt().item())
            lat_sig[k].append(sigreg_loss(zf / z0_rms, n_proj=64).item())
            lat_rdz[k].append((dzf.norm(dim=-1) / (zf.norm(dim=-1) + 1e-6)).mean().item())
            zn = F.normalize(zf, dim=-1)
            # Mean off-diagonal abs cosine similarity (collapse detector!)
            cmat = (zn @ zn.T).abs()
            T = cmat.shape[0]
            lat_cos[k].append(((cmat.sum() - T) / (T * (T - 1))).item())

    # 2. LAMBADA-OpenAI (zero-shot)
    lam_acc = {k: [] for k in ks}
    lam_ce = {k: [] for k in ks}
    for idx, (c_ids, w_ids) in enumerate(lambada_items):
        full = c_ids + w_ids
        start = len(c_ids)
        xb = torch.tensor([full], dtype=torch.long, device=device)
        tgt = torch.tensor(w_ids, dtype=torch.long, device=device)
        tr = huginn_unroll_deep(model, xb, ks, seed=20000 + idx)
        for k in ks:
            lg = tr["logits"][k][0, start - 1 : len(full) - 1]
            lam_ce[k].append(F.cross_entropy(lg, tgt, reduction="sum").item())
            lam_acc[k].append(float((lg.argmax(-1) == tgt).all().item()))

    # 3. ARC-Challenge (zero-shot, right-padded batched choices for 3.5x speedup!)
    # Use dummy pad_id=0 (NOT 65509, so Huginn avoids slow flex_attention compile_mask;
    # causal attention guarantees right-padded tokens NEVER affect real prefix positions!)
    pad_id = 0
    arc_acc = {k: [] for k in ks}
    for idx, (c_ids, ch_ids_list, label) in enumerate(arc_items):
        seqs = [c_ids + ch for ch in ch_ids_list]
        max_l = max(len(s) for s in seqs)
        B = len(seqs)
        xb = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            xb[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        tr = huginn_unroll_deep(model, xb, ks, seed=30000 + idx)
        start = len(c_ids)
        for k in ks:
            scores = []
            for b, ch in enumerate(ch_ids_list):
                if not ch:
                    scores.append(-1e9)
                    continue
                tgt = torch.tensor(ch, dtype=torch.long, device=device)
                lp = F.log_softmax(tr["logits"][k][b, start - 1 : start - 1 + len(ch)], dim=-1)
                scores.append(lp[torch.arange(len(ch), device=device), tgt].mean().item())
            arc_acc[k].append(1.0 if int(np.argmax(scores)) == label else 0.0)

    # 4. GSM8K Test (final answer after ####)
    gsm_ce = {k: [] for k in ks}
    gsm_acc = {k: [] for k in ks}
    for idx, (p_ids, t_ids) in enumerate(gsm_items):
        full = p_ids + t_ids
        start = len(p_ids)
        xb = torch.tensor([full], dtype=torch.long, device=device)
        tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
        tr = huginn_unroll_deep(model, xb, ks, seed=40000 + idx)
        for k in ks:
            lg = tr["logits"][k][0, start - 1 : len(full) - 1]
            gsm_ce[k].append(F.cross_entropy(lg, tgt, reduction="mean").item())
            gsm_acc[k].append(float((lg.argmax(-1) == tgt).all().item()))

    return {
        "eval_sec": round(time.perf_counter() - t0, 1),
        "fineweb_ce": {str(k): round(float(np.mean(fw_ce[k])), 5) for k in ks},
        "latent_rms": {str(k): round(float(np.mean(lat_rms[k])), 4) for k in ks},
        "latent_sigreg": {str(k): round(float(np.mean(lat_sig[k])), 5) for k in ks},
        "latent_abs_cos": {str(k): round(float(np.mean(lat_cos[k])), 4) for k in ks},
        "latent_rel_dz": {str(k): round(float(np.mean(lat_rdz[k])), 4) for k in ks},
        "lambada_acc": {str(k): round(float(np.mean(lam_acc[k])), 4) for k in ks},
        "lambada_ce": {str(k): round(float(np.mean(lam_ce[k])), 4) for k in ks},
        "arc_challenge_acc": {str(k): round(float(np.mean(arc_acc[k])), 4) for k in ks},
        "gsm8k_ans_ce": {str(k): round(float(np.mean(gsm_ce[k])), 4) for k in ks},
        "gsm8k_ans_em": {str(k): round(float(np.mean(gsm_acc[k])), 4) for k in ks},
    }


def train_core_lora(
    model,
    loras: List[LoRALinear],
    fw_train: List[torch.Tensor],
    gsm_train: List[Tuple[torch.Tensor, int]],
    z0_rms: float,
    w_sig: float,
    steps: int = 160,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    k_grad: int = 4,
    device: str = "cuda",
    tag: str = "lora",
) -> Dict[str, float]:
    """Train Core LoRA with Huginn's exact no_grad prefix + checkpointed k_grad suffix."""
    reset_all_loras(loras, seed=1234)
    set_lora_enabled(loras, True)
    params = [p for m in loras for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)

    rng = np.random.default_rng(2026)
    depth_pool = [8, 12, 16, 20, 24, 32]
    t0 = time.perf_counter()
    ce_hist, sig_hist = [], []

    for step in range(steps):
        mult = wsd_lr_mult(step, steps, warmup_frac=0.10, decay_frac=0.25)
        for pg in opt.param_groups:
            pg["lr"] = lr * mult

        opt.zero_grad(set_to_none=True)
        step_ce, step_sig = 0.0, 0.0

        for acc in range(grad_accum):
            use_gsm = ((step * grad_accum + acc) % 2 == 1)
            if use_gsm:
                seq, ans_start = gsm_train[(step * grad_accum + acc) // 2 % len(gsm_train)]
                xb = seq[:-1].unsqueeze(0).to(device)
                yb = seq[1:].clone().to(device)
                yb[: max(0, ans_start - 1)] = -100
            else:
                seq = fw_train[(step * grad_accum + acc) // 2 % len(fw_train)]
                xb = seq[:-1].unsqueeze(0).to(device)
                yb = seq[1:].to(device)

            K_tot = int(rng.choice(depth_pool))
            n_nograd = max(0, K_tot - k_grad)
            freqs_cis = model.freqs_cis[:, : xb.shape[1]]

            torch.manual_seed(step * 100 + acc)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    emb, _ = model.embed_inputs(xb)
                    z = model.initialize_state(emb, scale=1.0)
                    for s in range(n_nograd):
                        z = huginn_core_step_differentiable(model, emb, z, freqs_cis, s)

                # Differentiable suffix (gradient-checkpointed per core step -> low VRAM!)
                z = z.detach().requires_grad_(True)
                sig_acc = 0.0
                for g in range(k_grad):
                    step_i = n_nograd + g
                    z = checkpoint(
                        lambda _z, _emb=emb, _fc=freqs_cis, _si=step_i: huginn_core_step_differentiable(model, _emb, _z, _fc, _si),
                        z,
                        use_reentrant=False,
                    )
                    if w_sig > 0.0:
                        sig_acc = sig_acc + sigreg_loss(z[0].float() / z0_rms, n_proj=64)

                # Frozen Coda + lm_head (requires_grad on z flows back through frozen Coda!)
                x = model.transformer.ln_f(z)
                coda_idx = torch.tensor(0, device="cpu", dtype=torch.long)
                for blk in model.transformer.coda:
                    coda_idx = coda_idx - 1
                    x = blk(x, freqs_cis, coda_idx, None, None)
                x = model.transformer.ln_f(x)
                logits = model.lm_head(x).float()
                loss_ce = F.cross_entropy(logits[0], yb, ignore_index=-100)
                loss_sig = (sig_acc / k_grad) if w_sig > 0.0 else torch.tensor(0.0, device=device)
                loss = (loss_ce + w_sig * loss_sig) / grad_accum

            loss.backward()
            step_ce += loss_ce.item() / grad_accum
            step_sig += (loss_sig.item() if isinstance(loss_sig, torch.Tensor) else float(loss_sig)) / grad_accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        ce_hist.append(step_ce)
        sig_hist.append(step_sig)

        if (step + 1) % 40 == 0 or (step + 1) == steps:
            print(
                f"  [{tag}] step {step+1:3d}/{steps} | ce={np.mean(ce_hist[-20:]):.4f} | sig={np.mean(sig_hist[-20:]):.5f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    return {
        "train_sec": round(time.perf_counter() - t0, 1),
        "final_ce_avg20": round(float(np.mean(ce_hist[-20:])), 4),
        "final_sig_avg20": round(float(np.mean(sig_hist[-20:])), 5),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--w_sig", type=float, default=0.5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--fw_val_n", type=int, default=16)
    ap.add_argument("--lambada_n", type=int, default=200)
    ap.add_argument("--arc_n", type=int, default=200)
    ap.add_argument("--gsm_n", type=int, default=200)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    model, tok = load_huginn()
    print(f"Loaded Huginn-3.5B! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Prepare datasets ONCE so all 3 arms see the exact same items!
    fw_val = load_fineweb_text_chunks(tok, n_chunks=args.fw_val_n, seq_len=256, offset_toks=50_000_000, is_val=True)
    fw_train = load_fineweb_text_chunks(tok, n_chunks=args.steps * args.grad_accum + 32, seq_len=256, offset_toks=0, is_val=False)
    gsm_train = load_gsm8k_formatted(tok, split="train", max_items=2000, max_len=256)
    gsm_test = load_gsm8k_final_answer_items(tok, n_items=args.gsm_n, max_len=384)

    ds_lam = load_dataset("EleutherAI/lambada_openai", "en", split=f"test[:{args.lambada_n + 20}]")
    lambada_items = []
    for ex in ds_lam:
        parts = ex["text"].rstrip().rsplit(" ", 1)
        if len(parts) != 2:
            continue
        c_ids = tok.encode(parts[0], add_special_tokens=True)
        w_ids = tok.encode(" " + parts[1], add_special_tokens=False)
        if w_ids:
            lambada_items.append((c_ids, w_ids))
        if len(lambada_items) >= args.lambada_n:
            break

    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for ex in ds_arc:
        labs = ex["choices"]["label"]
        if ex["answerKey"] in labs:
            c_ids = tok.encode(f"Question: {ex['question']}\nAnswer:", add_special_tokens=True)
            ch_ids = [tok.encode(" " + c.strip(), add_special_tokens=False) for c in ex["choices"]["text"]]
            arc_items.append((c_ids, ch_ids, labs.index(ex["answerKey"])))
        if len(arc_items) >= args.arc_n:
            break

    print(
        f"Data ready: fw_train={len(fw_train)} gsm_train={len(gsm_train)} | eval: fw={len(fw_val)} lam={len(lambada_items)} arc={len(arc_items)} gsm={len(gsm_test)}",
        flush=True,
    )

    # Verify right-padding exactness on ARC item 0
    c0, chs0, _ = arc_items[0]
    pad_id = 0
    seqs0 = [c0 + ch for ch in chs0]
    max_l0 = max(len(s) for s in seqs0)
    xb_bat = torch.full((len(seqs0), max_l0), pad_id, dtype=torch.long, device="cuda")
    for b, s in enumerate(seqs0):
        xb_bat[b, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
    tr_bat = huginn_unroll_deep(model, xb_bat, (8,), seed=77)
    # Note: initialize_state uses torch.randn_like(B, T, D) so batch vs single differs in random noise z0!
    # Check causal non-leakage on SAME z0 by verifying right-pad doesn't affect earlier positions!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        emb_b, _ = model.embed_inputs(xb_bat)
        torch.manual_seed(77)
        z0_b = model.initialize_state(emb_b, scale=1.0)
        z_b = huginn_core_step_differentiable(model, emb_b, z0_b, model.freqs_cis[:, :max_l0], 0)
        emb_0, _ = model.embed_inputs(xb_bat[0:1, : len(seqs0[0])])
        z_0 = huginn_core_step_differentiable(model, emb_0, z0_b[0:1, : len(seqs0[0])], model.freqs_cis[:, : len(seqs0[0])], 0)
        pad_diff = (z_b[0, : len(seqs0[0])] - z_0[0]).abs().max().item()
    print(f"Right-padding causal exactness check: max_diff={pad_diff:.3e}", flush=True)
    assert pad_diff < 5e-2, f"Right-padding leaked! max_diff={pad_diff}"

    z0_rms = measure_z_rms_baseline(model, fw_val)
    print(f"Baseline Huginn z^(8) global RMS = {z0_rms:.4f}", flush=True)

    loras = attach_core_lora(model, r=args.lora_r, alpha=2.0 * args.lora_r)
    n_lora_params = sum(p.numel() for m in loras for p in (m.lora_A, m.lora_B))
    print(f"Attached Core+Adapter LoRA (r={args.lora_r}): {n_lora_params/1e6:.2f}M trainable params", flush=True)

    ks = (4, 8, 16, 32, 48, 64)
    results = {
        "config": vars(args) | {"z0_rms": round(z0_rms, 4), "lora_params_m": round(n_lora_params / 1e6, 3), "ks": list(ks)},
        "arms": {},
    }

    # --- ARM 1: Untouched Base Huginn-3.5B ---
    print("\n=== ARM 1: Base Huginn-3.5B (Untouched Pretrained) ===", flush=True)
    set_lora_enabled(loras, False)
    results["arms"]["base_huginn"] = eval_all_benchmarks(model, tok, fw_val, lambada_items, arc_items, gsm_test, z0_rms, ks=ks)
    print("  Base FineWeb CE:", results["arms"]["base_huginn"]["fineweb_ce"])
    print("  Base SIGReg    :", results["arms"]["base_huginn"]["latent_sigreg"])
    print("  Base LAMBADA   :", results["arms"]["base_huginn"]["lambada_acc"])
    print("  Base ARC-C     :", results["arms"]["base_huginn"]["arc_challenge_acc"])
    print("  Base GSM8K EM  :", results["arms"]["base_huginn"]["gsm8k_ans_em"])

    # --- ARM 2: Core LoRA (SIGReg = 0.0 Control) ---
    print("\n=== ARM 2: Core LoRA (SIGReg = 0.0 Control) ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tr_nosig = train_core_lora(
        model, loras, fw_train, gsm_train, z0_rms, w_sig=0.0, steps=args.steps, grad_accum=args.grad_accum, lr=args.lr, tag="lora_nosig"
    )
    ev_nosig = eval_all_benchmarks(model, tok, fw_val, lambada_items, arc_items, gsm_test, z0_rms, ks=ks)
    results["arms"]["lora_nosig"] = {"train": tr_nosig} | ev_nosig
    print("  NoSig FineWeb CE:", ev_nosig["fineweb_ce"])
    print("  NoSig SIGReg    :", ev_nosig["latent_sigreg"])
    print("  NoSig LAMBADA   :", ev_nosig["lambada_acc"])
    print("  NoSig ARC-C     :", ev_nosig["arc_challenge_acc"])
    print("  NoSig GSM8K EM  :", ev_nosig["gsm8k_ans_em"])

    # --- ARM 3: Core LoRA + SIGReg ---
    print(f"\n=== ARM 3: Core LoRA + SIGReg (w_sig = {args.w_sig}) ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tr_sig = train_core_lora(
        model, loras, fw_train, gsm_train, z0_rms, w_sig=args.w_sig, steps=args.steps, grad_accum=args.grad_accum, lr=args.lr, tag="lora_sigreg"
    )
    ev_sig = eval_all_benchmarks(model, tok, fw_val, lambada_items, arc_items, gsm_test, z0_rms, ks=ks)
    results["arms"]["lora_sigreg"] = {"train": tr_sig} | ev_sig
    print("  SIGReg FineWeb CE:", ev_sig["fineweb_ce"])
    print("  SIGReg SIGReg    :", ev_sig["latent_sigreg"])
    print("  SIGReg LAMBADA   :", ev_sig["lambada_acc"])
    print("  SIGReg ARC-C     :", ev_sig["arc_challenge_acc"])
    print("  SIGReg GSM8K EM  :", ev_sig["gsm8k_ans_em"])

    out_p = OUT_DIR / "test2b_huginn_sigreg_lora.json"
    out_p.write_text(json.dumps(results, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
