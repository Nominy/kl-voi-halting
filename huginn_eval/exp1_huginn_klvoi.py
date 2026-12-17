"""Test #2A: Rao-Blackwellized KL-VOI Halting vs. Huginn-3.5B's Own Built-In Halting Evaluators
on Real External Benchmarks (ARC-Challenge, LAMBADA-OpenAI, SQuAD 2.0, FineWeb Val).

Protocol (100% Zero-Shot Generalization, Zero Benchmark Leakage):
  1. Load production-pretrained 800B-token Huginn-3.5B (`tomg-group-umd/huginn-0125`) in bf16 (~7.8 GB VRAM).
  2. Freeze 100% of Huginn's weights. Attach a lightweight velocity-aware KL-VOI head (~5.4M params = 0.15%
     of Huginn, ZERO Coda/lm_head cost!) taking [RMSNorm(z^(k)), RMSNorm(z^(k) - z^(k-1))] -> predicted KL(p^(32) || p^(k)).
  3. Train ONLY the KL-VOI head strictly on raw FineWeb text (zero ARC, zero LAMBADA, zero SQuAD data!).
  4. Evaluate 100% ZERO-SHOT on real external benchmarks comparing SIX halting criteria on the EXACT same model:
       - KL-VOI (OURS, zero Coda/lm_head cost!)
       - LatentDiff (Huginn official zero-Coda baseline: ||z^(k)-z^(k-1)|| / ||z^(k)||)
       - Cosine (Huginn official zero-Coda baseline: 1 - cos(z^(k), z^(k-1)))
       - Entropy (standard H(p^(k)), requires expensive Coda+65K lm_head every step!)
       - Step-KL (Huginn official KLExitEvaluator: KL(p^(k-1) || p^(k)), requires Coda+lm_head every step!)
       - Random (compute-matched random halting control)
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
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from axiom34.model import RMSNorm
from axiom34.train import FINEWEB, _fast_auroc, _fast_spearman, _open_shard, wsd_lr_mult

MODEL_ID = "tomg-group-umd/huginn-0125"
CACHE_HUB = r"D:\Models\hf_cache\hub"
OUT_DIR = Path(__file__).resolve().parent / "results"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


class HuginnVOIHead(nn.Module):
    """Lightweight velocity-aware KL-VOI head on Huginn's 5280D latent state (zero Coda/lm_head cost!)."""

    def __init__(self, d_model: int = 5280, d_hidden: int = 512):
        super().__init__()
        self.z_norm = RMSNorm(d_model)
        self.dz_norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(2 * d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, 1, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([self.z_norm(z.float()), self.dz_norm(dz.float())], dim=-1)
        return self.fc2(F.silu(self.fc1(feat))).squeeze(-1)


def _stream_safetensors_to_model(snap_dir: Path, model: nn.Module, device: str = "cuda"):
    """Pure-Python seek/read safetensors streamer (bypasses Windows >4GB mmap bug in safetensors+torch2.11,
    uses <64 MB temp RAM, streams straight to CUDA bfloat16!)."""
    import struct
    param_map = dict(model.named_parameters())
    loaded = set()
    dtype_map = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}

    for sf in sorted(snap_dir.glob("*.safetensors")):
        with open(sf, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                if k != "freqs_cis" and k not in param_map:
                    continue
                dt_str = meta["dtype"]
                shape = tuple(meta["shape"])
                off0, off1 = meta["data_offsets"]
                nbytes = off1 - off0
                fp.seek(data_base + off0)

                if k == "freqs_cis":
                    arr = np.frombuffer(fp.read(nbytes), dtype=np.float32).reshape(shape).copy()
                    model.freqs_cis = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
                    continue

                p = param_map[k]
                np_dt = dtype_map[dt_str]
                elem_bytes = np.dtype(np_dt).itemsize
                if len(shape) >= 1 and nbytes > 64 * 1024 * 1024:
                    row_elems = int(np.prod(shape[1:])) if len(shape) > 1 else 1
                    row_bytes = row_elems * elem_bytes
                    rows_per_chunk = max(1, (32 * 1024 * 1024) // max(1, row_bytes))
                    for r0 in range(0, shape[0], rows_per_chunk):
                        r1 = min(shape[0], r0 + rows_per_chunk)
                        buf = fp.read((r1 - r0) * row_bytes)
                        arr = np.frombuffer(buf, dtype=np_dt).reshape((r1 - r0,) + shape[1:]).copy()
                        t = torch.from_numpy(arr)
                        if dt_str == "BF16":
                            t = t.view(torch.bfloat16)
                        p.data[r0:r1].copy_(t.to(dtype=torch.bfloat16, device=device))
                        del buf, arr, t
                else:
                    buf = fp.read(nbytes)
                    arr = np.frombuffer(buf, dtype=np_dt).reshape(shape).copy()
                    t = torch.from_numpy(arr)
                    if dt_str == "BF16":
                        t = t.view(torch.bfloat16)
                    p.data.copy_(t.to(dtype=torch.bfloat16, device=device))
                    del buf, arr, t
                loaded.add(k)

    if "lm_head.weight" not in loaded and "transformer.wte.weight" in loaded:
        model.lm_head.weight = model.transformer.wte.weight
        loaded.add("lm_head.weight")
    missing = set(param_map.keys()) - loaded
    assert not missing, f"Missing Huginn weights: {missing}"


def load_huginn(device: str = "cuda"):
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True, trust_remote_code=True)
    model_cls = get_class_from_dynamic_module(
        cfg.auto_map["AutoModelForCausalLM"], MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True
    )
    if isinstance(getattr(model_cls, "_tied_weights_keys", None), list):
        model_cls._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}

    snap_dirs = sorted((Path(CACHE_HUB) / "models--tomg-group-umd--huginn-0125" / "snapshots").iterdir())
    snap_dir = snap_dirs[-1]
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = model_cls(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    model = model.to_empty(device=device)
    model.lm_head.weight = model.transformer.wte.weight
    torch.cuda.empty_cache()

    _stream_safetensors_to_model(snap_dir, model, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def huginn_unroll_trajectory(
    model,
    input_ids: torch.Tensor,
    record_ks: Tuple[int, ...],
    seed: int = 0,
) -> Dict[str, object]:
    """Unroll Huginn cleanly from k=1..max(record_ks), returning latent states z^(k), dz^(k),
    and Coda logits ONLY at record_ks (plus z^(k-1) for LatentDiff/Cosine!)."""
    max_k = max(record_ks)
    rec_set = set(record_ks)
    torch.manual_seed(seed)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        emb, block_idx = model.embed_inputs(input_ids)
        z = model.initialize_state(emb, scale=1.0)
        states_z, states_dz, logits_k = {}, {}, {}
        for k in range(1, max_k + 1):
            z_prev = z
            z, block_idx, _ = model.iterate_one_step(emb, z, block_idx=block_idx, current_step=k - 1)
            if k in rec_set:
                states_z[k] = z.detach()
                states_dz[k] = (z - z_prev).detach()
                logits_k[k] = model.predict_from_latents(z).logits.float()
    return {"z": states_z, "dz": states_dz, "logits": logits_k}


def load_fineweb_text_chunks(tok, n_chunks: int = 600, seq_len: int = 256, offset_toks: int = 0, is_val: bool = False) -> List[torch.Tensor]:
    """Decode raw FineWeb-10B GPT-2 token shards back to text and re-tokenize with Huginn's tokenizer."""
    gpt2_enc = tiktoken.get_encoding("gpt2")
    shard = FINEWEB / ("fineweb_val_000000.bin" if is_val else "fineweb_train_000001.bin")
    mm = _open_shard(shard)
    out = []
    pos = offset_toks
    while len(out) < n_chunks and pos + 400 < len(mm):
        raw_ids = [int(x) for x in mm[pos : pos + 350] if int(x) < 50257]
        pos += 350
        txt = gpt2_enc.decode(raw_ids)
        h_ids = tok.encode(txt, add_special_tokens=False)
        if len(h_ids) >= seq_len + 1:
            out.append(torch.tensor(h_ids[: seq_len + 1], dtype=torch.long))
    return out


def train_voi_head_on_fineweb(
    model,
    tok,
    steps: int = 350,
    batch_size: int = 2,
    seq_len: int = 256,
    k_max: int = 32,
    device: str = "cuda",
) -> HuginnVOIHead:
    """Train ONLY the 5.4M-param KL-VOI head strictly on FineWeb web text (zero benchmark leakage!)."""
    voi_head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).to(device)
    opt = torch.optim.AdamW(voi_head.parameters(), lr=1.5e-3, weight_decay=0.01, fused=True)

    train_seqs = load_fineweb_text_chunks(tok, n_chunks=steps * batch_size + 32, seq_len=seq_len, offset_toks=0, is_val=False)
    print(f"[Train KL-VOI on Frozen Huginn-3.5B] {len(train_seqs)} FineWeb chunks | steps={steps} bs={batch_size} T={seq_len} k_max={k_max}", flush=True)
    eval_ks = (1, 2, 4, 6, 8, 12, 16, 24)
    rng = np.random.default_rng(2026)
    t0 = time.perf_counter()

    for step in range(steps):
        mult = wsd_lr_mult(step, steps, warmup_frac=0.08, decay_frac=0.25)
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-3 * mult

        b_seqs = [train_seqs[(step * batch_size + j) % len(train_seqs)] for j in range(batch_size)]
        xb = torch.stack([s[:-1] for s in b_seqs]).to(device)

        # Sample 2 intermediate depths per step + final k=32 (fast! 1 unroll gives all 3!)
        chosen_ks = sorted(set([int(rng.choice(eval_ks)), int(rng.choice(eval_ks)), k_max]))
        traj = huginn_unroll_trajectory(model, xb, tuple(chosen_ks), seed=step)

        with torch.no_grad():
            lp_fin = F.log_softmax(traj["logits"][k_max], dim=-1)
            p_fin = lp_fin.exp()

        opt.zero_grad(set_to_none=True)
        loss = 0.0
        n_sup = 0
        for k in chosen_ks:
            if k == k_max:
                continue
            with torch.no_grad():
                lp_k = F.log_softmax(traj["logits"][k], dim=-1)
                kl_tgt = (p_fin * (lp_fin - lp_k)).sum(dim=-1).clamp(0.0, 10.0)
            pred = voi_head(traj["z"][k], traj["dz"][k])
            loss = loss + F.smooth_l1_loss(pred, kl_tgt, beta=0.5)
            n_sup += 1
        loss = loss / max(1, n_sup)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(voi_head.parameters(), 1.0)
        opt.step()

        if (step + 1) % 70 == 0 or (step + 1) == steps:
            print(f"  step {step+1:3d}/{steps} | voi_loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    return voi_head.eval()


def _compute_pareto_grid(
    metric_k: np.ndarray,
    scores_dict: Dict[str, np.ndarray],
    ks: Tuple[int, ...],
    higher_is_better: bool = True,
) -> Dict[str, List[Dict[str, float]]]:
    """Simulate exact sequential halting across checkpoint grid ks = (1, 2, 4, 8, 16, 32).
    scores_dict[name] has shape (len(ks)-1, N): higher score = CONTINUE looping!
    """
    K, N = metric_k.shape
    assert K == len(ks)
    ks_arr = np.array(ks, dtype=np.float32)
    out = {}
    for pname, smat in scores_dict.items():
        pts = []
        qs = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
        ths = [-1e9] + [float(np.quantile(smat.reshape(-1), q)) for q in qs[1:-1]] + [1e9]
        for th in ths:
            exit_i = np.full(N, K - 1, dtype=np.int32)
            active = np.ones(N, dtype=bool)
            for ki in range(K - 1):
                stop = active & (smat[ki] <= th)
                exit_i[stop] = ki
                active &= ~stop
            avg_k = float(ks_arr[exit_i].mean())
            val = float(metric_k[exit_i, np.arange(N)].mean())
            pts.append({"avg_k": round(avg_k, 3), "val": round(val, 5)})
        pts.sort(key=lambda d: d["avg_k"])
        out[pname] = pts
    return out


def _interp_at_k(pts: List[Dict[str, float]], target_k: float) -> float:
    xs = np.array([p["avg_k"] for p in pts])
    ys = np.array([p["val"] for p in pts])
    return round(float(np.interp(target_k, xs, ys)), 5)


@torch.no_grad()
def eval_huginn_fineweb(model, voi_head: HuginnVOIHead, tok, ks=(1, 2, 4, 8, 16, 32), n_seqs: int = 32, seq_len: int = 256, device: str = "cuda"):
    """Held-out FineWeb Val CE vs avg_k across ALL 6 halting criteria on Huginn-3.5B!"""
    val_seqs = load_fineweb_text_chunks(tok, n_chunks=n_seqs, seq_len=seq_len, offset_toks=50_000_000, is_val=True)
    K = len(ks)
    N_tot = len(val_seqs) * seq_len
    ce_k = np.empty((K, N_tot), dtype=np.float32)
    sc_voi = np.empty((K - 1, N_tot), dtype=np.float32)
    sc_ldiff = np.empty((K - 1, N_tot), dtype=np.float32)
    sc_cos = np.empty((K - 1, N_tot), dtype=np.float32)
    sc_ent = np.empty((K - 1, N_tot), dtype=np.float32)
    sc_stepkl = np.empty((K - 1, N_tot), dtype=np.float32)

    off = 0
    for idx, seq in enumerate(val_seqs):
        xb = seq[:-1].unsqueeze(0).to(device)
        yb = seq[1:].to(device)
        traj = huginn_unroll_trajectory(model, xb, ks, seed=10000 + idx)
        prev_lp = None
        for ki, k in enumerate(ks):
            lg = traj["logits"][k][0]  # (T, V)
            ce_k[ki, off : off + seq_len] = F.cross_entropy(lg, yb, reduction="none").cpu().numpy()
            lp = F.log_softmax(lg, dim=-1)
            if ki < K - 1:
                zk = traj["z"][k][0]
                dzk = traj["dz"][k][0]
                sc_voi[ki, off : off + seq_len] = voi_head(zk, dzk).cpu().numpy()
                sc_ldiff[ki, off : off + seq_len] = (dzk.float().norm(dim=-1) / (zk.float().norm(dim=-1) + 1e-6)).cpu().numpy()
                zprev = zk - dzk
                sc_cos[ki, off : off + seq_len] = (1.0 - F.cosine_similarity(zk.float(), zprev.float(), dim=-1)).cpu().numpy()
                sc_ent[ki, off : off + seq_len] = (-(lp.exp() * lp).sum(dim=-1)).cpu().numpy()
                if prev_lp is None:
                    # Step k=1: KL from uniform (same as Huginn KLExitEvaluator init!)
                    sc_stepkl[ki, off : off + seq_len] = (math.log(lg.shape[-1]) - (-(lp.exp() * lp).sum(dim=-1))).cpu().numpy()
                else:
                    sc_stepkl[ki, off : off + seq_len] = (lp.exp() * (lp - prev_lp)).sum(dim=-1).cpu().numpy()
            prev_lp = lp
        off += seq_len

    rng = np.random.default_rng(42)
    scores = {
        "kl_voi": sc_voi,
        "latent_diff": sc_ldiff,
        "cosine": sc_cos,
        "entropy": sc_ent,
        "step_kl": sc_stepkl,
        "random": rng.random((K - 1, N_tot), dtype=np.float32),
    }
    pareto = _compute_pareto_grid(ce_k, scores, ks, higher_is_better=False)
    gain = ce_k[0] - ce_k[-1]
    top20 = (gain >= np.quantile(gain, 0.80)).astype(np.float32)
    return {
        "fixed_k_ce": {str(k): round(float(ce_k[ki].mean()), 5) for ki, k in enumerate(ks)},
        "auroc20_k1": {name: round(_fast_auroc(sc[0], top20), 4) for name, sc in scores.items() if name != "random"},
        "spearman_k1": {name: round(_fast_spearman(sc[0], gain), 4) for name, sc in scores.items() if name != "random"},
        "at_k8": {name: _interp_at_k(pts, 8.0) for name, pts in pareto.items()},
        "at_k12": {name: _interp_at_k(pts, 12.0) for name, pts in pareto.items()},
        "at_k16": {name: _interp_at_k(pts, 16.0) for name, pts in pareto.items()},
        "pareto": pareto,
    }


@torch.no_grad()
def eval_huginn_lambada(model, voi_head: HuginnVOIHead, tok, ks=(1, 2, 4, 8, 16, 32), n_items: int = 400, device: str = "cuda"):
    """Real external LAMBADA-OpenAI: exact final-word accuracy & word CE across ALL 6 halting criteria!"""
    ds = load_dataset("EleutherAI/lambada_openai", "en", split=f"test[:{n_items}]")
    K = len(ks)
    acc_k = np.zeros((K, n_items), dtype=np.float32)
    ce_k = np.zeros((K, n_items), dtype=np.float32)
    sc_voi = np.zeros((K - 1, n_items), dtype=np.float32)
    sc_ldiff = np.zeros((K - 1, n_items), dtype=np.float32)
    sc_cos = np.zeros((K - 1, n_items), dtype=np.float32)
    sc_ent = np.zeros((K - 1, n_items), dtype=np.float32)
    sc_stepkl = np.zeros((K - 1, n_items), dtype=np.float32)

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

        traj = huginn_unroll_trajectory(model, xb, ks, seed=20000 + idx)
        prev_lp = None
        for ki, k in enumerate(ks):
            lg = traj["logits"][k][0, start - 1 : len(full) - 1]
            ce_k[ki, valid] = F.cross_entropy(lg, tgt, reduction="sum").item()
            acc_k[ki, valid] = float((lg.argmax(-1) == tgt).all().item())
            lp0 = F.log_softmax(lg[0], dim=-1)
            if ki < K - 1:
                zk = traj["z"][k][0, start - 1]
                dzk = traj["dz"][k][0, start - 1]
                sc_voi[ki, valid] = voi_head(zk, dzk).item()
                sc_ldiff[ki, valid] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                sc_cos[ki, valid] = (1.0 - F.cosine_similarity(zk.float(), (zk - dzk).float(), dim=-1)).item()
                sc_ent[ki, valid] = -(lp0.exp() * lp0).sum().item()
                sc_stepkl[ki, valid] = (
                    (math.log(lg.shape[-1]) - sc_ent[ki, valid]) if prev_lp is None else (lp0.exp() * (lp0 - prev_lp)).sum().item()
                )
            prev_lp = lp0
        valid += 1

    acc_k, ce_k = acc_k[:, :valid], ce_k[:, :valid]
    rng = np.random.default_rng(42)
    scores = {
        "kl_voi": sc_voi[:, :valid],
        "latent_diff": sc_ldiff[:, :valid],
        "cosine": sc_cos[:, :valid],
        "entropy": sc_ent[:, :valid],
        "step_kl": sc_stepkl[:, :valid],
        "random": rng.random((K - 1, valid), dtype=np.float32),
    }
    p_acc = _compute_pareto_grid(acc_k, scores, ks, higher_is_better=True)
    p_ce = _compute_pareto_grid(ce_k, scores, ks, higher_is_better=False)
    return {
        "n": valid,
        "fixed_k_acc": {str(k): round(float(acc_k[ki].mean()), 4) for ki, k in enumerate(ks)},
        "fixed_k_ce": {str(k): round(float(ce_k[ki].mean()), 4) for ki, k in enumerate(ks)},
        "acc_at_k8": {n: _interp_at_k(pts, 8.0) for n, pts in p_acc.items()},
        "acc_at_k12": {n: _interp_at_k(pts, 12.0) for n, pts in p_acc.items()},
        "ce_at_k8": {n: _interp_at_k(pts, 8.0) for n, pts in p_ce.items()},
        "ce_at_k12": {n: _interp_at_k(pts, 12.0) for n, pts in p_ce.items()},
    }


@torch.no_grad()
def eval_huginn_arc_challenge(model, voi_head: HuginnVOIHead, tok, ks=(1, 2, 4, 8, 16, 32), n_items: int = 300, device: str = "cuda"):
    """Real external ARC-Challenge: 0-shot accuracy vs avg_k across ALL 6 halting criteria!"""
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for ex in ds:
        labs = ex["choices"]["label"]
        if ex["answerKey"] in labs:
            items.append((f"Question: {ex['question']}\nAnswer:", ex["choices"]["text"], labs.index(ex["answerKey"])))
        if len(items) >= n_items:
            break

    K = len(ks)
    N = len(items)
    acc_k = np.zeros((K, N), dtype=np.float32)
    sc_voi = np.zeros((K - 1, N), dtype=np.float32)
    sc_ldiff = np.zeros((K - 1, N), dtype=np.float32)
    sc_cos = np.zeros((K - 1, N), dtype=np.float32)
    sc_ent = np.zeros((K - 1, N), dtype=np.float32)
    sc_stepkl = np.zeros((K - 1, N), dtype=np.float32)

    for idx, (ctx, choices, label) in enumerate(items):
        c_ids = tok.encode(ctx, add_special_tokens=True)
        # Halting scores computed once at end of Question/Answer: prompt
        traj_c = huginn_unroll_trajectory(model, torch.tensor([c_ids], device=device), ks, seed=30000 + idx)
        prev_lp = None
        for ki, k in enumerate(ks):
            lp = F.log_softmax(traj_c["logits"][k][0, -1], dim=-1)
            if ki < K - 1:
                zk = traj_c["z"][k][0, -1]
                dzk = traj_c["dz"][k][0, -1]
                sc_voi[ki, idx] = voi_head(zk, dzk).item()
                sc_ldiff[ki, idx] = (dzk.float().norm() / (zk.float().norm() + 1e-6)).item()
                sc_cos[ki, idx] = (1.0 - F.cosine_similarity(zk.float(), (zk - dzk).float(), dim=-1)).item()
                sc_ent[ki, idx] = -(lp.exp() * lp).sum().item()
                sc_stepkl[ki, idx] = (math.log(lp.shape[-1]) - sc_ent[ki, idx]) if prev_lp is None else (lp.exp() * (lp - prev_lp)).sum().item()
            prev_lp = lp

        # Score choices at every k
        ch_scores = np.full((K, len(choices)), -1e9, dtype=np.float64)
        for ci, ch in enumerate(choices):
            ch_ids = tok.encode(" " + ch.strip(), add_special_tokens=False)
            if not ch_ids:
                continue
            full = c_ids + ch_ids
            start = len(c_ids)
            traj = huginn_unroll_trajectory(model, torch.tensor([full], device=device), ks, seed=30000 + idx)
            tgt = torch.tensor(ch_ids, device=device)
            ar = torch.arange(len(ch_ids), device=device)
            for ki, k in enumerate(ks):
                lp = F.log_softmax(traj["logits"][k][0, start - 1 : len(full) - 1], dim=-1)
                ch_scores[ki, ci] = lp[ar, tgt].mean().item()
        for ki in range(K):
            acc_k[ki, idx] = 1.0 if int(np.argmax(ch_scores[ki])) == label else 0.0

    rng = np.random.default_rng(42)
    scores = {
        "kl_voi": sc_voi,
        "latent_diff": sc_ldiff,
        "cosine": sc_cos,
        "entropy": sc_ent,
        "step_kl": sc_stepkl,
        "random": rng.random((K - 1, N), dtype=np.float32),
    }
    p_acc = _compute_pareto_grid(acc_k, scores, ks, higher_is_better=True)
    return {
        "n": N,
        "fixed_k_acc": {str(k): round(float(acc_k[ki].mean()), 4) for ki, k in enumerate(ks)},
        "acc_at_k4": {n: _interp_at_k(pts, 4.0) for n, pts in p_acc.items()},
        "acc_at_k8": {n: _interp_at_k(pts, 8.0) for n, pts in p_acc.items()},
        "acc_at_k12": {n: _interp_at_k(pts, 12.0) for n, pts in p_acc.items()},
    }


@torch.no_grad()
def eval_huginn_squad2(model, voi_head: HuginnVOIHead, tok, ks=(1, 4, 8, 16, 32), n_each: int = 200, device: str = "cuda"):
    """Real external SQuAD 2.0: Answerable vs Official Unanswerable Questions!
    Measures whether KL-VOI vs Entropy vs LatentDiff distinguishes unanswerable (aleatoric) from answerable!
    """
    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    ans_ex = [ex for ex in ds if len(ex["answers"]["text"]) > 0][:n_each]
    unans_ex = [ex for ex in ds if len(ex["answers"]["text"]) == 0][:n_each]

    def measure_group(group, seed_base):
        voi_k1, ent_k1, ldiff_k1, kl_true_1_32 = [], [], [], []
        for idx, ex in enumerate(group):
            prompt = f"Context: {ex['context'][:900]}\nQuestion: {ex['question']}\nAnswer:"
            ids = tok.encode(prompt, add_special_tokens=True)
            traj = huginn_unroll_trajectory(model, torch.tensor([ids], device=device), (1, 32), seed=seed_base + idx)
            z1, dz1 = traj["z"][1][0, -1], traj["dz"][1][0, -1]
            lp1 = F.log_softmax(traj["logits"][1][0, -1], dim=-1)
            lp32 = F.log_softmax(traj["logits"][32][0, -1], dim=-1)
            voi_k1.append(voi_head(z1, dz1).item())
            ent_k1.append(float(-(lp1.exp() * lp1).sum().item()))
            ldiff_k1.append(float((dz1.float().norm() / (z1.float().norm() + 1e-6)).item()))
            kl_true_1_32.append(float((lp32.exp() * (lp32 - lp1)).sum().item()))
        return {
            "mean_kl_voi_k1": round(float(np.mean(voi_k1)), 4),
            "mean_true_kl_1_32": round(float(np.mean(kl_true_1_32)), 4),
            "mean_ent_k1": round(float(np.mean(ent_k1)), 4),
            "mean_ldiff_k1": round(float(np.mean(ldiff_k1)), 4),
            "rho_voi_vs_true_kl": round(_fast_spearman(np.array(voi_k1), np.array(kl_true_1_32)), 4),
            "rho_ent_vs_true_kl": round(_fast_spearman(np.array(ent_k1), np.array(kl_true_1_32)), 4),
        }

    return {
        "n_each": n_each,
        "answerable": measure_group(ans_ex, 40000),
        "unanswerable": measure_group(unans_ex, 50000),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voi_steps", type=int, default=300)
    ap.add_argument("--arc_n", type=int, default=300)
    ap.add_argument("--lambada_n", type=int, default=400)
    ap.add_argument("--squad_n", type=int, default=200)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model, tok = load_huginn()
    print(f"Loaded Huginn-3.5B! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    ckpt_p = CKPT_DIR / "huginn_klvoi_head.pt"
    if ckpt_p.exists():
        voi_head = HuginnVOIHead(d_model=model.config.n_embd, d_hidden=512).cuda().eval()
        voi_head.load_state_dict(torch.load(ckpt_p, map_location="cuda", weights_only=True))
        print("Loaded cached KL-VOI head from", ckpt_p, flush=True)
    else:
        voi_head = train_voi_head_on_fineweb(model, tok, steps=args.voi_steps)
        torch.save({k: v.cpu() for k, v in voi_head.state_dict().items()}, ckpt_p)

    res = {}
    print("\n1. Evaluating Zero-Shot FineWeb Val (Huginn-3.5B)...", flush=True)
    res["fineweb_val"] = eval_huginn_fineweb(model, voi_head, tok)
    print("  Fixed k CE:", res["fineweb_val"]["fixed_k_ce"])
    print("  AUROC20 k1:", res["fineweb_val"]["auroc20_k1"])
    print("  CE @ k=8  :", res["fineweb_val"]["at_k8"])
    print("  CE @ k=12 :", res["fineweb_val"]["at_k12"])

    print(f"\n2. Evaluating Zero-Shot LAMBADA-OpenAI ({args.lambada_n} items)...", flush=True)
    res["lambada"] = eval_huginn_lambada(model, voi_head, tok, n_items=args.lambada_n)
    print("  Fixed k Acc:", res["lambada"]["fixed_k_acc"])
    print("  Acc @ k=8  :", res["lambada"]["acc_at_k8"])
    print("  CE  @ k=8  :", res["lambada"]["ce_at_k8"])

    print(f"\n3. Evaluating Zero-Shot ARC-Challenge ({args.arc_n} items)...", flush=True)
    res["arc_challenge"] = eval_huginn_arc_challenge(model, voi_head, tok, n_items=args.arc_n)
    print("  Fixed k Acc:", res["arc_challenge"]["fixed_k_acc"])
    print("  Acc @ k=4  :", res["arc_challenge"]["acc_at_k4"])
    print("  Acc @ k=8  :", res["arc_challenge"]["acc_at_k8"])

    print(f"\n4. Evaluating Zero-Shot SQuAD 2.0 Answerable vs Unanswerable ({args.squad_n} each)...", flush=True)
    res["squad2"] = eval_huginn_squad2(model, voi_head, tok, n_each=args.squad_n)
    print("  SQuAD 2.0  :", res["squad2"])

    out_p = OUT_DIR / "test2a_huginn_klvoi_external.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("\nSAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
