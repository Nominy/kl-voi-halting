"""Pure-Python chunked safetensors loader for Qwen3.5-4B text backbone (Qwen3_5ForCausalLM).

Bypasses Windows >4GB safetensors mmap crash and drops unused vision/MTP weights (~8.4 GB bf16 VRAM).
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\Models\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_KERNELS", "0")

import numpy as np
import torch
import transformers.integrations.sdpa_attention as _sdpa_attn
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

# Prevent Windows PyTorch 2.11 GQA SDPA OOM / bugs
_sdpa_attn.use_gqa_in_sdpa = lambda *args, **kwargs: False

MODEL_ID = "Qwen/Qwen3.5-4B"
CACHE_HUB = r"D:\Models\hf_cache\hub"


def _stream_qwen35_text_weights(snap_dir: Path, model: torch.nn.Module, device: str = "cuda"):
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    loaded = set()
    dtype_map = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}

    for sf in sorted(snap_dir.glob("*.safetensors")):
        with open(sf, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for raw_k, meta in hdr.items():
                if raw_k == "__metadata__":
                    continue
                # Map Qwen3_5ForConditionalGeneration keys -> Qwen3_5ForCausalLM keys
                if raw_k.startswith("model.language_model."):
                    k = "model." + raw_k[len("model.language_model.") :]
                elif raw_k == "lm_head.weight":
                    k = "lm_head.weight"
                else:
                    # Skip vision tower & MTP layers
                    continue

                if k not in param_map and k not in buf_map:
                    continue
                target = param_map[k] if k in param_map else buf_map[k]
                dt_str = meta["dtype"]
                shape = tuple(meta["shape"])
                off0, off1 = meta["data_offsets"]
                nbytes = off1 - off0
                fp.seek(data_base + off0)

                np_dt = dtype_map[dt_str]
                elem_bytes = np.dtype(np_dt).itemsize
                tgt_dtype = target.dtype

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
                        target.data[r0:r1].copy_(t.to(dtype=tgt_dtype, device=device))
                        del buf, arr, t
                else:
                    buf = fp.read(nbytes)
                    arr = np.frombuffer(buf, dtype=np_dt).reshape(shape).copy()
                    t = torch.from_numpy(arr)
                    if dt_str == "BF16":
                        t = t.view(torch.bfloat16)
                    target.data.copy_(t.to(dtype=tgt_dtype, device=device))
                    del buf, arr, t
                loaded.add(k)

    if "lm_head.weight" not in loaded and "model.embed_tokens.weight" in loaded:
        model.lm_head.weight = model.model.embed_tokens.weight
        loaded.add("lm_head.weight")

    missing = set(param_map.keys()) - loaded
    assert not missing, f"Missing Qwen3.5-4B text parameters: {sorted(list(missing))[:10]} (total {len(missing)})"


def load_qwen35_4b(device: str = "cuda"):
    """Load frozen Qwen3.5-4B text backbone in bf16 (~8.4 GB VRAM) + tokenizer."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True)
    full_cfg = AutoConfig.from_pretrained(MODEL_ID, cache_dir=CACHE_HUB, local_files_only=True)
    text_cfg = full_cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    snap_dirs = sorted((Path(CACHE_HUB) / "models--Qwen--Qwen3.5-4B" / "snapshots").iterdir())
    snap_dir = snap_dirs[-1]

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    model = model.to_empty(device=device)
    # Re-initialize non-persistent rotary inv_freq buffers cleanly on CUDA!
    for m in model.modules():
        if hasattr(m, "rope_init_fn") and hasattr(m, "inv_freq"):
            inv_freq, m.attention_scaling = m.rope_init_fn(m.config, device=device)
            m.inv_freq = inv_freq
            if hasattr(m, "original_inv_freq"):
                m.original_inv_freq = inv_freq

    model.lm_head.weight = model.model.embed_tokens.weight
    torch.cuda.empty_cache()

    _stream_qwen35_text_weights(snap_dir, model, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok
