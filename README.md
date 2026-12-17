# kl-voi-halting

Code, raw result logs, and reproduction scripts for early-stopping reasoning models and looped-depth transformers using a small mid-layer `KL-VOI` probe.

- **Writeup:** https://nafty.is-a.dev/posts/kl-voi/
- **Probe weights (Qwen3.5-4B & Huginn-3.5B):** https://huggingface.co/Nafty/kl-voi-probes

## What's in here

- `cot_voi/` — `Qwen3.5-4B` (hybrid GatedDeltaNet + Attention) and `Qwen3-4B-Instruct` data collection, probe training, ablations (`phase1d_multidomain_and_ablations.py`), and live GPU wall-clock decoding (`phase2_live_benchmark.py`).
- `cot_voi/results/` — Raw JSON logs for all offline AUCs, layer sweeps, fixed-position AUROC checks, and live RTX 5060 Ti timings.
- `huginn_eval/` — Vertical recurrent-depth experiments on frozen `tomg-group-umd/huginn-0125` (`exp1_huginn_klvoi.py`, `exp1b_huginn_kmin4.py`, `exp2_huginn_sigreg_lora.py`, `exp3_huginn_marginal_voi.py`) + raw JSON logs in `huginn_eval/results/`.
- `paper_figures/make_figures.py` — Regenerates figures directly from the raw JSON logs.

## Loading the released probe weights

Download from `https://huggingface.co/Nafty/kl-voi-probes`:

```python
import torch
from huggingface_hub import hf_hub_download

# 1. Qwen3.5-4B linear Ridge probe (308 KB, L16/L20/L24/L28 32-token EMA + L24 velocity)
p_path = hf_hub_download("Nafty/kl-voi-probes", "qwen35_ema_klvoi_final.pt")
probe = torch.load(p_path, map_location="cpu", weights_only=False)
md = probe["kl_voi_ema_multidom"]  # keys: 'w', 'mu_x', 'mu_y', 'alpha', 'cv_mse'
tau_live = probe["train_quantiles_md"]["0.45"]  # 0.3485 used in live GPU benchmark

# 2. Huginn-3.5B vertical halting head (5.4M params, reads [RMSNorm(z), RMSNorm(dz)])
h_path = hf_hub_download("Nafty/kl-voi-probes", "huginn_klvoi_head.pt")
h_state = torch.load(h_path, map_location="cpu", weights_only=False)
```

## Summary of verified results

- **Live GPU (`Qwen3.5-4B`, 1x RTX 5060 Ti 16GB, single threshold `tau = 0.3485`):** `2.00x` faster than full decoding (`1,837s` vs `3,679s`) with `67.1%` vs `65.8%` 4-benchmark macro accuracy (`+4.6 pp` over time-matched Fixed Budget, `1.13x` faster than Live EAT, `0.0%` hook overhead). On `SQuAD 2.0 Unanswerable`, `2.51x` speedup and `60%` vs `30%` accuracy.
- **Offline 4-benchmark macro (`Qwen3.5-4B`, honest effective tokens):** `0.6932` (`#1`), beating EAT (`0.6915`), DEER (`0.6802`), Dynasor (`0.6716`), Fixed Budget (`0.6659`), and Token Entropy (`0.6570`); `#1` on unseen `MATH-500` (`0.4009`, `+4.5 pp` vs Fixed Budget, `p = 0.008`).
- **Vertical looping (`Huginn-3.5B`):** `2.9523` FineWeb val CE at avg `k=8` vs Uniform Fixed `k=8` (`2.9571`), `Step-KL` (`2.9536`), `LatentDiff` (`2.9537`), and `Entropy` (`3.0976`); `0.710` token-difficulty AUROC vs `LatentDiff` (`0.444`).
- **Known limit:** On short direct non-`<think>` math (`Qwen3-4B-Instruct`, ~287 tokens), cache-forking EAT (`0.675` / `0.445`) and Dynasor (`0.684` / `0.456`) beat the single-pass probe (`0.613` / `0.414`).

## License

MIT
