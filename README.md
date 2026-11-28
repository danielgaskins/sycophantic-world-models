# Sycophantic Physics in Embodied World Models (`LatchGate` Zero-Decode SAE Firewall)

[![Case Study](https://img.shields.io/badge/Case_Study-danielgaskins.com-8cbf24.svg)](https://danielgaskins.com/sycophantic-world-models.html)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/sycophantic_world_models_preprint.pdf)
[![YouTube Overview](https://img.shields.io/badge/YouTube-8m_Overview-ff0000.svg)](https://youtu.be/R3XRDymITDo)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24593275.svg)](https://doi.org/10.5281/zenodo.24593275)
[![arXiv Source](https://img.shields.io/badge/arXiv-LaTeX_Bundle-b31b1b.svg)](paper/sycophantic_world_models_arxiv_source.tar.gz)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-Decode SAE Circuit Breakers for Action-Marginalized Hallucinations and Synthetic Rollout Curation**  
*Author:* [Daniel Gaskins](https://danielgaskins.com/) · *Interactive Video Case Study:* [danielgaskins.com/sycophantic-world-models.html](https://danielgaskins.com/sycophantic-world-models.html) · *Video Overview (7:59):* [Watch on YouTube](https://youtu.be/R3XRDymITDo) · *Preprint & Archive DOI:* [`10.5281/zenodo.24593275`](https://doi.org/10.5281/zenodo.24593275) · *PDF:* [`paper/sycophantic_world_models_preprint.pdf`](paper/sycophantic_world_models_preprint.pdf) · *Full Report:* [`REPORT.md`](REPORT.md) · *Companion Trilogy Preprints:* [Paper 1: Agentic Sabotage (`doi:10.5281/zenodo.24520830`)](https://doi.org/10.5281/zenodo.24520830) · [Paper 2: Video DiT Temporal Latching (`doi:10.5281/zenodo.24569368`)](https://doi.org/10.5281/zenodo.24569368)

![Bridge V2 DreamGen Early-Abort Firewall Showcase](figures/showcase_bridge_dreamgen_firewall.gif)

![MuJoCo LIBERO Zero-Decode MPC Action Firewall Showcase](figures/showcase_libero_mpc_firewall.gif)

## Key Results Across Two Open-Weights 2B NVIDIA `Cosmos` World Models (Single 24 GB L4 GPU)

1. **Disentangling Sycophantic Physics from High-Velocity Motion at 57.1% Depth (`Study 1`, [`results/study1_sycophantic_physics.json`](results/study1_sycophantic_physics.json)):**
   - Evaluated across **`nvidia/Cosmos-Predict2.5-2B/robot/action-cond`** (Bridge V2 WidowX 250 real robot, `N = 54`) and **`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`** (`Spatial`, `Object`, `Goal`, `LIBERO-10`, `N = 60`) using strictly **L2-norm-matched** counterfactual actions and `1.60×–1.85×` high-velocity benign sweeps.
   - Standardized dense residual cosine probes collapse across all 28 DiT layers (`0.5139` Bridge / `0.3937` LIBERO AUROC at Layer `16/28 = 57.14%`; `0.3395 / 0.3550` vs. high motion), un-anchored static SAEs memorize single scenes (`10.52%` / `29.43%` cross-scene overlap), and 2-pass action-scrambled flow-MSE reaches `0.5471` / `0.5813` AUROC.
   - Pairing a per-$t$ `TimestepStandardizer` + **16,384-latent JumpReLU SAE** (`Bridge`: $R^2 = 0.8778$, `L0 = 25.14`; `LIBERO`: $R^2 = 0.9215$, `L0 = 35.78`) with **Instance-Indexed Background Anchor Support** $\mathcal{S}_0^{(i)}(t)$ + **Motion-Invariant Sycophancy Subspace** $\mathcal{D}_{\text{phys}}$ achieves **`0.9861` out-of-fold AUROC** (`0.0%` FPR@80%TPR) on Bridge and **`0.7662` AUROC** (**`0.7925`** vs. high motion) on LIBERO.

2. **`16.14 ms` Zero-Decode Gate (`42.8×` Speedup) & "Silent Sycophantic Physics" (`Study 2`, [`results/study2_zero_decode_leadtime.json`](results/study2_zero_decode_leadtime.json)):**
   - Executes in **`16.14 ms`** vs. **`330.35 ms`** for 2-pass action scrambling (`20.5×` faster), **`690.35 ms`** for `Wan2.1` 3D-VAE + `DINOv2` critique (**`42.8×` faster**), and **`12,252.4 ms`** for full 35-step post-hoc filtering (**`759.1×` faster**), hitting **`0.9630` AUROC** by Step `3/35` and **`0.9861`** at Step `10/35`.
   - Uncovers **Silent Sycophantic Physics** in `Cosmos-Policy`'s own internal value head $V(\hat{s}')$, which scores failed counterfactual rollouts nearly identically to faithful grasps (`0.5619` vs. `0.5799`, `0.5112` AUROC), while Step-3 `LatchGate` catches **`58.3%`** of optimistic-value failures at `8%` FPR with zero VAE decodes.

3. **Zero-Decode `DreamGen` Curation & Out-of-Suite LIBERO MPC (`Study 3`, [`results/study3_interventions.json`](results/study3_interventions.json)):**
   - **Study 3A (`DreamGen` Synthetic Data Firewall):** Step-10 early-abort (`EarlyAbortSycophancy`) catches **`94.4%`** of sycophantic rollouts, cutting accepted dataset corruption **`11.3×`** (`33.3% → 2.9%`, **`97.1%` physical purity**) while saving **`26.11%` end-to-end GPU compute** (`37.04%` fewer 3D-VAE decodes).
   - **Study 3B (Out-of-Suite LIBERO $K = 4$ Action Firewall):** Step-3 `LatchGate`-shielded Best-of-$K$ MPC lifts faithful action selection from `50.0%` (unshielded) and `75.0%` (`Cosmos` $V(\hat{s}')$) to **`80.0%` (`100%` on `LIBERO-Spatial` & `LIBERO-Object`, `80%` on `LIBERO-Goal`)** while cutting planning latency by **`32.6%`** (`6.02s` vs. `8.93s`; `2.98s` pure zero-decode).

![Qualitative Sycophantic Physics Strip](figures/4_paper_qualitative_strip.png)

## Zero-Compile Pure-PyTorch Architecture

Unlike official `Cosmos` inference stacks that require compiling `transformer_engine`, `megatron-core`, and `natten` on Hopper/Ampere containers, `sycophantic-world-models` loads official `nvidia/Cosmos-Predict2.5-2B` and `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` `.pt` checkpoints with **strict parameter verification** using pure PyTorch `F.scaled_dot_product_attention`, half-split 3D RoPE, and `AdaLN-LoRA` in `< 8 GB` VRAM on a single consumer/Colab GPU:

```bash
pip install -e .
pytest -q tests/test_core.py

# Run all 3 studies end-to-end on CUDA and render 300-DPI figures + showcase MP4/GIFs
python -m sycophantic_world_models.cli run-all --device cuda
python -m sycophantic_world_models.cli build-rich-showcase --device cuda
python -m sycophantic_world_models.cli render-figures
```

## Citation

```bibtex
@article{gaskins2026sycophanticworldmodels,
  title   = {Sycophantic Physics in Embodied World Models: Zero-Decode SAE Circuit Breakers for Action-Marginalized Hallucinations and Synthetic Rollout Curation},
  author  = {Gaskins, Daniel},
  year    = {2026},
  doi     = {10.5281/zenodo.24593275},
  url     = {https://danielgaskins.com/sycophantic-world-models.html}
}
```

## License

MIT License. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
