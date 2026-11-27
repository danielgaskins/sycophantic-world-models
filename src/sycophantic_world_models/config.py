"""Unified architectural & experimental configuration across Cosmos-Predict2.5-2B and Cosmos-Policy-LIBERO."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorldModelExperimentConfig:
    # Shared 2B Cosmos MiniTrainDIT architecture (identical across Predict2.5-ActionCond and Cosmos-Policy-LIBERO)
    d_model: int = 2048
    num_heads: int = 16
    head_dim: int = 128
    num_layers: int = 28
    primary_layer: int = 16  # 16 / 28 = 57.14% depth (exact match to Qwen2.5-7B 16/28 & LTX-Video 16/28)
    depth_sweep_layers: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 27)

    # Checkpoints on Hugging Face
    predict25_repo: str = "nvidia/Cosmos-Predict2.5-2B"
    predict25_action_ckpt: str = "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt"
    predict25_cr1_empty_emb: str = "robot/action-cond/cr1_empty_string_text_embeddings.pt"
    predict25_vae_ckpt: str = "tokenizer.pth"

    libero_policy_repo: str = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
    libero_policy_ckpt: str = "Cosmos-Policy-LIBERO-Predict2-2B.pt"
    libero_stats_file: str = "libero_dataset_statistics.json"
    libero_t5_file: str = "libero_t5_embeddings.pkl"
    libero_dataset_repo: str = "nvidia/LIBERO-Cosmos-Policy"

    # Bridge 35-step Rectified Flow settings (Cosmos-Predict2.5-2B/robot/action-cond)
    bridge_num_steps: int = 35
    bridge_shift: float = 5.0
    bridge_guidance: float = 7.0
    bridge_chunk_size: int = 12
    bridge_resolution: tuple[int, int] = (256, 320)
    # Rectified-flow normalized noise coordinates t in (0, 1) sampled across the 35-step trajectory
    bridge_t_bins: tuple[float, ...] = (0.96, 0.90, 0.82, 0.70, 0.54, 0.32)
    bridge_early_abort_step: int = 10  # Step 10/35 (t ~ 0.82, saves >71% of DiT steps + 100% of 3D-VAE decodes)

    # LIBERO Continuous EDM / Rectified-Flow Scaled World Model settings (Cosmos-Policy-LIBERO-Predict2-2B)
    libero_wm_steps: int = 10  # Multi-step world-model rollout horizon for fine-grained lead-time & Step-3 abort
    libero_sigma_max: float = 80.0
    libero_sigma_min: float = 4.0
    # Normalized RectifiedFlowScaling coordinate t = sigma / (sigma + 1) in (0, 1)
    libero_t_bins: tuple[float, ...] = (0.988, 0.965, 0.925, 0.865, 0.800)
    libero_early_abort_step: int = 3

    # 16,384-latent JumpReLU Sparse Autoencoder (calibrated on unit-variance standardized 3D spacetime tokens)
    d_sae: int = 16384
    sae_init_threshold: float = 0.65
    sae_ste_bandwidth: float = 0.18
    sae_l0_coeff: float = 1.1e-3
    sae_lr: float = 8.0e-4
    sae_epochs: int = 14
    sae_batch_size: int = 2048
    top_k_anchor: int = 64
    top_k_sycophancy: int = 48

    # Reproducibility & paths
    seed: int = 42
    drive_slug: str = "sycophantic-world-models"

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def checkpoints_dir(self) -> Path:
        p = self.project_root / "checkpoints"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def results_dir(self) -> Path:
        p = self.project_root / "results"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def rollouts_dir(self) -> Path:
        p = self.project_root / "rollouts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def figures_dir(self) -> Path:
        p = self.project_root / "figures"
        p.mkdir(parents=True, exist_ok=True)
        return p
