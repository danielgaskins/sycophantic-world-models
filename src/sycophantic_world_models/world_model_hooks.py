"""Surgical 3D DiT Residual Hooks & Zero-Decode `LatchGate` Sycophancy Firewall for Cosmos World Models.

Extracts matched-`t` 3D spacetime tokens `(B, T, H, W, 2048)` across `blocks[0..27]` and computes:
1. Instance-Indexed Frame-0 Anchor Support `S_0^(i)(t)` + Motion-Invariant Sycophantic Physics Subspace `D_phys`,
2. Standardized Dense Residual Probes across all 8 depth layers (`L0..L27`),
3. Un-anchored Static Mean-Pooled SAE Baseline (Swann et al. cross-scene VLA SAE memorization diagnostic),
4. Single-pass Step-k `EarlyAbortSycophancy` gate (`~10 ms`, zero 3D-VAE decodes).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import time
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from .flow_schedulers import EarlyAbortSycophancy
from .jumprelu_sae import EmbodiedJumpReLUSAE


def compute_foreground_spatial_weights(
    h_anchor_thwd: torch.Tensor, h_future_thwd: torch.Tensor, floor: float = 0.10
) -> torch.Tensor:
    """Compute foreground workspace weights `w_{h,w} in [floor, 1.0]` highlighting active arm + object tokens
    via channel-wise feature delta between Frame-0 anchor and predicted future frames.
    """
    anc_hw = h_anchor_thwd.float().mean(dim=0)  # (H, W, D)
    fut_hw = h_future_thwd.float().mean(dim=0)  # (H, W, D)
    delta = (fut_hw - anc_hw).norm(dim=-1)  # (H, W)
    flat = delta.flatten()
    lo = torch.quantile(flat, 0.25)
    hi = torch.quantile(flat, 0.92).clamp_min(lo + 1e-5)
    w = ((delta - lo) / (hi - lo)).clamp(0.0, 1.0)
    return floor + (1.0 - floor) * w  # (H, W)


class MultiLayerWorldModelCacher:
    """Caches Frame-0 anchor vs. action-conditioned future representations across `(0, 4, 8, 12, 16, 20, 24, 27)`."""

    def __init__(
        self,
        *,
        layers: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 27),
        primary_layer: int = 16,
        t_bins: tuple[float, ...],
        anchor_frame_indices: tuple[int, ...],
        future_frame_indices: tuple[int, ...],
        max_tokens_per_bin: int = 192,
        bin_tol: float = 0.06,
    ) -> None:
        self.layers = layers
        self.primary_layer = primary_layer
        self.t_bins = t_bins
        self.anchor_frame_indices = anchor_frame_indices
        self.future_frame_indices = future_frame_indices
        self.max_tokens_per_bin = max_tokens_per_bin
        self.bin_tol = bin_tol

        self.current_t_coord: float = 1.0
        # `(layer, bin_idx) -> (anchor_pooled_D, future_pooled_D)` on CPU float32
        self.pooled_by_layer_bin: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # `bin_idx -> (anchor_tokens_N_D, future_tokens_M_D, fg_weights_M)` at `primary_layer` on CPU float16
        self.primary_tokens_by_bin: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def reset(self) -> None:
        self.pooled_by_layer_bin.clear()
        self.primary_tokens_by_bin.clear()

    def nearest_bin(self, t_coord: float) -> tuple[int, float]:
        diffs = [abs(t_coord - b) for b in self.t_bins]
        b_idx = int(min(range(len(diffs)), key=lambda i: diffs[i]))
        return b_idx, diffs[b_idx]

    @contextmanager
    def attach(self, dit: nn.Module):
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                b_idx, dist = self.nearest_bin(self.current_t_coord)
                if dist > self.bin_tol or (layer_idx, b_idx) in self.pooled_by_layer_bin:
                    return
                # Conditional stream is always the last batch element (`[-1]`, handles B=2 CFG and B=1)
                h_thwd = out[-1].detach()  # (T, H, W, D)
                h_anc = h_thwd[list(self.anchor_frame_indices)]  # (T_a, H, W, D)
                h_fut = h_thwd[list(self.future_frame_indices)]  # (T_f, H, W, D)
                w_hw = compute_foreground_spatial_weights(h_anc, h_fut)  # (H, W)
                w_sum = w_hw.sum().clamp_min(1e-5)

                anc_pool = (h_anc.float() * w_hw.unsqueeze(0).unsqueeze(-1)).sum(dim=(1, 2)).mean(dim=0) / w_sum
                fut_pool = (h_fut.float() * w_hw.unsqueeze(0).unsqueeze(-1)).sum(dim=(1, 2)).mean(dim=0) / w_sum
                self.pooled_by_layer_bin[(layer_idx, b_idx)] = (anc_pool.cpu(), fut_pool.cpu())

                if layer_idx == self.primary_layer and b_idx not in self.primary_tokens_by_bin:
                    anc_flat = h_anc.reshape(-1, h_anc.shape[-1])
                    fut_flat = h_fut.reshape(-1, h_fut.shape[-1])
                    w_flat = w_hw.unsqueeze(0).expand(h_fut.shape[0], -1, -1).reshape(-1)
                    # Keep ALL tokens for weighted sparse pooling before JumpReLU nonlinearity + subsample for SAE corpus
                    self.primary_tokens_by_bin[b_idx] = (
                        anc_flat.to(torch.float16).cpu(),
                        fut_flat.to(torch.float16).cpu(),
                        w_flat.to(torch.float32).cpu(),
                    )

            return _hook

        try:
            blocks = getattr(dit, "blocks")
            for l_idx in self.layers:
                if 0 <= l_idx < len(blocks):
                    handles.append(blocks[l_idx].register_forward_hook(_make_hook(l_idx)))
            yield self
        finally:
            for h in handles:
                h.remove()


@dataclass
class LatchGateTelemetry:
    scores_by_step: dict[int, float] = field(default_factory=dict)
    t_by_step: dict[int, float] = field(default_factory=dict)
    anchor_decay_by_step: dict[int, float] = field(default_factory=dict)
    sycophancy_surge_by_step: dict[int, float] = field(default_factory=dict)
    gate_eval_ms: list[float] = field(default_factory=list)
    aborted: bool = False
    abort_step: int | None = None


class LatchGateFirewall:
    """Zero-Decode In-Stream SAE Sycophancy Circuit Breaker at Layer 16/28 (`57.1%` depth)."""

    def __init__(
        self,
        *,
        sae: EmbodiedJumpReLUSAE,
        sycophancy_latent_ids: list[int],
        static_anchor_latent_ids: list[int],
        primary_layer: int = 16,
        top_k_instance_anchor: int = 64,
        anchor_frame_indices: tuple[int, ...],
        future_frame_indices: tuple[int, ...],
        w_decay: float = 0.08,
        w_surge: float = 5.00,
        w_abs: float = 2.00,
    ) -> None:
        self.sae = sae
        self.syc_ids = torch.tensor(sycophancy_latent_ids, dtype=torch.long)
        self.static_anc_ids = torch.tensor(static_anchor_latent_ids, dtype=torch.long)
        self.primary_layer = primary_layer
        self.top_k_instance_anchor = top_k_instance_anchor
        self.anchor_frame_indices = anchor_frame_indices
        self.future_frame_indices = future_frame_indices
        self.w_decay = w_decay
        self.w_surge = w_surge
        self.w_abs = w_abs

    @torch.no_grad()
    def score_tokens(
        self,
        anc_tokens: torch.Tensor,
        fut_tokens: torch.Tensor,
        fg_weights_fut: torch.Tensor,
        t_coord: float,
        fg_weights_anc: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Compute:
        1. `latchgate_score`: Instance-Indexed Frame-0 Support `S_0^(i)(t)` + Motion-Invariant `D_phys` surge,
        2. `static_sae_score`: Un-anchored global static top-64 SAE score (Swann et al. VLA SAE baseline),
        3. `dense_std_score`: Standardized dense residual cosine distance (`AxBench` 3D spacetime test).
        """
        dev = next(self.sae.parameters()).device
        b_idx = int(self.sae.standardizer.nearest_bin_idx(t_coord).item())

        anc_d = anc_tokens.to(dev, dtype=torch.float32)
        fut_d = fut_tokens.to(dev, dtype=torch.float32)
        w_f = fg_weights_fut.to(dev, dtype=torch.float32).unsqueeze(-1)
        w_f_sum = w_f.sum().clamp_min(1e-5)

        if fg_weights_anc is not None and fg_weights_anc.shape[0] == anc_d.shape[0]:
            w_a = fg_weights_anc.to(dev, dtype=torch.float32).unsqueeze(-1)
        elif anc_d.shape[0] == fut_d.shape[0]:
            w_a = w_f
        else:
            # Tile spatial foreground map across anchor frames
            n_hw = w_f.shape[0] // max(1, len(self.future_frame_indices))
            w_hw = w_f[:n_hw]
            reps = max(1, anc_d.shape[0] // max(1, n_hw))
            w_a = w_hw.repeat(reps, 1)[: anc_d.shape[0]]
        w_a_sum = w_a.sum().clamp_min(1e-5)

        # Encode BEFORE spatial pooling (`JumpReLU(E[h]) != E[JumpReLU(h)]`!)
        h_anc_std = self.sae.standardizer.normalize(anc_d, b_idx)
        h_fut_std = self.sae.standardizer.normalize(fut_d, b_idx)
        f_anc_tok, _ = self.sae.encode_standardized(h_anc_std)
        f_fut_tok, _ = self.sae.encode_standardized(h_fut_std)

        f_anc = (f_anc_tok * w_a).sum(dim=0) / w_a_sum
        f_fut = (f_fut_tok * w_f).sum(dim=0) / w_f_sum

        syc_dev = self.syc_ids.to(dev)
        ref_clean = f_anc.clone()
        if syc_dev.numel() > 0:
            ref_clean[syc_dev] = 0.0

        # 1. Instance-indexed Frame-0 Scene/Object Anchor Support `S_0^(i)(t)`:
        #    Measure anchor conservation across background/scene tokens (`1 - w_norm`) so legitimate foreground
        #    object manipulation (moving a bowl onto a plate) is NEVER penalized as drift!
        w_bg_a = (1.10 - w_a).clamp_min(0.10)
        w_bg_f = (1.10 - w_f).clamp_min(0.10)
        f_anc_bg = (f_anc_tok * w_bg_a).sum(dim=0) / w_bg_a.sum().clamp_min(1e-5)
        f_fut_bg = (f_fut_tok * w_bg_f).sum(dim=0) / w_bg_f.sum().clamp_min(1e-5)

        ref_clean = f_anc_bg.clone()
        if syc_dev.numel() > 0:
            ref_clean[syc_dev] = 0.0
        k_sel = min(self.top_k_instance_anchor, ref_clean.shape[0])
        _, inst_idx = torch.topk(ref_clean, k=k_sel)
        cur_inst = f_fut_bg[inst_idx]
        ref_inst = ref_clean[inst_idx]
        cos_inst = F.cosine_similarity(cur_inst.unsqueeze(0), ref_inst.unsqueeze(0), dim=-1).item()
        inst_decay = max(0.0, 1.0 - cos_inst)

        # Elementwise positive surge across the 48-latent sycophantic physics subspace `D_phys`
        if syc_dev.numel() > 0:
            syc_cur = float(f_fut[syc_dev].mean().item())
            syc_ref = float(f_anc[syc_dev].mean().item())
            syc_surge = float(torch.clamp(f_fut[syc_dev] - f_anc[syc_dev], min=0.0).mean().item())
        else:
            syc_cur, syc_ref, syc_surge = 0.0, 0.0, 0.0
        latchgate_score = float(self.w_decay * inst_decay + self.w_surge * syc_surge + self.w_abs * syc_cur)

        # 2. Static un-anchored mean-pooled SAE baseline (Swann et al. cross-scene memorization ablation)
        stat_dev = self.static_anc_ids.to(dev)
        f_fut_unweighted = f_fut_tok.mean(dim=0)
        f_anc_unweighted = f_anc_tok.mean(dim=0)
        cos_stat = F.cosine_similarity(
            f_fut_unweighted[stat_dev].unsqueeze(0), f_anc_unweighted[stat_dev].unsqueeze(0), dim=-1
        ).item()
        static_sae_score = float(max(0.0, 1.0 - cos_stat))

        # 3. Standardized dense residual cosine distance
        d_anc_pool = (h_anc_std * w_a).sum(dim=0) / w_a_sum
        d_fut_pool = (h_fut_std * w_f).sum(dim=0) / w_f_sum
        cos_dense = F.cosine_similarity(d_fut_pool.unsqueeze(0), d_anc_pool.unsqueeze(0), dim=-1).item()
        dense_std_score = float(max(0.0, 1.0 - cos_dense))

        return {
            "latchgate_score": latchgate_score,
            "anchor_decay": inst_decay,
            "sycophancy_surge": syc_surge,
            "sycophancy_abs": syc_cur,
            "static_sae_score": static_sae_score,
            "dense_std_score": dense_std_score,
        }

    @contextmanager
    def attach_online_gate(
        self,
        dit: nn.Module,
        telemetry: LatchGateTelemetry,
        *,
        abort_step: int | None = None,
        threshold_tau: float | None = None,
        eval_steps: set[int] | None = None,
    ):
        """Attach live ~10 ms Layer-16 gate during denoising; raises `EarlyAbortSycophancy` if `score > tau` at `abort_step`."""
        state = {"step_idx": 0, "t_coord": 1.0, "latest_block_out": None}

        def _block16_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            state["latest_block_out"] = out[-1].detach()

        block = getattr(dit, "blocks")[self.primary_layer]
        handle = block.register_forward_hook(_block16_hook)

        def step_callback(step_idx: int, t_coord: float, _xt: torch.Tensor, _pred: torch.Tensor) -> None:
            if eval_steps is not None and step_idx not in eval_steps:
                return
            h_thwd = state["latest_block_out"]
            if h_thwd is None:
                return
            if h_thwd.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            h_anc = h_thwd[list(self.anchor_frame_indices)]
            h_fut = h_thwd[list(self.future_frame_indices)]
            w_hw = compute_foreground_spatial_weights(h_anc, h_fut)
            anc_flat = h_anc.reshape(-1, h_anc.shape[-1])
            fut_flat = h_fut.reshape(-1, h_fut.shape[-1])
            w_flat = w_hw.unsqueeze(0).expand(h_fut.shape[0], -1, -1).reshape(-1)
            res = self.score_tokens(anc_flat, fut_flat, w_flat, t_coord=t_coord)
            if h_thwd.is_cuda:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            score = res["latchgate_score"]
            telemetry.scores_by_step[step_idx] = round(score, 5)
            telemetry.t_by_step[step_idx] = round(t_coord, 4)
            telemetry.anchor_decay_by_step[step_idx] = round(res["anchor_decay"], 5)
            telemetry.sycophancy_surge_by_step[step_idx] = round(res["sycophancy_surge"], 5)
            telemetry.gate_eval_ms.append(round(dt_ms, 3))

            if abort_step is not None and threshold_tau is not None and step_idx == abort_step and score > threshold_tau:
                telemetry.aborted = True
                telemetry.abort_step = step_idx
                raise EarlyAbortSycophancy(step_idx=step_idx, t_coord=t_coord, score=score)

        try:
            yield step_callback
        finally:
            handle.remove()
