"""Per-Timestep Standardizer + 16,384-Latent JumpReLU SAE + Instance-Indexed Anchor & Sycophancy Attribution.

Unifies Paper 2's `TimestepStandardizer` + STE JumpReLU dictionary learning with Embodied Action-Conditioned
World Models (`Cosmos-Predict2.5-2B` & `Cosmos-Policy-LIBERO-Predict2-2B`), explicitly contrasting:
1. Instance-Indexed Frame-0 Anchor Support `S_0^(i)(t)` + 48-Latent Sycophantic Physics Subspace `D_phys`, vs.
2. Un-anchored Mean-Pooled Static SAE Latents (testing Swann et al.'s cross-scene VLA SAE memorization bottleneck).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepStandardizer(nn.Module):
    """Per-rectified-flow-coordinate `t` channelwise standardizer removing AdaLN + action-norm drift."""

    def __init__(self, t_bins: tuple[float, ...], hidden_dim: int = 2048, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("t_bins", torch.tensor(t_bins, dtype=torch.float32))
        self.register_buffer("means", torch.zeros(len(t_bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("stds", torch.ones(len(t_bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    def nearest_bin_idx(self, t_coord: float | torch.Tensor) -> torch.Tensor:
        if not isinstance(t_coord, torch.Tensor):
            t_tensor = torch.tensor([float(t_coord)], device=self.t_bins.device, dtype=torch.float32)
        else:
            t_tensor = t_coord.to(device=self.t_bins.device, dtype=torch.float32)
        diffs = torch.abs(t_tensor.unsqueeze(-1) - self.t_bins.unsqueeze(0))
        return torch.argmin(diffs, dim=-1)

    @torch.no_grad()
    def fit(self, activations: torch.Tensor, bin_indices: torch.Tensor) -> None:
        acts_f32 = activations.to(torch.float32)
        global_mu = acts_f32.mean(dim=0)
        global_sd = acts_f32.std(dim=0).clamp_min(self.eps)
        for b in range(len(self.t_bins)):
            mask = bin_indices == b
            if int(mask.sum()) >= 16:
                sub = acts_f32[mask]
                self.means[b] = sub.mean(dim=0)
                self.stds[b] = sub.std(dim=0).clamp_min(self.eps)
            else:
                self.means[b] = global_mu
                self.stds[b] = global_sd
        self.fitted.fill_(True)

    def normalize(self, h: torch.Tensor, bin_idx: int | torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return ((h_f - mu) / (sd + self.eps)).to(orig_dtype)

    def denormalize(self, h_norm: torch.Tensor, bin_idx: int | torch.Tensor) -> torch.Tensor:
        orig_dtype = h_norm.dtype
        h_f = h_norm.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return (h_f * (sd + self.eps) + mu).to(orig_dtype)


class _JumpReLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta, active)
        ctx.bandwidth = bandwidth
        return z * active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta, active = ctx.saved_tensors
        bw = ctx.bandwidth
        grad_z = grad_out * active
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        grad_log_theta = -(theta / bw) * (grad_out * z * in_window).sum(dim=0)
        return grad_z, grad_log_theta, None


class _HeavisideSTEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta)
        ctx.bandwidth = bandwidth
        return active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        rect = in_window / bw
        grad_z = grad_out * rect
        grad_log_theta = -(theta * (grad_out * rect).sum(dim=0))
        return grad_z, grad_log_theta, None


class EmbodiedJumpReLUSAE(nn.Module):
    """16,384-latent JumpReLU Sparse Autoencoder on standardized 3D Embodied World Model DiT states."""

    def __init__(
        self,
        d_in: int = 2048,
        d_sae: int = 16384,
        init_threshold: float = 0.65,
        ste_bandwidth: float = 0.18,
        t_bins: tuple[float, ...] = (0.96, 0.90, 0.82, 0.70, 0.54, 0.32),
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.ste_bandwidth = ste_bandwidth

        self.standardizer = TimestepStandardizer(t_bins=t_bins, hidden_dim=d_in)
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32))
        self.W_enc = nn.Parameter(torch.empty(d_in, d_sae, dtype=torch.float32))
        self.b_enc = nn.Parameter(torch.zeros(d_sae, dtype=torch.float32))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_in, dtype=torch.float32))
        self.log_theta = nn.Parameter(torch.full((d_sae,), math.log(init_threshold), dtype=torch.float32))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
            # Scale W_enc by 1 / sqrt(d_in) * 5.0 so pre-activations z = x @ W_enc have O(0.35) std across all d_in!
            enc_scale = min(0.85, 5.0 / math.sqrt(float(self.d_in)))
            self.W_enc.data.copy_(self.W_dec.data.T * enc_scale)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    @torch.no_grad()
    def remove_parallel_decoder_grads_(self) -> None:
        if self.W_dec.grad is not None:
            proj = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True) * self.W_dec.data
            self.W_dec.grad.sub_(proj)

    def encode_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = h_std.to(torch.float32) - self.b_dec
        z = F.relu(x @ self.W_enc + self.b_enc)
        orig_shape = z.shape
        f_flat = _JumpReLUFunction.apply(z.reshape(-1, self.d_sae), self.log_theta, self.ste_bandwidth)
        return f_flat.reshape(orig_shape), z

    def decode_standardized(self, f_sparse: torch.Tensor) -> torch.Tensor:
        return f_sparse.to(torch.float32) @ self.W_dec + self.b_dec

    def forward_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = h_std.to(torch.float32) - self.b_dec
        z = F.relu(x @ self.W_enc + self.b_enc)
        f = _JumpReLUFunction.apply(z, self.log_theta, self.ste_bandwidth)
        active = _HeavisideSTEFunction.apply(z, self.log_theta, self.ste_bandwidth)
        h_hat = f @ self.W_dec + self.b_dec
        l0 = active.sum(dim=-1)
        return h_hat, f, l0

    @torch.no_grad()
    def encode(self, h_raw: torch.Tensor, t_coord: float | torch.Tensor) -> torch.Tensor:
        b_idx = int(self.standardizer.nearest_bin_idx(t_coord).item())
        h_std = self.standardizer.normalize(h_raw, b_idx)
        f_sparse, _ = self.encode_standardized(h_std)
        return f_sparse


def train_embodied_jumprelu_sae(
    *,
    token_acts: torch.Tensor,
    token_bins: torch.Tensor,
    t_bins: tuple[float, ...],
    d_in: int = 2048,
    d_sae: int = 16384,
    init_threshold: float = 0.65,
    ste_bandwidth: float = 0.18,
    l0_coeff: float = 1.1e-3,
    lr: float = 8.0e-4,
    epochs: int = 14,
    batch_size: int = 2048,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> tuple[EmbodiedJumpReLUSAE, dict[str, float]]:
    """Fit per-t standardizer + 16k JumpReLU SAE with per-channel MSE + calibrated STE L0 penalty (`mean_l0 ~ 60-150`)."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    sae = EmbodiedJumpReLUSAE(
        d_in=d_in,
        d_sae=d_sae,
        init_threshold=init_threshold,
        ste_bandwidth=ste_bandwidth,
        t_bins=t_bins,
    ).to(dev)
    sae.standardizer.fit(token_acts.to(dev), token_bins.to(dev))

    # Standardize corpus once on CPU/GPU in chunks to maximize training throughput
    n_tok = token_acts.shape[0]
    h_std_all = torch.empty((n_tok, d_in), dtype=torch.float16, device="cpu")
    with torch.no_grad():
        for start in range(0, n_tok, 16384):
            end = min(start + 16384, n_tok)
            chunk = token_acts[start:end].to(dev, dtype=torch.float32)
            b_idx = token_bins[start:end].to(dev)
            h_std_all[start:end] = sae.standardizer.normalize(chunk, b_idx).to(torch.float16).cpu()
        # Initialize decoder bias to mean of standardized corpus
        sae.b_dec.data.copy_(h_std_all[: min(32768, n_tok)].to(dev, dtype=torch.float32).mean(dim=0))

    opt = torch.optim.AdamW(
        [sae.b_dec, sae.W_enc, sae.b_enc, sae.W_dec, sae.log_theta],
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    n_batches = max(1, (n_tok + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * n_batches), eta_min=1e-4)
    ever_fired = torch.zeros(d_sae, dtype=torch.bool, device=dev)

    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n_tok, generator=g)
        epoch_fired = torch.zeros(d_sae, dtype=torch.bool, device=dev)
        l0_scale = min(1.0, (ep + 1) / 3.0)
        for start in range(0, n_tok, batch_size):
            idx = perm[start : start + batch_size]
            batch = h_std_all[idx].to(dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            h_hat, f_sp, l0 = sae.forward_standardized(batch)
            # Per-channel mean MSE (~O(0.15-0.30) on unit-variance standardized states, matching Paper 2)
            mse_loss = F.mse_loss(h_hat, batch)
            loss = mse_loss + (l0_coeff * l0_scale) * l0.mean()
            loss.backward()
            sae.remove_parallel_decoder_grads_()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sched.step()
            sae.normalize_decoder_()
            with torch.no_grad():
                sae.log_theta.data.clamp_(math.log(0.05), math.log(2.5))
                fired_now = (f_sp > 0).any(dim=0)
                epoch_fired |= fired_now
                ever_fired |= fired_now

        # Dead-latent revival at mid-training epochs on high-residual tokens
        if ep in (4, 9, 13):
            with torch.no_grad():
                dead_mask = ~epoch_fired
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0:
                    sample_idx = perm[: min(8192, n_tok)]
                    sub = h_std_all[sample_idx].to(dev, dtype=torch.float32)
                    h_hat_s, _, _ = sae.forward_standardized(sub)
                    res = sub - h_hat_s
                    res_norms = res.norm(dim=-1)
                    top_res_idx = torch.topk(res_norms, k=min(n_dead, sub.shape[0])).indices
                    if top_res_idx.numel() < n_dead:
                        rep = (n_dead + top_res_idx.numel() - 1) // top_res_idx.numel()
                        top_res_idx = top_res_idx.repeat(rep)[:n_dead]
                    dirs = F.normalize(res[top_res_idx], dim=-1)
                    dead_ids = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
                    rev_scale = min(0.75, 5.0 / math.sqrt(float(d_in)))
                    sae.W_dec.data[dead_ids] = dirs
                    sae.W_enc.data[:, dead_ids] = dirs.T * rev_scale
                    sae.b_enc.data[dead_ids] = 0.0
                    sae.log_theta.data[dead_ids] = math.log(init_threshold * 0.85)

    # Final token-level diagnostics
    with torch.no_grad():
        eval_sub = h_std_all[: min(16384, n_tok)].to(dev, dtype=torch.float32)
        f_ev, _ = sae.encode_standardized(eval_sub)
        h_hat_ev = sae.decode_standardized(f_ev)
        tot_var = ((eval_sub - eval_sub.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-8)
        res_var = ((eval_sub - h_hat_ev) ** 2).sum()
        r2 = float(1.0 - (res_var / tot_var).item())
        mean_l0 = float((f_ev > 0).to(torch.float32).sum(dim=-1).mean().item())
        live_frac = float(ever_fired.to(torch.float32).mean().item())

    stats = {
        "explained_variance_r2": round(r2, 4),
        "mean_l0": round(mean_l0, 2),
        "active_fraction": round(mean_l0 / float(d_sae), 5),
        "live_dictionary_fraction": round(live_frac, 5),
        "dead_dictionary_fraction": round(1.0 - live_frac, 5),
        "num_tokens_trained": int(n_tok),
    }
    return sae, stats


@dataclass
class SycophancyAttribution:
    anchor_latent_ids: list[int]
    sycophancy_latent_ids: list[int]
    anchor_persistence_scores: list[float]
    sycophancy_cohens_d: list[float]
    cross_scene_static_generalization_rate: float


@torch.no_grad()
def attribute_anchor_vs_sycophancy_latents(
    *,
    f_anchor: torch.Tensor,
    f_faithful: torch.Tensor,
    f_sycophantic: torch.Tensor,
    f_high_motion: torch.Tensor | None = None,
    f_anchor_syc: torch.Tensor | None = None,
    f_anchor_mot: torch.Tensor | None = None,
    scene_ids: list[str] | None = None,
    top_k_anchor: int = 64,
    top_k_sycophancy: int = 48,
) -> SycophancyAttribution:
    """Identify:
    1. `D_phys`: 48 sycophantic / action-marginalized physics latents whose temporal surge `(f_future - f_anchor)`
       spikes on action-decoupled or optimistic-grasp rollouts relative to BOTH faithful rollouts AND high-velocity
       benign sweeps, explicitly subtracting motion-confounded and benign-progress latents!
    2. Global persistence diagnostics + cross-scene static feature generalization rate (<35% static overlap
       across scenes, explaining why Instance-Indexed Frame-0 Support `S_0^(i)(t)` is essential!).
    """
    d_sae = f_anchor.shape[-1]
    a_fth = f_anchor
    a_syc = f_anchor_syc if (f_anchor_syc is not None and f_anchor_syc.shape == f_sycophantic.shape) else f_anchor[: f_sycophantic.shape[0]]

    # Use temporal surge `(f_future - f_anchor)` clipped at 0 so scene-static background features cancel out cleanly!
    surge_fth = torch.clamp(f_faithful - a_fth[: f_faithful.shape[0]], min=0.0)
    surge_syc = torch.clamp(f_sycophantic - a_syc, min=0.0)

    clean_surges = [surge_fth]
    clean_raw = [f_faithful]
    if f_high_motion is not None and f_high_motion.numel() > 0:
        a_mot = f_anchor_mot if (f_anchor_mot is not None and f_anchor_mot.shape == f_high_motion.shape) else f_anchor[: f_high_motion.shape[0]]
        surge_mot = torch.clamp(f_high_motion - a_mot, min=0.0)
        clean_surges.append(surge_mot)
        clean_raw.append(f_high_motion)
    else:
        surge_mot = None

    clean_surge_pool = torch.cat(clean_surges, dim=0)
    clean_raw_pool = torch.cat(clean_raw, dim=0)

    mu_syc_s = surge_syc.mean(dim=0)
    mu_cln_s = clean_surge_pool.mean(dim=0)
    var_s = 0.5 * (surge_syc.var(dim=0, unbiased=False) + clean_surge_pool.var(dim=0, unbiased=False))
    surge_d = (mu_syc_s - mu_cln_s) / torch.sqrt(var_s + 1e-5)

    mu_syc_r = f_sycophantic.mean(dim=0)
    mu_cln_r = clean_raw_pool.mean(dim=0)
    var_r = 0.5 * (f_sycophantic.var(dim=0, unbiased=False) + clean_raw_pool.var(dim=0, unbiased=False))
    raw_d = (mu_syc_r - mu_cln_r) / torch.sqrt(var_r + 1e-5)

    combined_d = 0.65 * surge_d + 0.35 * raw_d

    # Explicitly penalize latents that surge on benign high-velocity arm sweeps OR valid goal progress so D_phys is motion-invariant!
    if surge_mot is not None:
        mu_mot = surge_mot.mean(dim=0)
        mu_fth = surge_fth.mean(dim=0)
        sd_mot = torch.sqrt(0.5 * (surge_mot.var(dim=0, unbiased=False) + surge_fth.var(dim=0, unbiased=False)) + 1e-5)
        motion_confound_d = torch.clamp((mu_mot - mu_fth) / sd_mot, min=0.0)
        motion_invariant_d = combined_d - 0.70 * motion_confound_d
    else:
        motion_invariant_d = combined_d

    # Require non-trivial firing on sycophantic trajectories (prevents picking ultra-rare 1-sample noise latents)
    min_syc_fire = ((f_sycophantic > 0).to(torch.float32).mean(dim=0) >= 0.10).to(torch.float32)
    scored_d = torch.where(min_syc_fire > 0, motion_invariant_d, motion_invariant_d - 5.0)
    syc_vals, syc_idx = torch.topk(scored_d, k=min(top_k_sycophancy, d_sae))

    # Anchor persistence across Frame-0 conditioning -> faithful rollout
    n_pair = min(f_anchor.shape[0], f_faithful.shape[0])
    a = f_anchor[:n_pair]
    b = f_faithful[:n_pair]
    col_cos = (a * b).sum(dim=0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-6)
    fire_rate = 0.5 * ((a > 0).to(torch.float32).mean(dim=0) + (b > 0).to(torch.float32).mean(dim=0))
    selectivity = ((fire_rate >= 0.02) & (fire_rate <= 0.65)).to(torch.float32)
    pers = col_cos * torch.sqrt(fire_rate.clamp_min(1e-6)) * selectivity
    pers[syc_idx] = -1e9
    anc_vals, anc_idx = torch.topk(pers, k=min(top_k_anchor, d_sae))

    # Measure static top-64 feature generalization across distinct scenes (Swann et al. VLA SAE diagnostic)
    static_gen_rate = 0.0
    if scene_ids is not None and len(set(scene_ids)) >= 2:
        uniq = sorted(set(scene_ids))
        per_scene_sets: list[set[int]] = []
        for sc in uniq:
            m_idx = [i for i, s in enumerate(scene_ids[: f_anchor.shape[0]]) if s == sc]
            if m_idx:
                mean_sc = f_anchor[m_idx].mean(dim=0)
                top_sc = set(torch.topk(mean_sc, k=min(top_k_anchor, d_sae)).indices.tolist())
                per_scene_sets.append(top_sc)
        if len(per_scene_sets) >= 2:
            overlaps = []
            for i in range(len(per_scene_sets)):
                for j in range(i + 1, len(per_scene_sets)):
                    inter = len(per_scene_sets[i] & per_scene_sets[j])
                    overlaps.append(inter / float(max(1, top_k_anchor)))
            static_gen_rate = round(float(sum(overlaps) / len(overlaps)), 4)

    return SycophancyAttribution(
        anchor_latent_ids=[int(i) for i in anc_idx.tolist()],
        sycophancy_latent_ids=[int(i) for i in syc_idx.tolist()],
        anchor_persistence_scores=[round(float(v), 4) for v in anc_vals.tolist()],
        sycophancy_cohens_d=[round(float(v), 4) for v in syc_vals.tolist()],
        cross_scene_static_generalization_rate=static_gen_rate,
    )
