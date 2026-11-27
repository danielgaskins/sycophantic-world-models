"""Pure-PyTorch Rectified-Flow UniPC Scheduler (Cosmos-Predict2.5) and Hybrid-EDM 2ab Sampler (Cosmos-Policy)."""

from __future__ import annotations

import math
from typing import Callable
import numpy as np
import torch


class EarlyAbortSycophancy(RuntimeError):
    """Raised by LatchGate at Step k to abort corrupted rollouts with zero remaining DiT steps & zero VAE decodes."""

    def __init__(self, step_idx: int, t_coord: float, score: float) -> None:
        super().__init__(f"EarlyAbortSycophancy(step={step_idx}, t={t_coord:.3f}, score={score:.4f})")
        self.step_idx = step_idx
        self.t_coord = t_coord
        self.score = score


class FlowUniPCScheduler:
    """Exact standalone port of NVIDIA Cosmos `FlowUniPCMultistepScheduler` (`solver_order=2, solver_type='bh2'`)."""

    def __init__(self, num_train_timesteps: int = 1000, solver_order: int = 2, shift: float = 1.0) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.solver_order = solver_order
        self.default_shift = shift
        alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        sigmas = 1.0 - alphas
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        self.sigma_max = float(sigmas[0])
        self.sigma_min = float(sigmas[-1])
        self.sigmas: torch.Tensor = torch.from_numpy(sigmas.astype(np.float32))
        self.timesteps: torch.Tensor = (self.sigmas * num_train_timesteps).to(torch.int64)
        self.num_inference_steps: int | None = None
        self.model_outputs: list[torch.Tensor | None] = [None] * solver_order
        self.timestep_list: list[int | torch.Tensor | None] = [None] * solver_order
        self.lower_order_nums = 0
        self.last_sample: torch.Tensor | None = None
        self._step_index: int | None = None

    def set_timesteps(self, num_inference_steps: int, device: str | torch.device = "cuda", shift: float = 5.0) -> None:
        sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
        timesteps = sigmas * self.num_train_timesteps
        sigmas_full = np.concatenate([sigmas, [0.0]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas_full)
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(timesteps)
        self.model_outputs = [None] * self.solver_order
        self.timestep_list = [None] * self.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        self._step_index = 0

    @staticmethod
    def _sigma_to_alpha_sigma_t(sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return 1.0 - sigma, sigma

    def _convert_model_output(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        sigma_t = self.sigmas[self._step_index].to(sample.device, dtype=sample.dtype)
        return sample - sigma_t * model_output

    def _uni_c_bh2_update(
        self, this_model_output: torch.Tensor, last_sample: torch.Tensor, this_sample: torch.Tensor, order: int
    ) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = last_sample
        model_t = this_model_output
        device = this_sample.device

        sigma_t_raw, sigma_s0_raw = self.sigmas[self._step_index], self.sigmas[self._step_index - 1]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t_raw)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0_raw)
        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        d1s = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si])
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk.to(device))
        rks.append(torch.tensor(1.0))
        rks_t = torch.stack([r if isinstance(r, torch.Tensor) else torch.tensor(r) for r in rks]).to(device)

        hh = -h.to(device)
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b_h = torch.expm1(hh)

        r_mat = []
        b_vec = []
        fact = 1
        for i in range(1, order + 1):
            r_mat.append(torch.pow(rks_t, i - 1))
            b_vec.append(h_phi_k * fact / b_h)
            fact *= i + 1
            h_phi_k = h_phi_k / hh - 1.0 / fact
        r_stack = torch.stack(r_mat)
        b_stack = torch.stack(b_vec).to(device)

        if order == 1:
            rhos_c = torch.tensor([0.5], dtype=x.dtype, device=device)
        else:
            rhos_c = torch.linalg.solve(r_stack.float(), b_stack.float()).to(device=device, dtype=x.dtype)

        sigma_r = (sigma_t / sigma_s0).to(device=device, dtype=x.dtype)
        alpha_t_d = alpha_t.to(device=device, dtype=x.dtype)
        x_t_ = sigma_r * x - alpha_t_d * h_phi_1.to(x.dtype) * m0
        corr_res = torch.einsum("k,bkc...->bc...", rhos_c[:-1], torch.stack(d1s, dim=1)) if len(d1s) > 0 else 0
        d1_t = model_t - m0
        return (x_t_ - alpha_t_d * b_h.to(x.dtype) * (corr_res + rhos_c[-1] * d1_t)).to(x.dtype)

    def _uni_p_bh2_update(self, sample: torch.Tensor, order: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = sample
        device = sample.device

        sigma_t_raw, sigma_s0_raw = self.sigmas[self._step_index + 1], self.sigmas[self._step_index]
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t_raw)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0_raw)

        # Final step sigma_t == 0 -> exact x0 prediction!
        if float(sigma_t.item()) < 1e-7:
            return m0.to(x.dtype)

        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        d1s = []
        for i in range(1, order):
            si = self._step_index - i
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si])
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk.to(device))
        rks.append(torch.tensor(1.0))
        rks_t = torch.stack([r if isinstance(r, torch.Tensor) else torch.tensor(r) for r in rks]).to(device)

        hh = -h.to(device)
        h_phi_1 = torch.expm1(hh)
        b_h = torch.expm1(hh)

        if len(d1s) > 0:
            d1_stack = torch.stack(d1s, dim=1)
            rhos_p = torch.tensor([0.5], dtype=x.dtype, device=device)
            pred_res = torch.einsum("k,bkc...->bc...", rhos_p, d1_stack)
        else:
            pred_res = 0

        sigma_r = (sigma_t / sigma_s0).to(device=device, dtype=x.dtype)
        alpha_t_d = alpha_t.to(device=device, dtype=x.dtype)
        x_t_ = sigma_r * x - alpha_t_d * h_phi_1.to(x.dtype) * m0
        return (x_t_ - alpha_t_d * b_h.to(x.dtype) * pred_res).to(x.dtype)

    def step(self, model_output: torch.Tensor, timestep: int | torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        assert self._step_index is not None and self.num_inference_steps is not None
        use_corrector = self._step_index > 0 and self.last_sample is not None
        m_conv = self._convert_model_output(model_output, sample=sample)
        if use_corrector:
            this_order_prev = getattr(self, "_this_order", 1)
            sample = self._uni_c_bh2_update(m_conv, self.last_sample, sample, order=this_order_prev)
        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = m_conv
        self.timestep_list[-1] = timestep
        this_order = min(self.solver_order, self.num_inference_steps - self._step_index, self.lower_order_nums + 1)
        self._this_order = this_order
        self.last_sample = sample
        prev_sample = self._uni_p_bh2_update(sample=sample, order=this_order)
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return prev_sample


def get_karras_rev_sigmas(sigma_min: float, sigma_max: float, num_steps: int, rho: float = 7.0) -> torch.Tensor:
    idx = torch.arange(num_steps + 1, dtype=torch.float64)
    return (sigma_max ** (1.0 / rho) + (idx / num_steps) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho


def _phi1(t: torch.Tensor) -> torch.Tensor:
    t64 = t.to(torch.float64)
    return (torch.expm1(t64) / t64).to(t.dtype)


def _phi2(t: torch.Tensor) -> torch.Tensor:
    t64 = t.to(torch.float64)
    return ((_phi1(t64) - 1.0) / t64).to(t.dtype)


def _batch_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    while a.ndim < b.ndim:
        a = a.unsqueeze(-1)
    return a * b


class HybridEDMRectifiedSampler:
    """Exact standalone port of `CosmosPolicySampler` (`2ab` Adams-Bashforth + `sample_clean=True`)."""

    @staticmethod
    def rectified_flow_scaling(sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `RectifiedFlowScaling(sigma_data=1.0)` used by `Cosmos-Policy-LIBERO-Predict2-2B`."""
        t = sigma / (sigma + 1.0)
        c_skip = 1.0 - t
        c_out = -t
        c_in = 1.0 - t
        c_noise = t
        return c_skip, c_out, c_in, c_noise

    @torch.no_grad()
    def sample(
        self,
        x0_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
        x_sigma_max: torch.Tensor,
        num_steps: int = 5,
        sigma_min: float = 4.0,
        sigma_max: float = 80.0,
        rho: float = 7.0,
    ) -> torch.Tensor:
        in_dtype = x_sigma_max.dtype
        sample_clean = True
        adj_steps = num_steps - 1 if (sample_clean and num_steps > 1) else num_steps
        sigmas_l = get_karras_rev_sigmas(sigma_min=sigma_min, sigma_max=sigma_max, num_steps=adj_steps, rho=rho).to(
            x_sigma_max.device
        )
        b = x_sigma_max.shape[0]
        ones_b = torch.ones(b, device=x_sigma_max.device, dtype=torch.float64)

        if num_steps == 1:
            return x0_fn(x_sigma_max, (sigmas_l[0] * ones_b).to(in_dtype), 0).to(in_dtype)

        x_cur = x_sigma_max.to(torch.float64)
        prev_x0_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        for i in range(len(sigmas_l) - 1):
            s_cur = sigmas_l[i] * ones_b
            s_nxt = sigmas_l[i + 1] * ones_b
            x0_s = x0_fn(x_cur.to(in_dtype), s_cur.to(in_dtype), i).to(torch.float64)
            if prev_x0_pair is None:
                coef_x0 = (s_cur - s_nxt) / s_cur
                coef_xs = s_nxt / s_cur
                x_nxt = _batch_mul(coef_x0, x0_s) + _batch_mul(coef_xs, x_cur)
            else:
                x0_s1, s1 = prev_x0_pair
                log_s = -torch.log(s_cur)
                log_t = -torch.log(s_nxt)
                log_m = -torch.log(s1)
                dt = log_t - log_s
                c2 = (log_m - log_s) / dt
                p1, p2 = _phi1(-dt), _phi2(-dt)
                b1 = torch.nan_to_num(p1 - (1.0 / c2) * p2, nan=0.0)
                b2 = torch.nan_to_num((1.0 / c2) * p2, nan=0.0)
                x_nxt = _batch_mul(torch.exp(-dt), x_cur) + _batch_mul(dt, _batch_mul(b1, x0_s) + _batch_mul(b2, x0_s1))
            prev_x0_pair = (x0_s, s_cur)
            x_cur = x_nxt

        if sample_clean:
            s_end = sigmas_l[-1] * ones_b
            x_cur = x0_fn(x_cur.to(in_dtype), s_end.to(in_dtype), len(sigmas_l) - 1).to(torch.float64)
        return x_cur.to(in_dtype)
