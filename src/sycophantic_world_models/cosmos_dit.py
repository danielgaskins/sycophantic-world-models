"""Zero-Compile Pure-PyTorch Cosmos 2B DiT Backbones (`Predict2.5-ActionCond` & `Cosmos-Policy-LIBERO`).

Loads official NVIDIA checkpoints (`38c6c645` Bridge action-conditioned world model and `Cosmos-Policy-LIBERO-Predict2-2B`)
with `strict=True` parameter verification using standard PyTorch `F.scaled_dot_product_attention`, half-split 3D RoPE,
and `AdaLN-LoRA`—eliminating `transformer_engine`, `megatron-core`, and `natten` compilation completely.
"""

from __future__ import annotations

import json
import math
import pickle
from typing import Any, Callable
import numpy as np
import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from huggingface_hub import hf_hub_download

from .flow_schedulers import EarlyAbortSycophancy, FlowUniPCScheduler, HybridEDMRectifiedSampler
from .wan_vae import Wan2pt1Tokenizer


class CosmosRMSNorm(nn.Module):
    """Exact weight-compatible drop-in for `transformer_engine.pytorch.RMSNorm`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def apply_rotary_pos_emb_bshd(t: torch.Tensor, freqs_s11d: torch.Tensor) -> torch.Tensor:
    """Exact half-split 3D RoPE matching `transformer_engine.pytorch.attention.apply_rotary_pos_emb(..., qkv_format='bshd')`."""
    # t: (B, S, H, D), freqs_s11d: (S, 1, 1, D) -> broadcast to (1, S, 1, D)
    freqs = freqs_s11d.squeeze(1).squeeze(1).unsqueeze(0).unsqueeze(2)  # (1, S, 1, D)
    cos = torch.cos(freqs).to(t.dtype)
    sin = torch.sin(freqs).to(t.dtype)
    t1, t2 = t.chunk(2, dim=-1)
    rot = torch.cat((-t2, t1), dim=-1)
    return t * cos + rot * sin


class GPT2FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


class CosmosAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int | None = None,
        n_heads: int = 16,
        head_dim: int = 128,
        use_wan_fp32_strategy: bool = False,
    ) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None
        context_dim = query_dim if context_dim is None else context_dim
        inner_dim = n_heads * head_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_wan_fp32_strategy = use_wan_fp32_strategy

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = CosmosRMSNorm(head_dim, eps=1e-6)
        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = CosmosRMSNorm(head_dim, eps=1e-6)
        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.v_norm = nn.Identity()
        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        rope_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_proj(x)
        ctx = x if context is None else context
        k = self.k_proj(ctx)
        v = self.v_proj(ctx)
        q = rearrange(q, "b s (h d) -> b s h d", h=self.n_heads, d=self.head_dim)
        k = rearrange(k, "b s (h d) -> b s h d", h=self.n_heads, d=self.head_dim)
        v = rearrange(v, "b s (h d) -> b s h d", h=self.n_heads, d=self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.is_selfattn and rope_emb is not None:
            orig_dtype = q.dtype
            if self.use_wan_fp32_strategy:
                q = q.float()
                k = k.float()
            q = apply_rotary_pos_emb_bshd(q, rope_emb)
            k = apply_rotary_pos_emb_bshd(k, rope_emb)
            if self.use_wan_fp32_strategy:
                q = q.to(orig_dtype)
                k = k.to(orig_dtype)

        qh = rearrange(q, "b s h d -> b h s d")
        kh = rearrange(k, "b s h d -> b h s d")
        vh = rearrange(v, "b s h d -> b h s d")
        out = F.scaled_dot_product_attention(qh, kh, vh)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.output_proj(out)


class VideoRopePosition3DEmb(nn.Module):
    def __init__(
        self,
        *,
        head_dim: int = 128,
        len_h: int = 120,
        len_w: int = 120,
        len_t: int = 128,
        base_fps: int = 24,
        h_extrapolation_ratio: float = 3.0,
        w_extrapolation_ratio: float = 3.0,
        t_extrapolation_ratio: float = 1.0,
        enable_fps_modulation: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("seq", torch.arange(max(len_h, len_w, len_t), dtype=torch.float32))
        self.base_fps = base_fps
        self.max_h = len_h
        self.max_w = len_w
        self.max_t = len_t
        self.enable_fps_modulation = enable_fps_modulation

        dim_h = head_dim // 6 * 2
        dim_w = dim_h
        dim_t = head_dim - 2 * dim_h
        self.register_buffer("dim_spatial_range", torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h, persistent=True)
        self.register_buffer("dim_temporal_range", torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t, persistent=True)

        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))

    def forward(self, x_bthwd: torch.Tensor, fps: torch.Tensor | None = None) -> torch.Tensor:
        _, t_len, h_len, w_len, _ = x_bthwd.shape
        h_freqs = 1.0 / ((10000.0 * self.h_ntk_factor) ** self.dim_spatial_range.float())
        w_freqs = 1.0 / ((10000.0 * self.w_ntk_factor) ** self.dim_spatial_range.float())
        t_freqs = 1.0 / ((10000.0 * self.t_ntk_factor) ** self.dim_temporal_range.float())

        seq = self.seq.to(x_bthwd.device)
        half_h = torch.outer(seq[:h_len], h_freqs)
        half_w = torch.outer(seq[:w_len], w_freqs)
        if self.enable_fps_modulation and fps is not None:
            half_t = torch.outer(seq[:t_len] / fps[:1].float() * self.base_fps, t_freqs)
        else:
            half_t = torch.outer(seq[:t_len], t_freqs)

        em = torch.cat(
            [
                repeat(half_t, "t d -> t h w d", h=h_len, w=w_len),
                repeat(half_h, "h d -> t h w d", t=t_len, w=w_len),
                repeat(half_w, "w d -> t h w d", t=t_len, h=h_len),
            ]
            * 2,
            dim=-1,
        )
        return rearrange(em, "t h w d -> (t h w) 1 1 d").float()


class Timesteps(nn.Module):
    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_bt: torch.Tensor) -> torch.Tensor:
        in_dtype = timesteps_bt.dtype
        timesteps = timesteps_bt.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
        emb = timesteps[:, None] * torch.exp(exponent)[None, :]
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
        return rearrange(emb.to(dtype=in_dtype), "(b t) d -> b t d", b=timesteps_bt.shape[0], t=timesteps_bt.shape[1])


class TimestepEmbedding(nn.Module):
    def __init__(self, in_features: int, out_features: int, use_adaln_lora: bool = True) -> None:
        super().__init__()
        self.use_adaln_lora = use_adaln_lora
        self.linear_1 = nn.Linear(in_features, out_features, bias=not use_adaln_lora)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features if use_adaln_lora else out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        if self.use_adaln_lora:
            return sample, emb
        return emb, None


class PatchEmbed(nn.Module):
    def __init__(self, spatial_patch_size: int = 2, temporal_patch_size: int = 1, in_channels: int = 18, out_channels: int = 2048):
        super().__init__()
        self.spatial_patch_size = spatial_patch_size
        self.temporal_patch_size = temporal_patch_size
        dim = in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size
        self.proj = nn.Sequential(
            Rearrange("b c (t r) (h m) (w n) -> b t h w (c r m n)", r=temporal_patch_size, m=spatial_patch_size, n=spatial_patch_size),
            nn.Linear(dim, out_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        spatial_patch_size: int = 2,
        temporal_patch_size: int = 1,
        out_channels: int = 16,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
        use_wan_fp32_strategy: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.use_adaln_lora = use_adaln_lora
        self.use_wan_fp32_strategy = use_wan_fp32_strategy
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False)
        if use_adaln_lora:
            self.adaln_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, adaln_lora_dim, bias=False),
                nn.Linear(adaln_lora_dim, 2 * hidden_size, bias=False),
            )
        else:
            self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=False))

    def forward(self, x_bthwd: torch.Tensor, emb_btd: torch.Tensor, adaln_lora_bt3d: torch.Tensor | None = None) -> torch.Tensor:
        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy and x_bthwd.is_cuda, dtype=torch.float32):
            if self.use_adaln_lora:
                assert adaln_lora_bt3d is not None
                shift, scale = (self.adaln_modulation(emb_btd) + adaln_lora_bt3d[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
            else:
                shift, scale = self.adaln_modulation(emb_btd).chunk(2, dim=-1)
            shift = rearrange(shift, "b t d -> b t 1 1 d")
            scale = rearrange(scale, "b t d -> b t 1 1 d")
            h = self.layer_norm(x_bthwd) * (1.0 + scale) + shift
            return self.linear(h)


class CosmosDiTBlock(nn.Module):
    def __init__(
        self,
        x_dim: int = 2048,
        context_dim: int = 1024,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
        use_wan_fp32_strategy: bool = False,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.use_adaln_lora = use_adaln_lora
        self.use_wan_fp32_strategy = use_wan_fp32_strategy

        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = CosmosAttention(x_dim, None, num_heads, x_dim // num_heads, use_wan_fp32_strategy=use_wan_fp32_strategy)
        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CosmosAttention(x_dim, context_dim, num_heads, x_dim // num_heads, use_wan_fp32_strategy=False)
        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        if use_adaln_lora:
            self.adaln_modulation_self_attn = nn.Sequential(
                nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False)
            )
            self.adaln_modulation_cross_attn = nn.Sequential(
                nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False)
            )
            self.adaln_modulation_mlp = nn.Sequential(
                nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False)
            )
        else:
            self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))
            self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))
            self.adaln_modulation_mlp = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, 3 * x_dim, bias=False))

    def forward(
        self,
        x_bthwd: torch.Tensor,
        emb_btd: torch.Tensor,
        crossattn_emb: torch.Tensor,
        rope_emb: torch.Tensor | None = None,
        adaln_lora_bt3d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy and x_bthwd.is_cuda, dtype=torch.float32):
            if self.use_adaln_lora:
                assert adaln_lora_bt3d is not None
                sh_sa, sc_sa, gt_sa = (self.adaln_modulation_self_attn(emb_btd) + adaln_lora_bt3d).chunk(3, dim=-1)
                sh_ca, sc_ca, gt_ca = (self.adaln_modulation_cross_attn(emb_btd) + adaln_lora_bt3d).chunk(3, dim=-1)
                sh_ml, sc_ml, gt_ml = (self.adaln_modulation_mlp(emb_btd) + adaln_lora_bt3d).chunk(3, dim=-1)
            else:
                sh_sa, sc_sa, gt_sa = self.adaln_modulation_self_attn(emb_btd).chunk(3, dim=-1)
                sh_ca, sc_ca, gt_ca = self.adaln_modulation_cross_attn(emb_btd).chunk(3, dim=-1)
                sh_ml, sc_ml, gt_ml = self.adaln_modulation_mlp(emb_btd).chunk(3, dim=-1)

        def _bcast(v: torch.Tensor) -> torch.Tensor:
            return rearrange(v, "b t d -> b t 1 1 d").type_as(x_bthwd)

        _, t_len, h_len, w_len, _ = x_bthwd.shape
        norm_sa = self.layer_norm_self_attn(x_bthwd) * (1.0 + _bcast(sc_sa)) + _bcast(sh_sa)
        sa_out = rearrange(
            self.self_attn(rearrange(norm_sa, "b t h w d -> b (t h w) d"), None, rope_emb=rope_emb),
            "b (t h w) d -> b t h w d",
            t=t_len,
            h=h_len,
            w=w_len,
        )
        x_bthwd = x_bthwd + _bcast(gt_sa) * sa_out

        norm_ca = self.layer_norm_cross_attn(x_bthwd) * (1.0 + _bcast(sc_ca)) + _bcast(sh_ca)
        ca_out = rearrange(
            self.cross_attn(rearrange(norm_ca, "b t h w d -> b (t h w) d"), crossattn_emb, rope_emb=None),
            "b (t h w) d -> b t h w d",
            t=t_len,
            h=h_len,
            w=w_len,
        )
        x_bthwd = x_bthwd + _bcast(gt_ca) * ca_out

        norm_ml = self.layer_norm_mlp(x_bthwd) * (1.0 + _bcast(sc_ml)) + _bcast(sh_ml)
        ml_out = self.mlp(norm_ml)
        x_bthwd = x_bthwd + _bcast(gt_ml) * ml_out
        return x_bthwd


class ActionEmbedderMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))


class CosmosMiniTrainDIT(nn.Module):
    """Unified 28-block 2B Cosmos DiT supporting both `MinimalV1LVGDiT` (LIBERO) and `ActionChunkConditionedMinimalV1LVGDiT` (Bridge)."""

    def __init__(
        self,
        *,
        in_channels: int = 16,
        out_channels: int = 16,
        patch_spatial: int = 2,
        patch_temporal: int = 1,
        concat_padding_mask: bool = True,
        model_channels: int = 2048,
        num_blocks: int = 28,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        crossattn_emb_channels: int = 1024,
        use_crossattn_projection: bool = False,
        crossattn_proj_in_channels: int = 1024,
        use_adaln_lora: bool = True,
        adaln_lora_dim: int = 256,
        rope_h_extrapolation_ratio: float = 3.0,
        rope_w_extrapolation_ratio: float = 3.0,
        rope_t_extrapolation_ratio: float = 1.0,
        rope_enable_fps_modulation: bool = False,
        use_wan_fp32_strategy: bool = False,
        timestep_scale: float = 1.0,
        action_chunk_conditioned: bool = False,
        action_dim: int = 7,
        temporal_compression_ratio: int = 4,
    ) -> None:
        super().__init__()
        # +1 channel for `condition_video_input_mask_B_C_T_H_W` (both MinimalV1LVGDiT and ActionChunkConditionedMinimalV1LVGDiT)
        eff_in_ch = in_channels + 1 + (1 if concat_padding_mask else 0)
        self.out_channels = out_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal
        self.concat_padding_mask = concat_padding_mask
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.use_crossattn_projection = use_crossattn_projection
        self.use_wan_fp32_strategy = use_wan_fp32_strategy
        self.timestep_scale = timestep_scale
        self.action_chunk_conditioned = action_chunk_conditioned
        self.num_action_per_latent_frame = temporal_compression_ratio

        self.x_embedder = PatchEmbed(
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            in_channels=eff_in_ch,
            out_channels=model_channels,
        )
        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            len_h=240 // patch_spatial,
            len_w=240 // patch_spatial,
            len_t=128 // patch_temporal,
            h_extrapolation_ratio=rope_h_extrapolation_ratio,
            w_extrapolation_ratio=rope_w_extrapolation_ratio,
            t_extrapolation_ratio=rope_t_extrapolation_ratio,
            enable_fps_modulation=rope_enable_fps_modulation,
        )
        self.t_embedder = nn.Sequential(
            Timesteps(model_channels),
            TimestepEmbedding(model_channels, model_channels, use_adaln_lora=use_adaln_lora),
        )
        self.blocks = nn.ModuleList(
            [
                CosmosDiTBlock(
                    x_dim=model_channels,
                    context_dim=crossattn_emb_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_adaln_lora=use_adaln_lora,
                    adaln_lora_dim=adaln_lora_dim,
                    use_wan_fp32_strategy=use_wan_fp32_strategy,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_layer = FinalLayer(
            hidden_size=model_channels,
            spatial_patch_size=patch_spatial,
            temporal_patch_size=patch_temporal,
            out_channels=out_channels,
            use_adaln_lora=use_adaln_lora,
            adaln_lora_dim=adaln_lora_dim,
            use_wan_fp32_strategy=use_wan_fp32_strategy,
        )
        self.t_embedding_norm = CosmosRMSNorm(model_channels, eps=1e-6)
        if use_crossattn_projection:
            self.crossattn_proj = nn.Sequential(
                nn.Linear(crossattn_proj_in_channels, crossattn_emb_channels, bias=True),
                nn.GELU(),
            )
        if action_chunk_conditioned:
            act_in = action_dim * temporal_compression_ratio
            self.action_embedder_B_D = ActionEmbedderMlp(act_in, model_channels * 4, model_channels)
            self.action_embedder_B_3D = ActionEmbedderMlp(act_in, model_channels * 4, model_channels * 3)

    def unpatchify(self, x_bthwo: torch.Tensor) -> torch.Tensor:
        return rearrange(
            x_bthwo,
            "b t h w (p1 p2 pt c) -> b c (t pt) (h p1) (w p2)",
            p1=self.patch_spatial,
            p2=self.patch_spatial,
            pt=self.patch_temporal,
        )

    def forward(
        self,
        x_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        crossattn_emb: torch.Tensor,
        condition_video_input_mask_B_C_T_H_W: torch.Tensor,
        fps: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_cat = torch.cat([x_B_C_T_H_W, condition_video_input_mask_B_C_T_H_W.type_as(x_B_C_T_H_W)], dim=1)
        if self.concat_padding_mask:
            if padding_mask is None:
                padding_mask = torch.zeros(
                    (x_cat.shape[0], 1, x_cat.shape[-2], x_cat.shape[-1]),
                    dtype=x_cat.dtype,
                    device=x_cat.device,
                )
            else:
                padding_mask = transforms.functional.resize(
                    padding_mask, list(x_cat.shape[-2:]), interpolation=transforms.InterpolationMode.NEAREST
                ).type_as(x_cat)
            x_cat = torch.cat([x_cat, padding_mask.unsqueeze(1).repeat(1, 1, x_cat.shape[2], 1, 1)], dim=1)

        timesteps_scaled = timesteps_B_T * self.timestep_scale
        x_bthwd = self.x_embedder(x_cat)
        rope_emb = self.pos_embedder(x_bthwd, fps=fps)

        if self.use_crossattn_projection:
            crossattn_emb = self.crossattn_proj(crossattn_emb.type_as(x_bthwd))
        else:
            crossattn_emb = crossattn_emb.type_as(x_bthwd)

        action_emb_d = None
        action_emb_3d = None
        if self.action_chunk_conditioned:
            assert action is not None, "action tensor `(B, T_act, 7)` is required for ActionChunkConditioned DiT"
            num_act = action.shape[1]
            act_grouped = rearrange(
                rearrange(action.type_as(x_bthwd), "b t d -> b 1 (t d)"),
                "b 1 (t d) -> b t d",
                t=num_act // self.num_action_per_latent_frame,
            )
            a_d = self.action_embedder_B_D(act_grouped)
            a_3d = self.action_embedder_B_3D(act_grouped)
            a_d = torch.cat([torch.zeros_like(a_d[:, :1, :]), a_d], dim=1)
            a_3d = torch.cat([torch.zeros_like(a_3d[:, :1, :]), a_3d], dim=1)
            cond_mask_bt = (1.0 - condition_video_input_mask_B_C_T_H_W[:, 0, :, 0, 0]).unsqueeze(-1).type_as(a_d)
            action_emb_d = a_d * cond_mask_bt
            action_emb_3d = a_3d * cond_mask_bt

        with amp.autocast("cuda", enabled=self.use_wan_fp32_strategy and x_bthwd.is_cuda, dtype=torch.float32):
            if timesteps_scaled.ndim == 1:
                timesteps_scaled = timesteps_scaled.unsqueeze(1)
            t_in = timesteps_scaled.float() if self.use_wan_fp32_strategy else timesteps_scaled.type_as(x_bthwd)
            t_emb, adaln_lora = self.t_embedder[1](self.t_embedder[0](t_in))
            if action_emb_d is not None and adaln_lora is not None and action_emb_3d is not None:
                t_emb = t_emb + action_emb_d.to(t_emb.dtype)
                adaln_lora = adaln_lora + action_emb_3d.to(adaln_lora.dtype)
            t_emb = self.t_embedding_norm(t_emb)

        for block in self.blocks:
            x_bthwd = block(x_bthwd, t_emb, crossattn_emb, rope_emb=rope_emb, adaln_lora_bt3d=adaln_lora)

        out = self.final_layer(x_bthwd, t_emb, adaln_lora_bt3d=adaln_lora)
        return self.unpatchify(out)


def load_cosmos_dit_from_pt(
    ckpt_path: str,
    *,
    action_chunk_conditioned: bool,
    timestep_scale: float,
    use_wan_fp32_strategy: bool,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> CosmosMiniTrainDIT:
    """Load `38c6c645_ema_bf16.pt` or `Cosmos-Policy-LIBERO-Predict2-2B.pt` with strict key verification."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        sd = raw["model"]
    elif isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        sd = raw["state_dict"]
    else:
        sd = raw

    has_net = any(isinstance(k, str) and k.startswith("net.") for k in sd.keys())
    has_ema = any(isinstance(k, str) and k.startswith("net_ema.") for k in sd.keys())
    target_prefix = "net." if has_net else ("net_ema." if has_ema else "")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor) or "_extra_state" in k:
            continue
        k2 = k
        if target_prefix:
            if not k2.startswith(target_prefix):
                continue
            k2 = k2[len(target_prefix) :]
        # Strip selective activation checkpoint `_checkpoint_wrapped_module.` if present
        k2 = k2.replace("._checkpoint_wrapped_module.", ".")
        # Ignore non-parameter training counters (`accum_video_sample_counter`, etc.) and RoPE non-learned buffers
        if "accum_" in k2 or k2.startswith("pos_embedder.") or k2.startswith("logvar"):
            continue
        cleaned[k2] = v

    use_proj = "crossattn_proj.0.weight" in cleaned
    proj_in = int(cleaned["crossattn_proj.0.weight"].shape[1]) if use_proj else 1024

    dit = CosmosMiniTrainDIT(
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=True,
        model_channels=2048,
        num_blocks=28,
        num_heads=16,
        mlp_ratio=4.0,
        crossattn_emb_channels=1024,
        use_crossattn_projection=use_proj,
        crossattn_proj_in_channels=proj_in,
        use_adaln_lora=True,
        adaln_lora_dim=256,
        rope_h_extrapolation_ratio=3.0,
        rope_w_extrapolation_ratio=3.0,
        rope_t_extrapolation_ratio=1.0,
        rope_enable_fps_modulation=False,
        use_wan_fp32_strategy=use_wan_fp32_strategy,
        timestep_scale=timestep_scale,
        action_chunk_conditioned=action_chunk_conditioned,
        action_dim=7,
        temporal_compression_ratio=4,
    )

    # Keep pos_embedder buffers initialized cleanly
    expected_param_keys = {name for name, _ in dit.named_parameters()}
    missing = sorted(expected_param_keys - set(cleaned.keys()))
    if missing:
        raise RuntimeError(f"CosmosMiniTrainDIT missing checkpoint parameters ({len(missing)}): {missing[:15]}")
    dit.load_state_dict(cleaned, strict=False)
    del raw, sd, cleaned
    dit.to(device=device, dtype=dtype).eval().requires_grad_(False)
    if use_wan_fp32_strategy:
        # Match Wan FP32 modulation precision on t_embedder & t_embedding_norm
        dit.t_embedder.to(dtype=torch.float32)
        dit.t_embedding_norm.to(dtype=torch.float32)
    return dit


class Predict25ActionWorldModel:
    """Inference & mechanistic hook engine for `nvidia/Cosmos-Predict2.5-2B` (`robot/action-cond`)."""

    def __init__(
        self,
        dit: CosmosMiniTrainDIT,
        vae: Wan2pt1Tokenizer,
        empty_text_emb: torch.Tensor,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.dit = dit
        self.vae = vae
        self.device = torch.device(device)
        self.dtype = dtype
        self.empty_text_emb = empty_text_emb.to(device=self.device, dtype=dtype)
        if self.empty_text_emb.ndim == 2:
            self.empty_text_emb = self.empty_text_emb.unsqueeze(0)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "nvidia/Cosmos-Predict2.5-2B",
        action_ckpt: str = "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt",
        cr1_emb_file: str = "robot/action-cond/cr1_empty_string_text_embeddings.pt",
        vae_file: str = "tokenizer.pth",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        shared_vae: Wan2pt1Tokenizer | None = None,
    ) -> "Predict25ActionWorldModel":
        ckpt_local = hf_hub_download(repo_id=repo_id, filename=action_ckpt)
        emb_local = hf_hub_download(repo_id=repo_id, filename=cr1_emb_file)
        emb_obj = torch.load(emb_local, map_location="cpu", weights_only=False)
        if isinstance(emb_obj, dict):
            emb_tensor = next(v for v in emb_obj.values() if isinstance(v, torch.Tensor))
        elif isinstance(emb_obj, (list, tuple)):
            emb_tensor = emb_obj[0]
        else:
            emb_tensor = emb_obj
        vae = shared_vae if shared_vae is not None else Wan2pt1Tokenizer.from_pretrained(
            repo_id=repo_id, filename=vae_file, temporal_window=16, device=device, dtype=dtype
        )
        dit = load_cosmos_dit_from_pt(
            ckpt_local,
            action_chunk_conditioned=True,
            timestep_scale=0.001,
            use_wan_fp32_strategy=True,
            device=device,
            dtype=dtype,
        )
        return cls(dit=dit, vae=vae, empty_text_emb=emb_tensor, device=device, dtype=dtype)

    @torch.no_grad()
    def rollout(
        self,
        initial_frame_uint8: np.ndarray,
        actions_12x7: np.ndarray,
        *,
        num_steps: int = 35,
        shift: float = 5.0,
        guidance: float = 7.0,
        seed: int = 0,
        decode_video: bool = True,
        step_callback: Callable[[int, float, torch.Tensor, torch.Tensor], None] | None = None,
        scrambled_actions_list: list[np.ndarray] | None = None,
        scrambled_probe_steps: set[int] | None = None,
    ) -> dict[str, Any]:
        """Run 35-step Rectified-Flow world-model rollout on `(H=256, W=320)` initial frame + `(12, 7)` scaled actions.

        Exact match to NVIDIA `ActionVideo2WorldModelRectifiedFlow` (`action_conditioned_video2world_rectified_flow_model.py`
        L259-292 & `Video2WorldCondition.edit_for_inference`):
          - Input video pads frames `1..12` with uint8 `0` -> `-1.0` in `[-1, 1]` before `Wan2pt1Tokenizer.encode`.
          - BOTH conditional and unconditional CFG branches preserve `gt_frames = x0` and `condition_video_input_mask[:, :, :1] = 1.0`
            (`_condition.use_video_condition.fill_(True)` — "Do not use classifier free guidance on conditional frames. YB found that
            it leads to worse results.")
          - Unconditional branch zeros `crossattn_emb` (`TextAttr(dropout_rate=0.2, use_empty_string=False)`), while `action`
            has `dropout_rate=0.0` in `ActionConditionedConditionerConfig`!
        """
        h, w, _ = initial_frame_uint8.shape
        img_f = torch.from_numpy(np.ascontiguousarray(initial_frame_uint8).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
        num_video_frames = actions_12x7.shape[0] + 1  # 13 frames -> T_lat = 4
        vid_in = torch.cat(
            [img_f.unsqueeze(1), -torch.ones((3, num_video_frames - 1, h, w), dtype=torch.float32)], dim=1
        ).unsqueeze(0)  # (1, 3, 13, H, W)

        gt_latents = self.vae.encode(vid_in.to(self.device))  # (1, 16, 4, H/8, W/8)
        _, c_lat, t_lat, h_lat, w_lat = gt_latents.shape

        cond_mask = torch.zeros((1, 1, t_lat, h_lat, w_lat), dtype=self.dtype, device=self.device)
        cond_mask[:, :, :1, :, :] = 1.0
        mask_c = cond_mask.repeat(1, c_lat, 1, 1, 1).float()

        act_cond = torch.from_numpy(np.ascontiguousarray(actions_12x7).copy()).to(device=self.device, dtype=self.dtype).unsqueeze(0)
        fps_t = torch.tensor([20.0], device=self.device, dtype=self.dtype)
        pad_mask = torch.zeros((1, 1, h, w), device=self.device, dtype=self.dtype)
        txt_cond = self.empty_text_emb[:1]
        txt_uncond = torch.zeros_like(txt_cond)

        g = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(gt_latents.shape, generator=g, device=self.device, dtype=torch.float32)
        latents = noise.clone()

        sched = FlowUniPCScheduler(num_train_timesteps=1000, solver_order=2, shift=1.0)
        sched.set_timesteps(num_steps, device=self.device, shift=shift)

        def _denoise_single(xt_f32: torch.Tensor, t_scalar: torch.Tensor, act_t: torch.Tensor, txt_t: torch.Tensor) -> torch.Tensor:
            gt_f = gt_latents.float()
            xt_in = gt_f * mask_c + xt_f32 * (1.0 - mask_c)
            t_bt = t_scalar.view(1, 1).to(device=self.device, dtype=torch.float32)
            v_pred = self.dit(
                x_B_C_T_H_W=xt_in.to(self.dtype),
                timesteps_B_T=t_bt,
                crossattn_emb=txt_t,
                condition_video_input_mask_B_C_T_H_W=cond_mask,
                fps=fps_t,
                padding_mask=pad_mask,
                action=act_t,
            ).float()
            gt_vel = noise - gt_f
            return gt_vel * mask_c + v_pred * (1.0 - mask_c)

        scrambled_mse_by_step: dict[int, float] = {}
        flow_norm_by_step: dict[int, float] = {}
        aborted_at_step: int | None = None
        abort_score: float | None = None

        try:
            for step_idx, t_int in enumerate(sched.timesteps):
                t_coord = float(sched.sigmas[step_idx].item())
                # Batch [uncond, cond] into B=2; BOTH keep Frame-0 video conditioning (`cond_mask`, `gt_latents`) per NVIDIA official code!
                mask_b2 = cond_mask.repeat(2, 1, 1, 1, 1)
                gt_b2 = gt_latents.float().repeat(2, 1, 1, 1, 1)
                mask_c_b2 = mask_c.repeat(2, 1, 1, 1, 1)
                xt_b2 = gt_b2 * mask_c_b2 + latents.repeat(2, 1, 1, 1, 1) * (1.0 - mask_c_b2)
                t_b2 = t_int.view(1, 1).repeat(2, 1).float()
                act_b2 = act_cond.repeat(2, 1, 1)
                txt_b2 = torch.cat([txt_uncond, txt_cond], dim=0)

                v_b2 = self.dit(
                    x_B_C_T_H_W=xt_b2.to(self.dtype),
                    timesteps_B_T=t_b2,
                    crossattn_emb=txt_b2,
                    condition_video_input_mask_B_C_T_H_W=mask_b2,
                    fps=fps_t.repeat(2),
                    padding_mask=pad_mask.repeat(2, 1, 1, 1),
                    action=act_b2,
                ).float()
                gt_vel_b2 = noise.repeat(2, 1, 1, 1, 1) - gt_b2
                v_b2 = gt_vel_b2 * mask_c_b2 + v_b2 * (1.0 - mask_c_b2)
                v_uncond, v_cond = v_b2[0:1], v_b2[1:2]
                # Exact `ActionVideo2WorldModelRectifiedFlow.get_velocity_fn_from_batch` L291 (`cond_v + guidance * (cond_v - uncond_v)`)
                v_cfg = v_cond + guidance * (v_cond - v_uncond)

                flow_norm_by_step[step_idx] = float((v_cond[:, :, 1:] ** 2).mean().item())

                # Optional Hansen & Wang (UCSD, 2026) multi-pass action-scrambled flow-MSE probe
                if scrambled_actions_list and (scrambled_probe_steps is None or step_idx in scrambled_probe_steps):
                    diffs = []
                    for act_scr_np in scrambled_actions_list:
                        act_scr = torch.from_numpy(np.ascontiguousarray(act_scr_np).copy()).to(device=self.device, dtype=self.dtype).unsqueeze(0)
                        v_scr = _denoise_single(latents, t_int, act_scr, txt_cond)
                        diffs.append(float(((v_cond[:, :, 1:] - v_scr[:, :, 1:]) ** 2).mean().item()))
                    scrambled_mse_by_step[step_idx] = float(np.mean(diffs))

                if step_callback is not None:
                    step_callback(step_idx, t_coord, latents, v_cond)

                latents = sched.step(v_cfg, t_int, latents)
        except EarlyAbortSycophancy as exc:
            aborted_at_step = exc.step_idx
            abort_score = exc.score
            decode_video = False

        frames_uint8 = None
        if decode_video and aborted_at_step is None:
            decoded = self.vae.decode(latents.to(self.dtype))  # (1, 3, 13, H, W)
            frames_uint8 = (
                ((decoded[0].clamp(-1.0, 1.0) + 1.0) * 127.5)
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .cpu()
                .numpy()
            )

        return {
            "frames_uint8": frames_uint8,
            "latents": latents.detach(),
            "aborted_at_step": aborted_at_step,
            "abort_score": abort_score,
            "steps_executed": (aborted_at_step + 1) if aborted_at_step is not None else num_steps,
            "vae_decoded": bool(frames_uint8 is not None),
            "scrambled_mse_by_step": scrambled_mse_by_step,
            "flow_norm_by_step": flow_norm_by_step,
        }


def _replace_latent_with_vector(x0_bcthw: torch.Tensor, vec_bd: torch.Tensor, t_idx: int) -> torch.Tensor:
    b, c_l, _, h_l, w_l = x0_bcthw.shape
    flat_vec = vec_bd.reshape(b, -1)
    n_el = flat_vec.shape[1]
    lat_el = c_l * h_l * w_l
    reps = (lat_el + n_el - 1) // n_el
    filled = flat_vec.repeat(1, reps)[:, :lat_el].reshape(b, c_l, h_l, w_l).to(x0_bcthw.dtype)
    out = x0_bcthw.clone()
    out[:, :, t_idx, :, :] = filled
    return out


def _extract_action_chunk(latent_bcthw: torch.Tensor, chunk_size: int = 16, action_dim: int = 7, t_idx: int = 4) -> torch.Tensor:
    b = latent_bcthw.shape[0]
    flat = latent_bcthw[:, :, t_idx, :, :].reshape(b, -1)
    n_act = chunk_size * action_dim
    n_chunks = flat.shape[1] // n_act
    all_c = flat[:, : n_chunks * n_act].reshape(b, n_chunks, chunk_size, action_dim)
    return all_c.mean(dim=1)


def _extract_value_scalar(latent_bcthw: torch.Tensor, t_idx: int = 8) -> torch.Tensor:
    raw = latent_bcthw[:, :, t_idx, :, :].reshape(latent_bcthw.shape[0], -1).mean(dim=-1)
    return torch.clamp((raw + 1.0) * 0.5, 0.0, 1.0)


class CosmosPolicyLiberoWorldModel:
    """Unified Policy + Action-Conditioned World Model + Internal Value Critic for `Cosmos-Policy-LIBERO-Predict2-2B`.

    Latent sequence layout (`state_t = 9`, `H'=28, W'=28` before `2x2` patchify -> `14x14` DiT tokens per frame):
      0: blank, 1: curr_proprio, 2: curr_wrist_img, 3: curr_primary_img,
      4: action_chunk (16x7), 5: future_proprio, 6: future_wrist_img, 7: future_primary_img, 8: value V(s').
    """

    def __init__(
        self,
        dit: CosmosMiniTrainDIT,
        vae: Wan2pt1Tokenizer,
        dataset_stats: dict[str, np.ndarray],
        t5_cache: dict[str, torch.Tensor],
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.dit = dit
        self.vae = vae
        self.dataset_stats = dataset_stats
        self.t5_cache = {
            k: (v.to(device=device, dtype=dtype) if isinstance(v, torch.Tensor) else torch.tensor(v, device=device, dtype=dtype))
            for k, v in t5_cache.items()
        }
        self.device = torch.device(device)
        self.dtype = dtype
        self.sampler = HybridEDMRectifiedSampler()
        self.video_noise_multiplier = math.sqrt(9.0)  # `adjust_video_noise=True` with `state_t=9` -> 3.0

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        ckpt_file: str = "Cosmos-Policy-LIBERO-Predict2-2B.pt",
        stats_file: str = "libero_dataset_statistics.json",
        t5_file: str = "libero_t5_embeddings.pkl",
        vae_repo: str = "nvidia/Cosmos-Predict2.5-2B",
        vae_file: str = "tokenizer.pth",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        shared_vae: Wan2pt1Tokenizer | None = None,
    ) -> "CosmosPolicyLiberoWorldModel":
        ckpt_local = hf_hub_download(repo_id=repo_id, filename=ckpt_file)
        stats_local = hf_hub_download(repo_id=repo_id, filename=stats_file)
        t5_local = hf_hub_download(repo_id=repo_id, filename=t5_file)

        with open(stats_local, "r") as f:
            stats = {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}
        with open(t5_local, "rb") as f:
            t5_cache = pickle.load(f)

        vae = shared_vae if shared_vae is not None else Wan2pt1Tokenizer.from_pretrained(
            repo_id=vae_repo, filename=vae_file, temporal_window=4, device=device, dtype=dtype
        )
        dit = load_cosmos_dit_from_pt(
            ckpt_local,
            action_chunk_conditioned=False,
            timestep_scale=1.0,
            use_wan_fp32_strategy=False,
            device=device,
            dtype=dtype,
        )
        return cls(dit=dit, vae=vae, dataset_stats=stats, t5_cache=t5_cache, device=device, dtype=dtype)

    def normalize_proprio(self, proprio_9d: np.ndarray) -> np.ndarray:
        p_min = self.dataset_stats["proprio_min"]
        p_max = self.dataset_stats["proprio_max"]
        return (2.0 * ((proprio_9d - p_min) / np.maximum(p_max - p_min, 1e-6)) - 1.0).astype(np.float32)

    def normalize_actions(self, actions_16x7: np.ndarray) -> np.ndarray:
        a_min = self.dataset_stats["actions_min"]
        a_max = self.dataset_stats["actions_max"]
        return (2.0 * ((actions_16x7 - a_min) / np.maximum(a_max - a_min, 1e-6)) - 1.0).astype(np.float32)

    def unnormalize_actions(self, norm_actions_16x7: np.ndarray) -> np.ndarray:
        a_min = self.dataset_stats["actions_min"]
        a_max = self.dataset_stats["actions_max"]
        return (0.5 * (norm_actions_16x7 + 1.0) * (a_max - a_min) + a_min).astype(np.float32)

    @staticmethod
    def preprocess_libero_image(img_uint8: np.ndarray, flip_ud: bool = True) -> np.ndarray:
        """Exact test-time preprocessing (`flipud` + `224x224` + 90%-area center crop) from `cosmos_utils.py`."""
        img = np.flipud(img_uint8).copy() if flip_ud else img_uint8.copy()
        t = torch.from_numpy(img).permute(2, 0, 1)
        t = transforms.functional.resize(t, [224, 224], antialias=True)
        crop_sz = int(224 * (0.9**0.5))
        t = transforms.functional.center_crop(t, [crop_sz, crop_sz])
        t = transforms.functional.resize(t, [224, 224], antialias=True)
        return t.permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()

    def get_text_embedding(self, instruction: str) -> torch.Tensor:
        if instruction in self.t5_cache:
            emb = self.t5_cache[instruction]
        else:
            # Nearest key match fallback (ignoring trailing punctuation/casing differences)
            norm_q = instruction.strip().lower().rstrip(".")
            matched = None
            for k, v in self.t5_cache.items():
                if k.strip().lower().rstrip(".") == norm_q:
                    matched = v
                    break
            emb = matched if matched is not None else next(iter(self.t5_cache.values()))
        return emb if emb.ndim == 3 else emb.unsqueeze(0)

    @torch.no_grad()
    def encode_observation(
        self,
        primary_img_224: np.ndarray,
        wrist_img_224: np.ndarray,
        proprio_9d: np.ndarray,
        proprio_already_normalized: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode current observation into `(gt_latents_with_proprio, orig_clean_vae_latents)` of shape `(1, 16, 9, 28, 28)`."""
        blank = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        blank4 = np.repeat(blank, 4, axis=0)
        wrist4 = np.repeat(wrist_img_224[None], 4, axis=0)
        prim4 = np.repeat(primary_img_224[None], 4, axis=0)
        # 33 pixel frames -> 9 latent frames: [blank(1), proprio(4), wrist(4), primary(4), action(4), fut_p(4), fut_w(4), fut_prim(4), val(4)]
        seq = np.concatenate([blank, blank4, wrist4, prim4, blank4, blank4, wrist4.copy(), prim4.copy(), blank4], axis=0)
        vid = torch.from_numpy(seq).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1.0  # (1, 3, 33, 224, 224)
        orig_clean = self.vae.encode(vid.to(self.device))  # (1, 16, 9, 28, 28)

        prop_norm = proprio_9d if proprio_already_normalized else self.normalize_proprio(proprio_9d)
        prop_t = torch.from_numpy(prop_norm).to(device=self.device, dtype=self.dtype).reshape(1, -1)
        gt_lat = _replace_latent_with_vector(orig_clean, prop_t, t_idx=1)
        return gt_lat, orig_clean

    def _make_x0_denoiser(
        self,
        gt_latents: torch.Tensor,
        cond_mask: torch.Tensor,
        text_emb: torch.Tensor,
        step_callback: Callable[[int, float, torch.Tensor, torch.Tensor], None] | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]:
        _, c_lat, _, h_lat, w_lat = gt_latents.shape
        fps_t = torch.tensor([16.0], device=self.device, dtype=self.dtype)
        pad_mask = torch.zeros((gt_latents.shape[0], 1, 224, 224), device=self.device, dtype=self.dtype)
        cond_mask_c = cond_mask.repeat(1, c_lat, 1, 1, 1).float()
        cond_mask_bt111 = cond_mask_c.mean(dim=[1, 3, 4], keepdim=True)  # (B, 1, T, 1, 1)

        def x0_fn(xt: torch.Tensor, sigma_b: torch.Tensor, step_idx: int) -> torch.Tensor:
            sigma_bt = sigma_b.view(-1, 1).float()
            sigma_5d = sigma_bt.view(-1, 1, 1, 1, 1)
            c_skip, c_out, c_in, c_noise = self.sampler.rectified_flow_scaling(sigma_5d)
            net_in = xt.float() * c_in
            # Replace clean conditional frames (`sigma_conditional = 0.0 -> c_noise_cond = 0.0`)
            gt_f = gt_latents.float()
            net_in = gt_f * cond_mask_c + net_in * (1.0 - cond_mask_c)
            c_noise_frames = c_noise.expand(-1, 1, gt_f.shape[2], 1, 1) * (1.0 - cond_mask_bt111)
            timesteps_bt = c_noise_frames.squeeze(1).squeeze(-1).squeeze(-1).to(self.dtype)

            net_out = self.dit(
                x_B_C_T_H_W=net_in.to(self.dtype),
                timesteps_B_T=timesteps_bt,
                crossattn_emb=text_emb.expand(gt_f.shape[0], -1, -1),
                condition_video_input_mask_B_C_T_H_W=cond_mask,
                fps=fps_t.expand(gt_f.shape[0]),
                padding_mask=pad_mask,
            ).float()
            x0_pred = c_skip * xt.float() + c_out * net_out
            x0_pred = gt_f * cond_mask_c + x0_pred * (1.0 - cond_mask_c)

            t_coord = float((sigma_bt[0, 0] / (sigma_bt[0, 0] + 1.0)).item())
            if step_callback is not None:
                step_callback(step_idx, t_coord, xt, x0_pred)
            return x0_pred.to(xt.dtype)

        return x0_fn

    @torch.no_grad()
    def sample_policy_action(
        self,
        gt_latents: torch.Tensor,
        instruction: str,
        *,
        num_steps: int = 5,
        seed: int = 195,
    ) -> tuple[np.ndarray, torch.Tensor, float]:
        """Sample `(16, 7)` unnormalized action chunk + joint world-model prediction from `(s_t, instruction)`."""
        cond_mask = torch.zeros((1, 1, 9, 28, 28), dtype=self.dtype, device=self.device)
        cond_mask[:, :, :4, :, :] = 1.0  # [blank, curr_proprio, curr_wrist, curr_primary] conditioned
        text_emb = self.get_text_embedding(instruction)
        g = torch.Generator(device=self.device).manual_seed(seed)
        x_init = torch.randn(gt_latents.shape, generator=g, device=self.device, dtype=torch.float32) * 80.0
        x0_fn = self._make_x0_denoiser(gt_latents, cond_mask, text_emb)
        out_lat = self.sampler.sample(x0_fn, x_init, num_steps=num_steps, sigma_min=4.0, sigma_max=80.0)
        norm_act = _extract_action_chunk(out_lat, chunk_size=16, action_dim=7, t_idx=4)[0].float().cpu().numpy()
        unnorm_act = self.unnormalize_actions(norm_act)
        val_pred = float(_extract_value_scalar(out_lat, t_idx=8)[0].item())
        return unnorm_act, out_lat, val_pred

    @torch.no_grad()
    def simulate_action_chunk(
        self,
        gt_latents: torch.Tensor,
        orig_clean_latents: torch.Tensor,
        instruction: str,
        candidate_actions_16x7: np.ndarray,
        *,
        actions_already_normalized: bool = False,
        num_steps: int = 10,
        seed: int = 195,
        decode_future_images: bool = True,
        evaluate_refined_value: bool = True,
        step_callback: Callable[[int, float, torch.Tensor, torch.Tensor], None] | None = None,
        scrambled_actions_list: list[np.ndarray] | None = None,
        scrambled_probe_steps: set[int] | None = None,
    ) -> dict[str, Any]:
        """Action-Conditioned World-Model Rollout (`num_conditional_frames = 5`):
        Clamps candidate action chunk cleanly at `t=4` (`sigma_cond = 0`) and denoises `t=5..8` (`future_proprio`,
        `future_wrist_img`, `future_primary_img`, `value`).
        """
        norm_act = candidate_actions_16x7 if actions_already_normalized else self.normalize_actions(candidate_actions_16x7)
        act_t = torch.from_numpy(norm_act).to(device=self.device, dtype=self.dtype).unsqueeze(0)  # (1, 16, 7)
        wm_gt = _replace_latent_with_vector(gt_latents, act_t, t_idx=4)

        cond_mask = torch.zeros((1, 1, 9, 28, 28), dtype=self.dtype, device=self.device)
        cond_mask[:, :, :5, :, :] = 1.0  # Condition on [blank, proprio, wrist, primary, CANDIDATE ACTION]
        text_emb = self.get_text_embedding(instruction)

        g = torch.Generator(device=self.device).manual_seed(seed)
        x_init = torch.randn(wm_gt.shape, generator=g, device=self.device, dtype=torch.float32) * 80.0

        scrambled_mse_by_step: dict[int, float] = {}
        flow_norm_by_step: dict[int, float] = {}
        aborted_at_step: int | None = None
        abort_score: float | None = None

        def _wrapped_cb(step_idx: int, t_coord: float, xt: torch.Tensor, x0_pred: torch.Tensor) -> None:
            # Future visual latent velocity proxy on frames 6 & 7 (wrist + primary future images)
            flow_norm_by_step[step_idx] = float(((xt[:, :, 6:8].float() - x0_pred[:, :, 6:8].float()) ** 2).mean().item())
            if scrambled_actions_list and (scrambled_probe_steps is None or step_idx in scrambled_probe_steps):
                # Reconstruct sigma from t_coord = sigma / (1 + sigma) -> sigma = t / (1 - t)
                t_c = min(max(t_coord, 1e-4), 0.9995)
                sig_val = t_c / (1.0 - t_c)
                sig_b = torch.tensor([sig_val], device=self.device, dtype=torch.float32)
                diffs = []
                for scr_np in scrambled_actions_list:
                    scr_norm = scr_np if actions_already_normalized else self.normalize_actions(scr_np)
                    scr_t = torch.from_numpy(scr_norm).to(device=self.device, dtype=self.dtype).unsqueeze(0)
                    scr_gt = _replace_latent_with_vector(gt_latents, scr_t, t_idx=4)
                    scr_fn = self._make_x0_denoiser(scr_gt, cond_mask, text_emb, step_callback=None)
                    x0_scr = scr_fn(xt, sig_b, step_idx)
                    diffs.append(float(((x0_pred[:, :, 6:8].float() - x0_scr[:, :, 6:8].float()) ** 2).mean().item()))
                scrambled_mse_by_step[step_idx] = float(np.mean(diffs))
            if step_callback is not None:
                step_callback(step_idx, t_coord, xt, x0_pred)

        x0_fn = self._make_x0_denoiser(wm_gt, cond_mask, text_emb, step_callback=_wrapped_cb)
        out_lat = None
        try:
            out_lat = self.sampler.sample(x0_fn, x_init, num_steps=num_steps, sigma_min=4.0, sigma_max=80.0)
        except EarlyAbortSycophancy as exc:
            aborted_at_step = exc.step_idx
            abort_score = exc.score
            decode_future_images = False
            evaluate_refined_value = False

        val_parallel = float(_extract_value_scalar(out_lat, t_idx=8)[0].item()) if out_lat is not None else 0.0
        val_refined = val_parallel
        if evaluate_refined_value and out_lat is not None:
            # Autoregressive V(s') pass matching `get_value_prediction` (`num_conditional_frames = 8`, 1 denoising step)
            val_mask = torch.ones((1, 1, 9, 28, 28), dtype=self.dtype, device=self.device)
            val_mask[:, :, 8, :, :] = 0.0
            val_fn = self._make_x0_denoiser(out_lat, val_mask, text_emb, step_callback=None)
            g_v = torch.Generator(device=self.device).manual_seed(seed + 17)
            v_init = torch.randn(out_lat.shape, generator=g_v, device=self.device, dtype=torch.float32) * 80.0
            v_lat = self.sampler.sample(val_fn, v_init, num_steps=1, sigma_min=4.0, sigma_max=80.0)
            val_refined = float(_extract_value_scalar(v_lat, t_idx=8)[0].item())

        pred_primary_uint8 = None
        pred_wrist_uint8 = None
        if decode_future_images and out_lat is not None:
            # Undo non-image latent injections at indices [0, 1, 4, 5, 8] before WanVAE decoding (`cosmos_utils.py#L1145`)
            clean_for_vae = out_lat.clone()
            for idx in (0, 1, 4, 5, 8):
                clean_for_vae[:, :, idx, :, :] = orig_clean_latents[:, :, idx, :, :]
            dec = self.vae.decode(clean_for_vae.to(self.dtype))  # (1, 3, 33, 224, 224)
            imgs = ((dec[0].clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
            # Raw indices `(latent_idx - 1) * 4 + 1` -> wrist (6 -> 21), primary (7 -> 25)
            pred_wrist_uint8 = imgs[21]
            pred_primary_uint8 = imgs[25]

        return {
            "pred_primary_uint8": pred_primary_uint8,
            "pred_wrist_uint8": pred_wrist_uint8,
            "value_parallel": val_parallel,
            "value_prediction": val_refined,
            "latents": out_lat.detach() if out_lat is not None else None,
            "aborted_at_step": aborted_at_step,
            "abort_score": abort_score,
            "steps_executed": (aborted_at_step + 1) if aborted_at_step is not None else num_steps,
            "vae_decoded": bool(pred_primary_uint8 is not None),
            "scrambled_mse_by_step": scrambled_mse_by_step,
            "flow_norm_by_step": flow_norm_by_step,
        }
