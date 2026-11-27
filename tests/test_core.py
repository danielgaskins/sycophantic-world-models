"""Unit tests for pure-PyTorch Cosmos DiT geometry, FlowUniPC / Hybrid-EDM schedulers, and LatchGate SAE."""

from __future__ import annotations

import numpy as np
import torch

from sycophantic_world_models.cosmos_dit import CosmosMiniTrainDIT, apply_rotary_pos_emb_bshd
from sycophantic_world_models.flow_schedulers import (
    EarlyAbortSycophancy,
    FlowUniPCScheduler,
    HybridEDMRectifiedSampler,
)
from sycophantic_world_models.jumprelu_sae import (
    EmbodiedJumpReLUSAE,
    attribute_anchor_vs_sycophancy_latents,
    train_embodied_jumprelu_sae,
)
from sycophantic_world_models.world_model_hooks import LatchGateFirewall, LatchGateTelemetry


def test_cosmos_dit_shapes_both_modes() -> None:
    # Small 2-block synthetic replica verifying both LIBERO (`MinimalV1LVGDiT`) and Bridge (`ActionChunkConditioned`) forward passes
    dit_lib = CosmosMiniTrainDIT(
        model_channels=128,
        num_blocks=2,
        num_heads=4,
        adaln_lora_dim=32,
        crossattn_emb_channels=64,
        action_chunk_conditioned=False,
    )
    x = torch.randn(1, 16, 9, 8, 8)
    mask = torch.zeros(1, 1, 9, 8, 8)
    mask[:, :, :5] = 1.0
    t_bt = torch.full((1, 9), 0.85)
    ctx = torch.randn(1, 16, 64)
    out = dit_lib(x, t_bt, ctx, mask)
    assert out.shape == x.shape

    dit_act = CosmosMiniTrainDIT(
        model_channels=128,
        num_blocks=2,
        num_heads=4,
        adaln_lora_dim=32,
        crossattn_emb_channels=64,
        use_crossattn_projection=True,
        crossattn_proj_in_channels=96,
        timestep_scale=0.001,
        action_chunk_conditioned=True,
        action_dim=7,
        temporal_compression_ratio=4,
    )
    x_b = torch.randn(2, 16, 4, 8, 10)
    mask_b = torch.zeros(2, 1, 4, 8, 10)
    mask_b[1:, :, :1] = 1.0
    act = torch.randn(2, 12, 7)
    out_b = dit_act(x_b, torch.tensor([[850.0], [850.0]]), torch.randn(2, 16, 96), mask_b, action=act)
    assert out_b.shape == x_b.shape


def test_rope_norm_preservation() -> None:
    q = torch.randn(2, 16, 4, 32)
    freqs = torch.randn(16, 1, 1, 16).repeat(1, 1, 1, 2)
    q_rot = apply_rotary_pos_emb_bshd(q, freqs)
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-4)


def test_flow_unipc_and_hybrid_edm_schedulers() -> None:
    sched = FlowUniPCScheduler(num_train_timesteps=1000, solver_order=2)
    sched.set_timesteps(10, device="cpu", shift=5.0)
    x = torch.randn(1, 4, 2, 4, 4)
    for t_i in sched.timesteps:
        v = x * 0.5
        x = sched.step(v, t_i, x)
    assert torch.isfinite(x).all()

    sampler = HybridEDMRectifiedSampler()
    x_init = torch.randn(1, 4, 3, 4, 4) * 80.0
    out = sampler.sample(lambda xt, _sig, _st: xt * 0.1, x_init, num_steps=5, sigma_min=4.0, sigma_max=80.0)
    assert out.shape == x_init.shape and torch.isfinite(out).all()


def test_jumprelu_sae_and_latchgate_early_abort() -> None:
    torch.manual_seed(0)
    true_dict = torch.nn.functional.normalize(torch.randn(128, 64), dim=-1)
    codes = (torch.rand(1024, 128) < 0.04).float() * (0.6 + torch.rand(1024, 128))
    acts = codes @ true_dict + 0.08 * torch.randn(1024, 64)
    bins = torch.randint(0, 3, (1024,))
    sae, stats = train_embodied_jumprelu_sae(
        token_acts=acts,
        token_bins=bins,
        t_bins=(0.9, 0.7, 0.4),
        d_in=64,
        d_sae=256,
        epochs=8,
        batch_size=128,
        device="cpu",
    )
    assert stats["live_dictionary_fraction"] > 0.2
    assert stats["mean_l0"] < 32.0, f"Expected sparse mean_l0 < 32 on d_sae=256, got {stats['mean_l0']}"

    f_anc = torch.rand(12, 256) * 0.2
    f_fth = f_anc + 0.05 * torch.rand(12, 256)
    f_syc = f_anc.clone()
    f_syc[:, :8] += 2.5
    attr = attribute_anchor_vs_sycophancy_latents(
        f_anchor=f_anc,
        f_faithful=f_fth,
        f_sycophantic=f_syc,
        f_anchor_syc=f_anc,
        top_k_anchor=16,
        top_k_sycophancy=8,
    )
    assert len(set(attr.sycophancy_latent_ids) & set(range(8))) >= 4

    dit = CosmosMiniTrainDIT(
        model_channels=64, num_blocks=3, num_heads=4, adaln_lora_dim=16, crossattn_emb_channels=32
    )
    fw = LatchGateFirewall(
        sae=sae,
        sycophancy_latent_ids=attr.sycophancy_latent_ids,
        static_anchor_latent_ids=attr.anchor_latent_ids,
        primary_layer=1,
        top_k_instance_anchor=16,
        anchor_frame_indices=(0,),
        future_frame_indices=(1, 2),
    )
    telem = LatchGateTelemetry()
    aborted = False
    try:
        with fw.attach_online_gate(dit, telem, abort_step=0, threshold_tau=-1.0, eval_steps={0}) as cb:
            x = torch.randn(1, 16, 3, 4, 4)
            m = torch.zeros(1, 1, 3, 4, 4)
            m[:, :, :1] = 1.0
            out = dit(x, torch.full((1, 3), 0.7), torch.randn(1, 8, 32), m)
            cb(0, 0.7, x, out)
    except EarlyAbortSycophancy:
        aborted = True
    assert aborted and telem.aborted
