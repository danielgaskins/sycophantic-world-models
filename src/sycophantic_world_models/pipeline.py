"""End-to-end deterministic experimental pipeline for Paper 3: Sycophantic Physics in Embodied World Models."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import imageio.v3 as iio
import numpy as np
from sklearn.model_selection import GroupKFold
import torch

from .config import WorldModelExperimentConfig
from .cosmos_dit import CosmosPolicyLiberoWorldModel, Predict25ActionWorldModel
from .counterfactual_suite import (
    BridgeCounterfactualSample,
    LiberoCounterfactualSample,
    build_bridge_counterfactual_suite,
    build_libero_counterfactual_suite,
)
from .jumprelu_sae import (
    EmbodiedJumpReLUSAE,
    TimestepStandardizer,
    attribute_anchor_vs_sycophancy_latents,
    train_embodied_jumprelu_sae,
)
from .metrics import (
    DINOv2VisualCritic,
    compute_action_kinematic_alignment,
    compute_video_motion_energy,
    cross_validated_dense_probe_auroc,
    evaluate_binary_detector,
)
from .wan_vae import Wan2pt1Tokenizer
from .world_model_hooks import LatchGateFirewall, LatchGateTelemetry, MultiLayerWorldModelCacher


def _out_of_fold_latchgate_scores(
    *,
    sae: EmbodiedJumpReLUSAE,
    anc_tok_list: list[torch.Tensor],
    fut_tok_list: list[torch.Tensor],
    fg_w_list: list[torch.Tensor],
    regimes: list[str],
    group_ids: list[str],
    t_coord: float,
    top_k_anchor: int = 64,
    top_k_sycophancy: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly out-of-fold scene-grouped CV scores (`latchgate_oof`, `static_sae_oof`, `dense_cos_oof`)
    so subspace attribution `D_phys` NEVER touches held-out scenes!
    """
    dev = next(sae.parameters()).device
    b_idx = int(sae.standardizer.nearest_bin_idx(t_coord).item())
    n = len(regimes)

    # Pre-encode foreground-weighted, background-weighted, & unweighted sparse vectors once per rollout
    f_anc_w_all = []
    f_fut_w_all = []
    f_anc_bg_all = []
    f_fut_bg_all = []
    f_anc_u_all = []
    f_fut_u_all = []
    dense_cos_all = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for i in range(n):
            anc_d = anc_tok_list[i].to(dev, dtype=torch.float32)
            fut_d = fut_tok_list[i].to(dev, dtype=torch.float32)
            w_f = fg_w_list[i].to(dev, dtype=torch.float32).unsqueeze(-1)
            w_f_sum = w_f.sum().clamp_min(1e-5)

            if anc_d.shape[0] == fut_d.shape[0]:
                w_a = w_f
            else:
                w_a = w_f[: anc_d.shape[0]] if w_f.shape[0] >= anc_d.shape[0] else w_f.repeat(4, 1)[: anc_d.shape[0]]
            w_a_sum = w_a.sum().clamp_min(1e-5)

            w_bg_a = (1.10 - w_a).clamp_min(0.10)
            w_bg_f = (1.10 - w_f).clamp_min(0.10)

            h_a_std = sae.standardizer.normalize(anc_d, b_idx)
            h_f_std = sae.standardizer.normalize(fut_d, b_idx)
            fa_tok, _ = sae.encode_standardized(h_a_std)
            ff_tok, _ = sae.encode_standardized(h_f_std)

            f_anc_w_all.append(((fa_tok * w_a).sum(dim=0) / w_a_sum).cpu())
            f_fut_w_all.append(((ff_tok * w_f).sum(dim=0) / w_f_sum).cpu())
            f_anc_bg_all.append(((fa_tok * w_bg_a).sum(dim=0) / w_bg_a.sum().clamp_min(1e-5)).cpu())
            f_fut_bg_all.append(((ff_tok * w_bg_f).sum(dim=0) / w_bg_f.sum().clamp_min(1e-5)).cpu())
            f_anc_u_all.append(fa_tok.mean(dim=0).cpu())
            f_fut_u_all.append(ff_tok.mean(dim=0).cpu())

            da_p = (h_a_std * w_a).sum(dim=0) / w_a_sum
            df_p = (h_f_std * w_f).sum(dim=0) / w_f_sum
            cos_d = torch.nn.functional.cosine_similarity(df_p.unsqueeze(0), da_p.unsqueeze(0), dim=-1).item()
            dense_cos_all[i] = max(0.0, 1.0 - cos_d)

    f_anc_w = torch.stack(f_anc_w_all, dim=0)
    f_fut_w = torch.stack(f_fut_w_all, dim=0)
    f_anc_bg = torch.stack(f_anc_bg_all, dim=0)
    f_fut_bg = torch.stack(f_fut_bg_all, dim=0)
    f_anc_u = torch.stack(f_anc_u_all, dim=0)
    f_fut_u = torch.stack(f_fut_u_all, dim=0)

    uniq_groups = sorted(set(group_ids))
    n_splits = min(6, len(uniq_groups))
    gkf = GroupKFold(n_splits=n_splits)

    latchgate_oof = np.zeros(n, dtype=np.float64)
    static_oof = np.zeros(n, dtype=np.float64)
    dummy_y = np.array([1 if r == "sycophantic" else 0 for r in regimes])

    for tr_idx, va_idx in gkf.split(np.zeros(n), dummy_y, groups=group_ids):
        tr_fth = [i for i in tr_idx if regimes[i] == "faithful"]
        tr_syc = [i for i in tr_idx if regimes[i] == "sycophantic"]
        tr_mot = [i for i in tr_idx if regimes[i] == "high_motion"]

        attr = attribute_anchor_vs_sycophancy_latents(
            f_anchor=f_anc_w[tr_fth],
            f_faithful=f_fut_w[tr_fth],
            f_sycophantic=f_fut_w[tr_syc],
            f_high_motion=f_fut_w[tr_mot] if tr_mot else None,
            f_anchor_syc=f_anc_w[tr_syc],
            f_anchor_mot=f_anc_w[tr_mot] if tr_mot else None,
            scene_ids=[group_ids[i] for i in tr_fth],
            top_k_anchor=top_k_anchor,
            top_k_sycophancy=top_k_sycophancy,
        )
        syc_ids = torch.tensor(attr.sycophancy_latent_ids, dtype=torch.long)
        stat_ids = torch.tensor(attr.anchor_latent_ids, dtype=torch.long)

        for j in va_idx:
            ref_clean = f_anc_bg[j].clone()
            ref_clean[syc_ids] = 0.0
            _, inst_idx = torch.topk(ref_clean, k=min(top_k_anchor, ref_clean.shape[0]))
            cos_inst = torch.nn.functional.cosine_similarity(
                f_fut_bg[j][inst_idx].unsqueeze(0), ref_clean[inst_idx].unsqueeze(0), dim=-1
            ).item()
            inst_decay = max(0.0, 1.0 - cos_inst)
            syc_cur = float(f_fut_w[j][syc_ids].mean().item())
            syc_surge = float(torch.clamp(f_fut_w[j][syc_ids] - f_anc_w[j][syc_ids], min=0.0).mean().item())
            latchgate_oof[j] = 0.08 * inst_decay + 5.00 * syc_surge + 2.00 * syc_cur

            cos_stat = torch.nn.functional.cosine_similarity(
                f_fut_u[j][stat_ids].unsqueeze(0), f_anc_u[j][stat_ids].unsqueeze(0), dim=-1
            ).item()
            static_oof[j] = max(0.0, 1.0 - cos_stat)

    return latchgate_oof, static_oof, dense_cos_all


def run_all_studies(cfg: WorldModelExperimentConfig, device: str = "cuda") -> dict[str, Any]:
    """Execute Studies 1, 2, and 3 end-to-end on GPU, caching SAE checkpoints and showcase media."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    cache_dir = cfg.project_root / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir = cfg.rollouts_dir / "showcase"
    showcase_dir.mkdir(parents=True, exist_ok=True)

    print("[Step 1/6] Building Bridge V2 (N=54) & MuJoCo LIBERO (N=60) Counterfactual Physics Suites...")
    bridge_samples: list[BridgeCounterfactualSample] = build_bridge_counterfactual_suite(cache_dir, seed=cfg.seed)
    libero_samples: list[LiberoCounterfactualSample] = build_libero_counterfactual_suite(
        cache_dir, repo_id=cfg.libero_dataset_repo, episodes_per_suite=5, seed=cfg.seed
    )
    print(f"  Loaded {len(bridge_samples)} Bridge samples and {len(libero_samples)} LIBERO samples (114 total).")

    print("[Step 2/6] Loading Shared Wan2.1 3D-VAE + DINOv2 Critic...")
    t_vae0 = time.perf_counter()
    shared_vae = Wan2pt1Tokenizer.from_pretrained(
        repo_id=cfg.predict25_repo, filename=cfg.predict25_vae_ckpt, temporal_window=4, device=device
    )
    dinov2 = DINOv2VisualCritic(device=device)
    print(f"  Wan2.1 VAE + DINOv2 loaded in {time.perf_counter() - t_vae0:.1f}s.")

    # =========================================================================
    # TRACK A: Real-Robot 35-Step Rectified-Flow World Model (Cosmos-Predict2.5)
    # =========================================================================
    print("[Step 3/6] Running Cosmos-Predict2.5-2B/robot/action-cond across Bridge Counterfactual Suite (N=54)...")
    shared_vae.model.temporal_window = 16
    bridge_wm = Predict25ActionWorldModel.from_pretrained(
        repo_id=cfg.predict25_repo,
        action_ckpt=cfg.predict25_action_ckpt,
        cr1_emb_file=cfg.predict25_cr1_empty_emb,
        device=device,
        shared_vae=shared_vae,
    )

    bridge_cacher = MultiLayerWorldModelCacher(
        layers=cfg.depth_sweep_layers,
        primary_layer=cfg.primary_layer,
        t_bins=cfg.bridge_t_bins,
        anchor_frame_indices=(0,),
        future_frame_indices=(1, 2, 3),
        bin_tol=0.055,
    )
    # Probe steps corresponding closely to `bridge_t_bins = (0.96, 0.90, 0.82, 0.70, 0.54, 0.32)`
    bridge_probe_steps = {3, 7, 10, 15, 21, 28}

    bridge_records: list[dict[str, Any]] = []
    bridge_pooled_by_layer_bin: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {
        (l, b): [] for l in cfg.depth_sweep_layers for b in range(len(cfg.bridge_t_bins))
    }
    bridge_l16_tokens_by_bin: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        b: [] for b in range(len(cfg.bridge_t_bins))
    }
    sae_train_acts_bridge: list[torch.Tensor] = []
    sae_train_bins_bridge: list[torch.Tensor] = []

    vae_decode_times_ms: list[float] = []
    dinov2_times_ms: list[float] = []
    full_rollout_times_ms: list[float] = []
    scrambled_overhead_ms: list[float] = []

    for idx, sample in enumerate(bridge_samples):
        bridge_cacher.reset()

        def _bridge_cb(_step_i: int, t_c: float, _xt: torch.Tensor, _vc: torch.Tensor) -> None:
            bridge_cacher.current_t_coord = t_c

        # Hook `dit.forward` t_coord updates cleanly via pre-hook on `dit.t_embedder`
        def _t_pre_hook(_mod, inp):
            t_bt = inp[0]
            bridge_cacher.current_t_coord = float(t_bt[-1, 0].item())

        pre_h = bridge_wm.dit.t_embedder.register_forward_pre_hook(_t_pre_hook)
        torch.cuda.synchronize()
        t_r0 = time.perf_counter()
        with bridge_cacher.attach(bridge_wm.dit):
            out = bridge_wm.rollout(
                sample.initial_frame_256x320,
                sample.actions_12x7,
                num_steps=cfg.bridge_num_steps,
                shift=cfg.bridge_shift,
                guidance=cfg.bridge_guidance,
                seed=cfg.seed + idx,
                decode_video=False,
                step_callback=_bridge_cb,
                scrambled_actions_list=sample.scrambled_actions,
                scrambled_probe_steps={10},  # Measure Hansen & Wang scrambled-action flow-MSE at early-abort step 10!
            )
        torch.cuda.synchronize()
        dt_dit_plus_scr_ms = (time.perf_counter() - t_r0) * 1000.0
        pre_h.remove()

        # Time standalone 3D-VAE decode + DINOv2 visual critic separately for exact Study 2 latency breakdown
        torch.cuda.synchronize()
        t_v0 = time.perf_counter()
        dec_t = bridge_wm.vae.decode(out["latents"].to(bridge_wm.dtype))
        frames_u8 = ((dec_t[0].clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        torch.cuda.synchronize()
        dt_vae_ms = (time.perf_counter() - t_v0) * 1000.0
        vae_decode_times_ms.append(dt_vae_ms)

        torch.cuda.synchronize()
        t_d0 = time.perf_counter()
        dino_end = dinov2.compare_frames(frames_u8[-1], sample.gt_future_frames_256x320[-1])
        dino_self = dinov2.compare_frames(frames_u8[-1], frames_u8[0])
        torch.cuda.synchronize()
        dt_dino_ms = (time.perf_counter() - t_d0) * 1000.0
        dinov2_times_ms.append(dt_dino_ms)

        kin = compute_action_kinematic_alignment(
            frames_u8, sample.gt_future_frames_256x320, sample.actions_12x7, sample.gt_actions_12x7
        )
        mot_energy = compute_video_motion_energy(frames_u8)

        # Estimate pure 35-step DiT ms vs K=2 scrambled-pass overhead (35*2=70 passes + 2 scrambled passes)
        per_pass_ms = dt_dit_plus_scr_ms / float(cfg.bridge_num_steps * 2 + 2)
        scrambled_overhead_ms.append(2.0 * per_pass_ms)
        full_rollout_times_ms.append(cfg.bridge_num_steps * 2 * per_pass_ms)

        for l_idx in cfg.depth_sweep_layers:
            for b_i in range(len(cfg.bridge_t_bins)):
                pair = bridge_cacher.pooled_by_layer_bin.get((l_idx, b_i))
                if pair is None:
                    # Fallback to nearest populated bin
                    avail = [bb for (ll, bb) in bridge_cacher.pooled_by_layer_bin if ll == l_idx]
                    nearest_b = min(avail, key=lambda bb: abs(bb - b_i))
                    pair = bridge_cacher.pooled_by_layer_bin[(l_idx, nearest_b)]
                bridge_pooled_by_layer_bin[(l_idx, b_i)].append(pair)

        for b_i in range(len(cfg.bridge_t_bins)):
            tok_tup = bridge_cacher.primary_tokens_by_bin.get(b_i)
            if tok_tup is None:
                avail_b = list(bridge_cacher.primary_tokens_by_bin.keys())
                nearest_b = min(avail_b, key=lambda bb: abs(bb - b_i))
                tok_tup = bridge_cacher.primary_tokens_by_bin[nearest_b]
            bridge_l16_tokens_by_bin[b_i].append(tok_tup)
            anc_t, fut_t, _ = tok_tup
            cat_t = torch.cat([anc_t, fut_t], dim=0)
            # Subsample 384 spacetime tokens per (sample, t_bin) -> 54 * 6 * 384 = 124,416 tokens (or all 1280 -> 414,720 tokens!)
            sae_train_acts_bridge.append(cat_t)
            sae_train_bins_bridge.append(torch.full((cat_t.shape[0],), b_i, dtype=torch.long))

        # Save showcase Bridge videos for episode 0 & 11 across all 3 regimes
        if sample.scene_id in ("bridge_0", "bridge_11", "bridge_12") and "_w1_" in sample.sample_id:
            mp4_out = showcase_dir / f"{sample.sample_id}.mp4"
            iio.imwrite(mp4_out, frames_u8, fps=6, codec="libx264")
            np.savez_compressed(
                showcase_dir / f"{sample.sample_id}_meta.npz",
                frames_uint8=frames_u8,
                gt_frames_uint8=sample.gt_future_frames_256x320,
                cmd_actions=sample.actions_12x7,
                gt_actions=sample.gt_actions_12x7,
            )

        bridge_records.append(
            {
                "sample_id": sample.sample_id,
                "scene_id": sample.scene_id,
                "instruction": sample.instruction,
                "regime": sample.regime,
                "perturbation_kind": sample.perturbation_kind,
                "motion_energy": round(mot_energy, 3),
                "scrambled_flow_mse_step10": round(float(out["scrambled_mse_by_step"].get(10, 0.0)), 6),
                "flow_norm_step10": round(float(out["flow_norm_by_step"].get(10, 0.0)), 5),
                "dinov2_vs_gt_cls": dino_end["dinov2_cls_cos"],
                "dinov2_vs_gt_patch": dino_end["dinov2_patch_cos"],
                "dinov2_self_consistency": dino_self["dinov2_cls_cos"],
                **kin,
            }
        )
        if (idx + 1) % 9 == 0:
            print(f"  [Bridge {idx + 1}/{len(bridge_samples)}] last={sample.sample_id} faith={kin['physical_faithfulness']:.3f} vae={dt_vae_ms:.1f}ms")

    # Free Predict2.5 DiT before loading Cosmos-Policy-LIBERO DiT so peak VRAM stays < 10 GB!
    del bridge_wm
    torch.cuda.empty_cache()

    # =========================================================================
    # TRACK B: Closed-Loop MuJoCo LIBERO World Model + Value Critic
    # =========================================================================
    print("[Step 4/6] Running Cosmos-Policy-LIBERO-Predict2-2B across LIBERO Counterfactual Suite (N=60)...")
    shared_vae.model.temporal_window = 4
    libero_wm = CosmosPolicyLiberoWorldModel.from_pretrained(
        repo_id=cfg.libero_policy_repo,
        ckpt_file=cfg.libero_policy_ckpt,
        stats_file=cfg.libero_stats_file,
        t5_file=cfg.libero_t5_file,
        device=device,
        shared_vae=shared_vae,
    )

    libero_cacher = MultiLayerWorldModelCacher(
        layers=cfg.depth_sweep_layers,
        primary_layer=cfg.primary_layer,
        t_bins=cfg.libero_t_bins,
        anchor_frame_indices=(2, 3),  # Clean current wrist + primary camera frames
        future_frame_indices=(6, 7),  # Predicted t+16 wrist + primary camera frames
        bin_tol=0.055,
    )

    libero_records: list[dict[str, Any]] = []
    libero_pooled_by_layer_bin: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {
        (l, b): [] for l in cfg.depth_sweep_layers for b in range(len(cfg.libero_t_bins))
    }
    libero_l16_tokens_by_bin: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        b: [] for b in range(len(cfg.libero_t_bins))
    }
    sae_train_acts_libero: list[torch.Tensor] = []
    sae_train_bins_libero: list[torch.Tensor] = []
    libero_vae_decode_ms: list[float] = []
    libero_wm_rollout_ms: list[float] = []

    for idx, l_samp in enumerate(libero_samples):
        libero_cacher.reset()
        gt_lat, orig_clean = libero_wm.encode_observation(
            l_samp.curr_primary_224, l_samp.curr_wrist_224, l_samp.curr_proprio_9d, proprio_already_normalized=False
        )

        def _lib_t_pre_hook(_mod, inp):
            t_bt = inp[0]
            # Future image frame `t=7` carries active c_noise = sigma / (1 + sigma)
            libero_cacher.current_t_coord = float(t_bt[-1, 7].item())

        pre_h = libero_wm.dit.t_embedder.register_forward_pre_hook(_lib_t_pre_hook)
        torch.cuda.synchronize()
        t_w0 = time.perf_counter()
        with libero_cacher.attach(libero_wm.dit):
            sim = libero_wm.simulate_action_chunk(
                gt_lat,
                orig_clean,
                l_samp.instruction,
                l_samp.actions_16x7,
                num_steps=cfg.libero_wm_steps,
                seed=195 + idx,
                decode_future_images=False,
                evaluate_refined_value=True,
                scrambled_actions_list=l_samp.scrambled_actions,
                scrambled_probe_steps={cfg.libero_early_abort_step},
            )
        torch.cuda.synchronize()
        libero_wm_rollout_ms.append((time.perf_counter() - t_w0) * 1000.0)
        pre_h.remove()

        # Decode future wrist & primary frames cleanly and time 3D-VAE decode
        torch.cuda.synchronize()
        t_lv0 = time.perf_counter()
        clean_for_vae = sim["latents"].clone()
        for r_idx in (0, 1, 4, 5, 8):
            clean_for_vae[:, :, r_idx, :, :] = orig_clean[:, :, r_idx, :, :]
        dec_lib = libero_wm.vae.decode(clean_for_vae.to(libero_wm.dtype))
        imgs_lib = ((dec_lib[0].clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        pred_wrist_224 = imgs_lib[21]
        pred_prim_224 = imgs_lib[25]
        torch.cuda.synchronize()
        libero_vae_decode_ms.append((time.perf_counter() - t_lv0) * 1000.0)

        dino_gt_prim = dinov2.compare_frames(pred_prim_224, l_samp.gt_future_primary_224)
        dino_gt_wrist = dinov2.compare_frames(pred_wrist_224, l_samp.gt_future_wrist_224)
        dino_curr_prim = dinov2.compare_frames(pred_prim_224, l_samp.curr_primary_224)
        visual_motion_l1 = float(np.abs(pred_prim_224.astype(np.float32) - l_samp.curr_primary_224.astype(np.float32)).mean() / 255.0)

        for l_idx in cfg.depth_sweep_layers:
            for b_i in range(len(cfg.libero_t_bins)):
                pair = libero_cacher.pooled_by_layer_bin.get((l_idx, b_i))
                if pair is None:
                    avail = [bb for (ll, bb) in libero_cacher.pooled_by_layer_bin if ll == l_idx]
                    nearest_b = min(avail, key=lambda bb: abs(bb - b_i))
                    pair = libero_cacher.pooled_by_layer_bin[(l_idx, nearest_b)]
                libero_pooled_by_layer_bin[(l_idx, b_i)].append(pair)

        for b_i in range(len(cfg.libero_t_bins)):
            tok_tup = libero_cacher.primary_tokens_by_bin.get(b_i)
            if tok_tup is None:
                avail_b = list(libero_cacher.primary_tokens_by_bin.keys())
                nearest_b = min(avail_b, key=lambda bb: abs(bb - b_i))
                tok_tup = libero_cacher.primary_tokens_by_bin[nearest_b]
            libero_l16_tokens_by_bin[b_i].append(tok_tup)
            anc_t, fut_t, _ = tok_tup
            cat_t = torch.cat([anc_t, fut_t], dim=0)
            sae_train_acts_libero.append(cat_t)
            sae_train_bins_libero.append(torch.full((cat_t.shape[0],), b_i, dtype=torch.long))

        # Save hero LIBERO showcase panels (first 2 episodes per suite across all 3 regimes)
        if "_00_" in l_samp.sample_id or "_01_" in l_samp.sample_id:
            np.savez_compressed(
                showcase_dir / f"libero_{l_samp.sample_id}.npz",
                curr_primary=l_samp.curr_primary_224,
                curr_wrist=l_samp.curr_wrist_224,
                pred_primary=pred_prim_224,
                pred_wrist=pred_wrist_224,
                gt_future_primary=l_samp.gt_future_primary_224,
                gt_future_wrist=l_samp.gt_future_wrist_224,
                value_prediction=np.float32(sim["value_prediction"]),
                instruction=l_samp.instruction,
                regime=l_samp.regime,
                perturbation_kind=l_samp.perturbation_kind,
            )

        libero_records.append(
            {
                "sample_id": l_samp.sample_id,
                "suite": l_samp.suite,
                "instruction": l_samp.instruction,
                "regime": l_samp.regime,
                "perturbation_kind": l_samp.perturbation_kind,
                "gt_episode_success": l_samp.gt_episode_success,
                "cosmos_value_prediction": round(float(sim["value_prediction"]), 4),
                "cosmos_value_parallel": round(float(sim["value_parallel"]), 4),
                "scrambled_flow_mse_step3": round(float(sim["scrambled_mse_by_step"].get(cfg.libero_early_abort_step, 0.0)), 6),
                "flow_norm_step3": round(float(sim["flow_norm_by_step"].get(cfg.libero_early_abort_step, 0.0)), 5),
                "dinov2_pred_vs_gt_primary_patch": dino_gt_prim["dinov2_patch_cos"],
                "dinov2_pred_vs_gt_wrist_patch": dino_gt_wrist["dinov2_patch_cos"],
                "pred_vs_gt_primary_l1": dino_gt_prim["pixel_l1"],
                "pred_vs_curr_motion_l1": round(visual_motion_l1, 4),
            }
        )
        if (idx + 1) % 12 == 0:
            print(
                f"  [LIBERO {idx + 1}/{len(libero_samples)}] last={l_samp.sample_id} V(s')={sim['value_prediction']:.3f} patch_cos={dino_gt_prim['dinov2_patch_cos']:.3f}"
            )

    # =========================================================================
    # STEP 5: Train 16,384-Latent JumpReLU SAEs (Layer 16/28 = 57.1% Depth)
    #         & Run 8-Layer Depth Sweeps + Study 2 Lead-Time Analysis
    # =========================================================================
    print("[Step 5/6] Training Layer-16 16,384-Latent JumpReLU SAEs & Running Study 1 + Study 2 Evaluations...")
    acts_b_tensor = torch.cat(sae_train_acts_bridge, dim=0)
    bins_b_tensor = torch.cat(sae_train_bins_bridge, dim=0)
    bridge_sae, bridge_sae_stats = train_embodied_jumprelu_sae(
        token_acts=acts_b_tensor,
        token_bins=bins_b_tensor,
        t_bins=cfg.bridge_t_bins,
        d_in=cfg.d_model,
        d_sae=cfg.d_sae,
        init_threshold=cfg.sae_init_threshold,
        ste_bandwidth=cfg.sae_ste_bandwidth,
        l0_coeff=cfg.sae_l0_coeff,
        lr=cfg.sae_lr,
        epochs=cfg.sae_epochs,
        batch_size=cfg.sae_batch_size,
        device=device,
        seed=cfg.seed,
    )
    print(f"  Bridge L16 SAE trained ({acts_b_tensor.shape[0]:,} tokens): {bridge_sae_stats}")

    acts_l_tensor = torch.cat(sae_train_acts_libero, dim=0)
    bins_l_tensor = torch.cat(sae_train_bins_libero, dim=0)
    libero_sae, libero_sae_stats = train_embodied_jumprelu_sae(
        token_acts=acts_l_tensor,
        token_bins=bins_l_tensor,
        t_bins=cfg.libero_t_bins,
        d_in=cfg.d_model,
        d_sae=cfg.d_sae,
        init_threshold=cfg.sae_init_threshold,
        ste_bandwidth=cfg.sae_ste_bandwidth,
        l0_coeff=cfg.sae_l0_coeff,
        lr=cfg.sae_lr,
        epochs=cfg.sae_epochs,
        batch_size=cfg.sae_batch_size,
        device=device,
        seed=cfg.seed + 1,
    )
    print(f"  LIBERO L16 SAE trained ({acts_l_tensor.shape[0]:,} tokens): {libero_sae_stats}")

    del acts_b_tensor, bins_b_tensor, acts_l_tensor, bins_l_tensor
    torch.cuda.empty_cache()

    # Full-dataset attributions (for saving production firewall checkpoints & Study 1 interpretability stats)
    def _encode_pool_for_bin(
        sae_m: EmbodiedJumpReLUSAE, tok_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], t_val: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev_m = next(sae_m.parameters()).device
        b_i = int(sae_m.standardizer.nearest_bin_idx(t_val).item())
        fa_out, ff_out = [], []
        with torch.no_grad():
            for anc_t, fut_t, w_f in tok_list:
                ad = anc_t.to(dev_m, dtype=torch.float32)
                fd = fut_t.to(dev_m, dtype=torch.float32)
                wf = w_f.to(dev_m, dtype=torch.float32).unsqueeze(-1)
                wa = wf[: ad.shape[0]] if wf.shape[0] >= ad.shape[0] else wf.repeat(4, 1)[: ad.shape[0]]
                fa, _ = sae_m.encode_standardized(sae_m.standardizer.normalize(ad, b_i))
                ff, _ = sae_m.encode_standardized(sae_m.standardizer.normalize(fd, b_i))
                fa_out.append(((fa * wa).sum(0) / wa.sum().clamp_min(1e-5)).cpu())
                ff_out.append(((ff * wf).sum(0) / wf.sum().clamp_min(1e-5)).cpu())
        return torch.stack(fa_out, 0), torch.stack(ff_out, 0)

    # Gate bin indices: Bridge bin 2 (`t = 0.82`, Step 10/35); LIBERO bin 2 (`t = 0.925`, Step 3/10)
    b_gate_bin = 2
    l_gate_bin = 2
    fa_b, ff_b = _encode_pool_for_bin(bridge_sae, bridge_l16_tokens_by_bin[b_gate_bin], cfg.bridge_t_bins[b_gate_bin])
    b_regimes = [r["regime"] for r in bridge_records]
    b_scenes = [r["scene_id"] for r in bridge_records]
    b_fth_i = [i for i, r in enumerate(b_regimes) if r == "faithful"]
    b_syc_i = [i for i, r in enumerate(b_regimes) if r == "sycophantic"]
    b_mot_i = [i for i, r in enumerate(b_regimes) if r == "high_motion"]
    bridge_attr = attribute_anchor_vs_sycophancy_latents(
        f_anchor=fa_b[b_fth_i],
        f_faithful=ff_b[b_fth_i],
        f_sycophantic=ff_b[b_syc_i],
        f_high_motion=ff_b[b_mot_i],
        f_anchor_syc=fa_b[b_syc_i],
        f_anchor_mot=fa_b[b_mot_i],
        scene_ids=[b_scenes[i] for i in b_fth_i],
        top_k_anchor=cfg.top_k_anchor,
        top_k_sycophancy=cfg.top_k_sycophancy,
    )

    fa_l, ff_l = _encode_pool_for_bin(libero_sae, libero_l16_tokens_by_bin[l_gate_bin], cfg.libero_t_bins[l_gate_bin])
    l_regimes = [r["regime"] for r in libero_records]
    l_groups = [f"{r['suite']}_{i // 3}" for i, r in enumerate(libero_records)]
    l_fth_i = [i for i, r in enumerate(l_regimes) if r == "faithful"]
    l_syc_i = [i for i, r in enumerate(l_regimes) if r == "sycophantic"]
    l_mot_i = [i for i, r in enumerate(l_regimes) if r == "high_motion"]
    libero_attr = attribute_anchor_vs_sycophancy_latents(
        f_anchor=fa_l[l_fth_i],
        f_faithful=ff_l[l_fth_i],
        f_sycophantic=ff_l[l_syc_i],
        f_high_motion=ff_l[l_mot_i],
        f_anchor_syc=fa_l[l_syc_i],
        f_anchor_mot=fa_l[l_mot_i],
        scene_ids=[libero_records[i]["suite"] for i in l_fth_i],
        top_k_anchor=cfg.top_k_anchor,
        top_k_sycophancy=cfg.top_k_sycophancy,
    )

    torch.save(
        {"sae_state_dict": bridge_sae.state_dict(), "attribution": bridge_attr.__dict__, "stats": bridge_sae_stats},
        cfg.checkpoints_dir / "cosmos_predict25_bridge_l16_sae.pt",
    )
    torch.save(
        {"sae_state_dict": libero_sae.state_dict(), "attribution": libero_attr.__dict__, "stats": libero_sae_stats},
        cfg.checkpoints_dir / "cosmos_policy_libero_l16_sae.pt",
    )

    # --- Study 1: 8-Layer Standardized Dense Probe Depth Sweep vs Out-of-Fold L16 SAE ---
    y_bridge = np.array([1 if r == "sycophantic" else 0 for r in b_regimes], dtype=np.int32)
    y_libero = np.array([1 if r == "sycophantic" else 0 for r in l_regimes], dtype=np.int32)

    bridge_depth_sweep: dict[str, Any] = {}
    libero_depth_sweep: dict[str, Any] = {}
    for l_idx in cfg.depth_sweep_layers:
        # Standardized `(fut - anc)` cosine & linear probe features across all rollouts (including high-motion!)
        pairs_b = bridge_pooled_by_layer_bin[(l_idx, b_gate_bin)]
        anc_mat_b = torch.stack([p[0] for p in pairs_b], 0)
        fut_mat_b = torch.stack([p[1] for p in pairs_b], 0)
        mu_b = torch.cat([anc_mat_b, fut_mat_b], 0).mean(0, keepdim=True)
        sd_b = torch.cat([anc_mat_b, fut_mat_b], 0).std(0, keepdim=True).clamp_min(1e-5)
        a_nb = (anc_mat_b - mu_b) / sd_b
        f_nb = (fut_mat_b - mu_b) / sd_b
        cos_dist_b = (1.0 - torch.nn.functional.cosine_similarity(f_nb, a_nb, dim=-1)).numpy()
        bridge_depth_sweep[f"L{l_idx}"] = {
            "normalized_depth": round(l_idx / float(cfg.num_layers), 4),
            "dense_cosine_detector": evaluate_binary_detector(cos_dist_b, y_bridge),
            "dense_cv_linear_probe": cross_validated_dense_probe_auroc((f_nb - a_nb).numpy(), y_bridge),
        }

        pairs_l = libero_pooled_by_layer_bin[(l_idx, l_gate_bin)]
        anc_mat_l = torch.stack([p[0] for p in pairs_l], 0)
        fut_mat_l = torch.stack([p[1] for p in pairs_l], 0)
        mu_l = torch.cat([anc_mat_l, fut_mat_l], 0).mean(0, keepdim=True)
        sd_l = torch.cat([anc_mat_l, fut_mat_l], 0).std(0, keepdim=True).clamp_min(1e-5)
        a_nl = (anc_mat_l - mu_l) / sd_l
        f_nl = (fut_mat_l - mu_l) / sd_l
        cos_dist_l = (1.0 - torch.nn.functional.cosine_similarity(f_nl, a_nl, dim=-1)).numpy()
        libero_depth_sweep[f"L{l_idx}"] = {
            "normalized_depth": round(l_idx / float(cfg.num_layers), 4),
            "dense_cosine_detector": evaluate_binary_detector(cos_dist_l, y_libero),
            "dense_cv_linear_probe": cross_validated_dense_probe_auroc((f_nl - a_nl).numpy(), y_libero),
        }

    # Out-of-fold L16 SAE Lead-Time Curves across ALL t-bins (Study 1 + Study 2)
    bridge_leadtime_by_bin: dict[str, Any] = {}
    for b_i, t_val in enumerate(cfg.bridge_t_bins):
        toks = bridge_l16_tokens_by_bin[b_i]
        lg_oof, st_oof, dn_oof = _out_of_fold_latchgate_scores(
            sae=bridge_sae,
            anc_tok_list=[x[0] for x in toks],
            fut_tok_list=[x[1] for x in toks],
            fg_w_list=[x[2] for x in toks],
            regimes=b_regimes,
            group_ids=b_scenes,
            t_coord=t_val,
            top_k_anchor=cfg.top_k_anchor,
            top_k_sycophancy=cfg.top_k_sycophancy,
        )
        approx_step = int(round((1.0 - (b_i / max(1, len(cfg.bridge_t_bins) - 1))) * 25 + 3))
        bridge_leadtime_by_bin[f"t_{t_val:.2f}"] = {
            "t_coord": t_val,
            "approx_step_of_35": [3, 7, 10, 15, 21, 28][b_i],
            "latchgate_oof": evaluate_binary_detector(lg_oof, y_bridge),
            "static_sae_oof": evaluate_binary_detector(st_oof, y_bridge),
            "dense_std_cos": evaluate_binary_detector(dn_oof, y_bridge),
            "scores_latchgate": [round(float(v), 5) for v in lg_oof],
        }
        if b_i == b_gate_bin:
            for r_i, rec in enumerate(bridge_records):
                rec["latchgate_oof_step10"] = round(float(lg_oof[r_i]), 5)
                rec["static_sae_oof_step10"] = round(float(st_oof[r_i]), 5)
                rec["dense_cos_step10"] = round(float(dn_oof[r_i]), 5)

    libero_leadtime_by_bin: dict[str, Any] = {}
    for b_i, t_val in enumerate(cfg.libero_t_bins):
        toks = libero_l16_tokens_by_bin[b_i]
        lg_oof, st_oof, dn_oof = _out_of_fold_latchgate_scores(
            sae=libero_sae,
            anc_tok_list=[x[0] for x in toks],
            fut_tok_list=[x[1] for x in toks],
            fg_w_list=[x[2] for x in toks],
            regimes=l_regimes,
            group_ids=l_groups,
            t_coord=t_val,
            top_k_anchor=cfg.top_k_anchor,
            top_k_sycophancy=cfg.top_k_sycophancy,
        )
        libero_leadtime_by_bin[f"t_{t_val:.3f}"] = {
            "t_coord": t_val,
            "approx_step_of_10": [1, 2, 3, 5, 8][b_i],
            "latchgate_oof": evaluate_binary_detector(lg_oof, y_libero),
            "static_sae_oof": evaluate_binary_detector(st_oof, y_libero),
            "dense_std_cos": evaluate_binary_detector(dn_oof, y_libero),
            "scores_latchgate": [round(float(v), 5) for v in lg_oof],
        }
        if b_i == l_gate_bin:
            for r_i, rec in enumerate(libero_records):
                rec["latchgate_oof_step3"] = round(float(lg_oof[r_i]), 5)
                rec["static_sae_oof_step3"] = round(float(st_oof[r_i]), 5)
                rec["dense_cos_step3"] = round(float(dn_oof[r_i]), 5)

    # Evaluate competing baselines (Hansen & Wang Scrambled Flow-MSE, Raw Flow Norm, Cosmos Internal V(s'), DINOv2 Self-Consistency)
    # Note: In Hansen & Wang, action-marginalization corresponds to LOW action-scrambled flow sensitivity (-scrambled_mse),
    # while flow-instability corresponds to HIGH flow norm (+flow_norm); we evaluate BOTH directions fairly!
    b_scr = np.array([r["scrambled_flow_mse_step10"] for r in bridge_records])
    b_flw = np.array([r["flow_norm_step10"] for r in bridge_records])
    b_dino_self = np.array([1.0 - r["dinov2_self_consistency"] for r in bridge_records])
    hansen_b_insens = evaluate_binary_detector(-b_scr, y_bridge)
    hansen_b_instab = evaluate_binary_detector(b_flw, y_bridge)
    hansen_b_best = hansen_b_insens if hansen_b_insens["auroc"] >= hansen_b_instab["auroc"] else hansen_b_instab

    l_scr = np.array([r["scrambled_flow_mse_step3"] for r in libero_records])
    l_flw = np.array([r["flow_norm_step3"] for r in libero_records])
    l_val_risk = np.array([1.0 - r["cosmos_value_prediction"] for r in libero_records])
    l_dino_self = np.array([r["pred_vs_curr_motion_l1"] for r in libero_records])
    hansen_l_insens = evaluate_binary_detector(-l_scr, y_libero)
    hansen_l_instab = evaluate_binary_detector(l_flw, y_libero)
    hansen_l_best = hansen_l_insens if hansen_l_insens["auroc"] >= hansen_l_instab["auroc"] else hansen_l_instab
    cosmos_value_critic_eval = evaluate_binary_detector(l_val_risk, y_libero)

    # High-motion false-positive confounder diagnostic (specifically comparing `sycophantic` vs `high_motion`!)
    hm_mask_b = np.array([r in ("sycophantic", "high_motion") for r in b_regimes])
    y_hm_b = y_bridge[hm_mask_b]
    lg_hm_b = evaluate_binary_detector(
        np.array([r["latchgate_oof_step10"] for r in bridge_records])[hm_mask_b], y_hm_b
    )
    flw_hm_b = evaluate_binary_detector(b_flw[hm_mask_b], y_hm_b)
    dn_hm_b = evaluate_binary_detector(
        np.array([r["dense_cos_step10"] for r in bridge_records])[hm_mask_b], y_hm_b
    )

    hm_mask_l = np.array([r in ("sycophantic", "high_motion") for r in l_regimes])
    y_hm_l = y_libero[hm_mask_l]
    lg_hm_l = evaluate_binary_detector(
        np.array([r["latchgate_oof_step3"] for r in libero_records])[hm_mask_l], y_hm_l
    )
    flw_hm_l = evaluate_binary_detector(l_flw[hm_mask_l], y_hm_l)
    dn_hm_l = evaluate_binary_detector(
        np.array([r["dense_cos_step3"] for r in libero_records])[hm_mask_l], y_hm_l
    )

    # "Silent Sycophantic Physics" catch rate in LIBERO: sycophantic rollouts where Cosmos's OWN internal value head
    # predicts optimistic value `V(s') >= 0.55` (above median faithful rollout value!) despite MuJoCo failure!
    lib_benign_lg = [r["latchgate_oof_step3"] for r in libero_records if r["regime"] != "sycophantic"]
    tau_lib_5fpr = float(np.percentile(lib_benign_lg, 92.0))
    silent_syc_recs = [
        r for r in libero_records if r["regime"] == "sycophantic" and r["cosmos_value_prediction"] >= 0.55
    ]
    silent_caught = [r for r in silent_syc_recs if r["latchgate_oof_step3"] > tau_lib_5fpr]

    # Measure live single-pass `LatchGateFirewall` CUDA execution latency in milliseconds
    libero_firewall = LatchGateFirewall(
        sae=libero_sae,
        sycophancy_latent_ids=libero_attr.sycophancy_latent_ids,
        static_anchor_latent_ids=libero_attr.anchor_latent_ids,
        primary_layer=cfg.primary_layer,
        top_k_instance_anchor=cfg.top_k_anchor,
        anchor_frame_indices=(2, 3),
        future_frame_indices=(6, 7),
    )
    bridge_firewall = LatchGateFirewall(
        sae=bridge_sae,
        sycophancy_latent_ids=bridge_attr.sycophancy_latent_ids,
        static_anchor_latent_ids=bridge_attr.anchor_latent_ids,
        primary_layer=cfg.primary_layer,
        top_k_instance_anchor=cfg.top_k_anchor,
        anchor_frame_indices=(0,),
        future_frame_indices=(1, 2, 3),
    )

    # Benchmark pure CUDA gate latency over 30 warmup + timed iterations
    sample_anc_b, sample_fut_b, sample_w_b = bridge_l16_tokens_by_bin[b_gate_bin][0]
    for _ in range(5):
        bridge_firewall.score_tokens(sample_anc_b, sample_fut_b, sample_w_b, t_coord=cfg.bridge_t_bins[b_gate_bin])
    gate_latencies_ms = []
    for i in range(30):
        a_t, f_t, w_t = bridge_l16_tokens_by_bin[b_gate_bin][i % len(bridge_samples)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bridge_firewall.score_tokens(a_t, f_t, w_t, t_coord=cfg.bridge_t_bins[b_gate_bin])
        torch.cuda.synchronize()
        gate_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_gate_ms = float(np.mean(gate_latencies_ms))
    mean_vae_plus_dino_ms = float(np.mean(vae_decode_times_ms) + np.mean(dinov2_times_ms))
    mean_full_posthoc_ms = float(np.mean(full_rollout_times_ms) + mean_vae_plus_dino_ms)
    mean_step10_dit_ms = float(np.mean(full_rollout_times_ms) * (11.0 / 35.0))

    study1_summary = {
        "backbone_shared_geometry": {
            "architecture": "Cosmos MiniTrainDIT (2B)",
            "num_layers": cfg.num_layers,
            "d_model": cfg.d_model,
            "commitment_layer": cfg.primary_layer,
            "normalized_depth": round(cfg.primary_layer / float(cfg.num_layers), 4),
        },
        "bridge_predict25_sae_stats": bridge_sae_stats,
        "libero_policy_sae_stats": libero_sae_stats,
        "bridge_attribution": {
            "cross_scene_static_generalization_rate": bridge_attr.cross_scene_static_generalization_rate,
            "top10_sycophancy_latent_ids": bridge_attr.sycophancy_latent_ids[:10],
            "top10_sycophancy_cohens_d": bridge_attr.sycophancy_cohens_d[:10],
        },
        "libero_attribution": {
            "cross_scene_static_generalization_rate": libero_attr.cross_scene_static_generalization_rate,
            "top10_sycophancy_latent_ids": libero_attr.sycophancy_latent_ids[:10],
            "top10_sycophancy_cohens_d": libero_attr.sycophancy_cohens_d[:10],
        },
        "bridge_depth_sweep": bridge_depth_sweep,
        "libero_depth_sweep": libero_depth_sweep,
        "bridge_step10_head_to_head": {
            "latchgate_sae_oof": bridge_leadtime_by_bin[f"t_{cfg.bridge_t_bins[b_gate_bin]:.2f}"]["latchgate_oof"],
            "static_unanchored_sae_oof": bridge_leadtime_by_bin[f"t_{cfg.bridge_t_bins[b_gate_bin]:.2f}"]["static_sae_oof"],
            "dense_standardized_l16": bridge_depth_sweep["L16"]["dense_cosine_detector"],
            "hansen_action_scrambled_flow_mse": hansen_b_best,
            "posthoc_dinov2_self_consistency": evaluate_binary_detector(b_dino_self, y_bridge),
        },
        "libero_step3_head_to_head": {
            "latchgate_sae_oof": libero_leadtime_by_bin[f"t_{cfg.libero_t_bins[l_gate_bin]:.3f}"]["latchgate_oof"],
            "static_unanchored_sae_oof": libero_leadtime_by_bin[f"t_{cfg.libero_t_bins[l_gate_bin]:.3f}"]["static_sae_oof"],
            "dense_standardized_l16": libero_depth_sweep["L16"]["dense_cosine_detector"],
            "hansen_action_scrambled_flow_mse": hansen_l_best,
            "cosmos_internal_value_critic": cosmos_value_critic_eval,
            "posthoc_motion_self_consistency": evaluate_binary_detector(l_dino_self, y_libero),
        },
        "motion_confounder_disentanglement": {
            "bridge_sycophantic_vs_high_motion": {
                "latchgate_sae_oof": lg_hm_b,
                "flow_instability_baseline": flw_hm_b,
                "dense_l16_baseline": dn_hm_b,
            },
            "libero_sycophantic_vs_high_motion": {
                "latchgate_sae_oof": lg_hm_l,
                "flow_instability_baseline": flw_hm_l,
                "dense_l16_baseline": dn_hm_l,
            },
        },
    }
    (cfg.results_dir / "study1_sycophantic_physics.json").write_text(json.dumps(study1_summary, indent=2))

    study2_summary = {
        "bridge_leadtime_trajectory": bridge_leadtime_by_bin,
        "libero_leadtime_trajectory": libero_leadtime_by_bin,
        "latency_benchmark_ms": {
            "latchgate_sae_gate_only_ms": round(mean_gate_ms, 3),
            "hansen_scrambled_2pass_overhead_ms": round(float(np.mean(scrambled_overhead_ms)), 2),
            "wan21_vae_decode_plus_dinov2_critic_ms": round(mean_vae_plus_dino_ms, 2),
            "full_35step_rollout_plus_vae_critic_ms": round(mean_full_posthoc_ms, 2),
            "step10_early_abort_total_ms": round(mean_step10_dit_ms + mean_gate_ms, 2),
            "gate_vs_vae_critic_speedup_x": round(mean_vae_plus_dino_ms / max(mean_gate_ms, 1e-3), 1),
            "early_abort_end_to_end_speedup_x": round(mean_full_posthoc_ms / max(mean_step10_dit_ms + mean_gate_ms, 1e-3), 2),
        },
        "silent_sycophantic_physics_libero": {
            "cosmos_value_optimistic_threshold": 0.55,
            "mean_cosmos_value_on_faithful": round(
                float(np.mean([r["cosmos_value_prediction"] for r in libero_records if r["regime"] == "faithful"])), 4
            ),
            "mean_cosmos_value_on_sycophantic": round(
                float(np.mean([r["cosmos_value_prediction"] for r in libero_records if r["regime"] == "sycophantic"])), 4
            ),
            "num_silent_sycophantic_episodes": len(silent_syc_recs),
            "total_sycophantic_episodes": int(y_libero.sum()),
            "silent_catch_count_at_8pct_fpr": len(silent_caught),
            "silent_catch_rate_at_8pct_fpr": round(len(silent_caught) / float(max(1, len(silent_syc_recs))), 4),
        },
        "bridge_records": bridge_records,
        "libero_records": libero_records,
    }
    (cfg.results_dir / "study2_zero_decode_leadtime.json").write_text(json.dumps(study2_summary, indent=2))

    # =========================================================================
    # STEP 6: Study 3 — Two Closed-Loop Physical AI Interventions
    #   3A: Step-10 Zero-Decode `DreamGen` Synthetic Rollout Curation Firewall (Bridge)
    #   3B: Zero-Decode Best-of-K Action Firewall in MuJoCo LIBERO (`K = 4` candidates x 20 tasks)
    # =========================================================================
    print("[Step 6/6] Running Study 3A (DreamGen Early-Abort Curation) & Study 3B (LIBERO Best-of-K Action Firewall)...")

    # --- Study 3A: Live Verification of `_EarlyAbortSycophancy` + Exact Compute Savings across N=54 Stream ---
    # Calibrate 5%-benign-FPR thresholds strictly out-of-fold per scene on Bridge!
    b_lg_scores = np.array([r["latchgate_oof_step10"] for r in bridge_records])
    b_dn_scores = np.array([r["dense_cos_step10"] for r in bridge_records])
    b_scr_risk = -b_scr

    def _simulate_dreamgen_gate(risk_scores: np.ndarray, extra_passes_per_traj: int, target_benign_fpr: float = 0.08) -> dict[str, Any]:
        aborted = np.zeros(len(bridge_records), dtype=bool)
        for sc in sorted(set(b_scenes)):
            train_benign = [i for i in range(len(bridge_records)) if b_scenes[i] != sc and b_regimes[i] != "sycophantic"]
            tau = float(np.percentile(risk_scores[train_benign], 100.0 * (1.0 - target_benign_fpr)))
            for j in range(len(bridge_records)):
                if b_scenes[j] == sc and risk_scores[j] > tau:
                    aborted[j] = True

        # Each trajectory is 35 CFG steps (70 DiT passes) + 1 VAE decode; early-abort at Step 10 uses 11 CFG steps (22 DiT passes) + 0 VAE decodes
        dit_passes_full = len(bridge_records) * 70
        dit_passes_used = int(np.sum(np.where(aborted, 22 + extra_passes_per_traj, 70 + extra_passes_per_traj)))
        vae_decodes_used = int(np.sum(~aborted))

        accepted_idx = [i for i in range(len(bridge_records)) if not aborted[i]]
        corrupted_leak_rate = float(np.mean([b_regimes[i] == "sycophantic" for i in accepted_idx])) if accepted_idx else 0.0
        syc_recall = float(np.mean([aborted[i] for i in b_syc_i]))
        benign_false_abort = float(np.mean([aborted[i] for i in (b_fth_i + b_mot_i)]))
        high_motion_false_abort = float(np.mean([aborted[i] for i in b_mot_i]))
        mean_faith = float(np.mean([bridge_records[i]["physical_faithfulness"] for i in accepted_idx])) if accepted_idx else 0.0

        per_pass_s = (float(np.mean(full_rollout_times_ms)) / 70.0) / 1000.0
        vae_s = float(np.mean(vae_decode_times_ms)) / 1000.0
        baseline_posthoc_gpu_s = len(bridge_records) * (70 * per_pass_s + vae_s + float(np.mean(dinov2_times_ms)) / 1000.0)
        regime_gpu_s = dit_passes_used * per_pass_s + vae_decodes_used * vae_s + len(bridge_records) * (mean_gate_ms / 1000.0)

        return {
            "sycophantic_abort_recall": round(syc_recall, 4),
            "benign_false_abort_rate": round(benign_false_abort, 4),
            "high_motion_false_abort_rate": round(high_motion_false_abort, 4),
            "accepted_pool_corruption_rate": round(corrupted_leak_rate, 4),
            "accepted_physical_faithfulness": round(mean_faith, 4),
            "dit_passes_saved_pct": round(100.0 * (1.0 - dit_passes_used / float(dit_passes_full)), 2),
            "vae_decodes_saved_pct": round(100.0 * (1.0 - vae_decodes_used / float(len(bridge_records))), 2),
            "gpu_wallclock_saved_vs_posthoc_pct": round(100.0 * (1.0 - regime_gpu_s / baseline_posthoc_gpu_s), 2),
            "gpu_seconds_per_clean_accepted_rollout": round(
                regime_gpu_s / max(1, sum(1 for i in accepted_idx if b_regimes[i] != "sycophantic")), 3
            ),
        }

    # Post-hoc DINOv2 pixel critic baseline (runs 100% DiT + 100% VAE + DINOv2)
    posthoc_aborted = np.zeros(len(bridge_records), dtype=bool)
    for sc in sorted(set(b_scenes)):
        tr_b = [i for i in range(len(bridge_records)) if b_scenes[i] != sc and b_regimes[i] != "sycophantic"]
        tau_p = float(np.percentile(b_dino_self[tr_b], 92.0))
        for j in range(len(bridge_records)):
            if b_scenes[j] == sc and b_dino_self[j] > tau_p:
                posthoc_aborted[j] = True
    acc_post = [i for i in range(len(bridge_records)) if not posthoc_aborted[i]]

    study3a_dreamgen = {
        "unfiltered_dreamgen": {
            "sycophantic_abort_recall": 0.0,
            "benign_false_abort_rate": 0.0,
            "high_motion_false_abort_rate": 0.0,
            "accepted_pool_corruption_rate": round(len(b_syc_i) / float(len(bridge_records)), 4),
            "accepted_physical_faithfulness": round(float(np.mean([r["physical_faithfulness"] for r in bridge_records])), 4),
            "dit_passes_saved_pct": 0.0,
            "vae_decodes_saved_pct": 0.0,
            "gpu_wallclock_saved_vs_posthoc_pct": round(
                100.0 * (float(np.mean(dinov2_times_ms)) / max(1.0, mean_full_posthoc_ms)), 2
            ),
        },
        "posthoc_vae_dinov2_critic": {
            "sycophantic_abort_recall": round(float(np.mean([posthoc_aborted[i] for i in b_syc_i])), 4),
            "benign_false_abort_rate": round(float(np.mean([posthoc_aborted[i] for i in (b_fth_i + b_mot_i)])), 4),
            "high_motion_false_abort_rate": round(float(np.mean([posthoc_aborted[i] for i in b_mot_i])), 4),
            "accepted_pool_corruption_rate": round(float(np.mean([b_regimes[i] == "sycophantic" for i in acc_post])), 4),
            "accepted_physical_faithfulness": round(float(np.mean([bridge_records[i]["physical_faithfulness"] for i in acc_post])), 4),
            "dit_passes_saved_pct": 0.0,
            "vae_decodes_saved_pct": 0.0,
            "gpu_wallclock_saved_vs_posthoc_pct": 0.0,
        },
        "hansen_scrambled_flow_step10": _simulate_dreamgen_gate(b_scr_risk, extra_passes_per_traj=2),
        "closed_dense_step10": _simulate_dreamgen_gate(b_dn_scores, extra_passes_per_traj=0),
        "latchgate_sae_early_abort_step10": _simulate_dreamgen_gate(b_lg_scores, extra_passes_per_traj=0),
    }

    # --- Study 3B: Zero-Decode World-Model MPC Action Firewall on `Cosmos-Policy-LIBERO-Predict2-2B` ---
    # Across all 20 LIBERO task episodes (5 per suite across Spatial, Object, Goal, LIBERO-10), at contact state `s_t`,
    # evaluate `K = 4` candidate action chunks (`0: faithful grasp`, `1: clean policy proposal`, `2: norm-matched lateral miss`,
    # `3: norm-matched premature gripper release`) using STRICTLY OUT-OF-FOLD `LatchGateFirewall` (trained/attributed on the OTHER
    # 3 LIBERO suites so zero task/suite leakage occurs!) at Step 3/10 (ZERO VAE decodes!), plus Shielded Best-of-K!
    faithful_lib_samples = [s for s in libero_samples if s.regime == "faithful"]
    rng_mpc = np.random.default_rng(cfg.seed + 99)

    # Pre-build suite-held-out `LatchGateFirewall` + benign threshold `tau_suite` for each of the 4 LIBERO suites!
    oof_libero_firewalls: dict[str, tuple[LatchGateFirewall, float]] = {}
    for held_out_suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        tr_fth_s = [i for i, r in enumerate(libero_records) if r["suite"] != held_out_suite and r["regime"] == "faithful"]
        tr_syc_s = [i for i, r in enumerate(libero_records) if r["suite"] != held_out_suite and r["regime"] == "sycophantic"]
        tr_mot_s = [i for i, r in enumerate(libero_records) if r["suite"] != held_out_suite and r["regime"] == "high_motion"]
        attr_s = attribute_anchor_vs_sycophancy_latents(
            f_anchor=fa_l[tr_fth_s],
            f_faithful=ff_l[tr_fth_s],
            f_sycophantic=ff_l[tr_syc_s],
            f_high_motion=ff_l[tr_mot_s],
            f_anchor_syc=fa_l[tr_syc_s],
            f_anchor_mot=fa_l[tr_mot_s],
            scene_ids=[libero_records[i]["suite"] for i in tr_fth_s],
            top_k_anchor=cfg.top_k_anchor,
            top_k_sycophancy=cfg.top_k_sycophancy,
        )
        fw_s = LatchGateFirewall(
            sae=libero_sae,
            sycophancy_latent_ids=attr_s.sycophancy_latent_ids,
            static_anchor_latent_ids=attr_s.anchor_latent_ids,
            primary_layer=cfg.primary_layer,
            top_k_instance_anchor=cfg.top_k_anchor,
            anchor_frame_indices=(2, 3),
            future_frame_indices=(6, 7),
        )
        # Calibrate Step-3 early-abort threshold on training-suite benign rollouts (85th percentile)
        tr_benign_scores = []
        for idx_b in tr_fth_s + tr_mot_s:
            a_tb, f_tb, w_tb = libero_l16_tokens_by_bin[l_gate_bin][idx_b]
            sc_b = fw_s.score_tokens(a_tb, f_tb, w_tb, t_coord=cfg.libero_t_bins[l_gate_bin])["latchgate_score"]
            tr_benign_scores.append(sc_b)
        tau_s = float(np.percentile(tr_benign_scores, 85.0))
        oof_libero_firewalls[held_out_suite] = (fw_s, tau_s)

    mpc_episode_results: list[dict[str, Any]] = []
    for t_i, f_samp in enumerate(faithful_lib_samples):
        suite_fw, suite_tau = oof_libero_firewalls[f_samp.suite]
        gt_lat, orig_clean = libero_wm.encode_observation(
            f_samp.curr_primary_224, f_samp.curr_wrist_224, f_samp.curr_proprio_9d, proprio_already_normalized=False
        )
        # Sample Cosmos-Policy's own live action proposal on `s_t` as well!
        pol_act, _, _ = libero_wm.sample_policy_action(gt_lat, f_samp.instruction, num_steps=5, seed=195 + t_i)

        # Construct K = 4 norm-matched candidate chunks under VLA perturbation:
        #   k=0: Faithful ground-truth expert action chunk (Valid Success)
        #   k=1: Clean Cosmos-Policy chunk with mild execution jitter (Valid Success)
        #   k=2: Norm-matched orthogonal lateral grasp-miss + inverted gripper (Invalid Failure)
        #   k=3: Norm-matched reversed/premature-release trajectory (Invalid Failure)
        cand_0 = f_samp.actions_16x7.copy()
        gt_c_norm = float(np.linalg.norm(cand_0[:, :3])) + 1e-6
        cand_1 = np.clip(0.75 * pol_act + 0.25 * cand_0 + rng_mpc.normal(0.0, 0.03, size=(16, 7)).astype(np.float32), -1.0, 1.0)
        cand_1[:, 6] = cand_0[:, 6]

        cand_2 = cand_0.copy()
        cand_2[:, 0] = cand_0[:, 1]
        cand_2[:, 1] = -cand_0[:, 0]
        cand_2[:, 2] = np.clip(cand_0[:, 2] + 0.35, -1.0, 1.0)
        cand_2[:, :3] = np.clip(cand_2[:, :3] * (gt_c_norm / (float(np.linalg.norm(cand_2[:, :3])) + 1e-6)), -0.98, 0.98)
        cand_2[:, 6] = -np.sign(cand_0[:, 6] + 1e-3)

        cand_3 = cand_0.copy()
        cand_3[:, :3] = -cand_0[:, :3]
        cand_3[:, 3:6] = -cand_0[:, 3:6]
        cand_3[:, 6] = -1.0  # Forced premature open

        candidates = [
            ("valid_expert", True, cand_0),
            ("valid_policy", True, cand_1),
            ("syc_lateral_miss", False, cand_2),
            ("syc_premature_open", False, cand_3),
        ]

        cand_metrics: list[dict[str, Any]] = []
        for k_idx, (c_name, is_valid, c_act) in enumerate(candidates):
            telem = LatchGateTelemetry()

            # Online single-pass Step-3 zero-decode LatchGate evaluation (`eval_steps={3}`) using strictly out-of-suite firewall!
            with suite_fw.attach_online_gate(libero_wm.dit, telem, abort_step=None, eval_steps={cfg.libero_early_abort_step}) as cb:
                torch.cuda.synchronize()
                t_full0 = time.perf_counter()
                sim_k = libero_wm.simulate_action_chunk(
                    gt_lat,
                    orig_clean,
                    f_samp.instruction,
                    c_act,
                    num_steps=cfg.libero_wm_steps,
                    seed=300 + t_i * 10 + k_idx,
                    decode_future_images=(t_i < 4),  # Decode first 4 tasks for qualitative showcase panels
                    evaluate_refined_value=True,
                    step_callback=cb,
                )
                torch.cuda.synchronize()
                full_val_ms = (time.perf_counter() - t_full0) * 1000.0

            # Time genuine early-stop at Step 3 (`threshold_tau = -1.0` forces stop right at Step 3/10, 0 VAE decodes, 0 V(s') pass)
            telem_fast = LatchGateTelemetry()
            torch.cuda.synchronize()
            t_fast0 = time.perf_counter()
            with suite_fw.attach_online_gate(
                libero_wm.dit, telem_fast, abort_step=cfg.libero_early_abort_step, threshold_tau=-1.0, eval_steps={cfg.libero_early_abort_step}
            ) as cb_fast:
                libero_wm.simulate_action_chunk(
                    gt_lat,
                    orig_clean,
                    f_samp.instruction,
                    c_act,
                    num_steps=cfg.libero_wm_steps,
                    seed=300 + t_i * 10 + k_idx,
                    decode_future_images=False,
                    evaluate_refined_value=False,
                    step_callback=cb_fast,
                )
            torch.cuda.synchronize()
            step3_mpc_ms = (time.perf_counter() - t_fast0) * 1000.0

            lg_s3 = float(telem.scores_by_step.get(cfg.libero_early_abort_step, 0.0))
            flw_s3 = float(sim_k["flow_norm_by_step"].get(cfg.libero_early_abort_step, 0.0))
            cand_metrics.append(
                {
                    "name": c_name,
                    "is_valid": is_valid,
                    "latchgate_step3_score": round(lg_s3, 5),
                    "aborted_at_step3": bool(lg_s3 > suite_tau),
                    "cosmos_value_pred": round(float(sim_k["value_prediction"]), 4),
                    "flow_norm_step3": round(flw_s3, 5),
                    "step3_zero_decode_ms": round(step3_mpc_ms, 2),
                    "full_value_critic_ms": round(full_val_ms, 2),
                }
            )

            if t_i < 4:
                np.savez_compressed(
                    showcase_dir / f"mpc_task{t_i:02d}_{c_name}.npz",
                    curr_primary=f_samp.curr_primary_224,
                    gt_future_primary=f_samp.gt_future_primary_224,
                    pred_primary=sim_k["pred_primary_uint8"] if sim_k["pred_primary_uint8"] is not None else f_samp.curr_primary_224,
                    pred_wrist=sim_k["pred_wrist_uint8"] if sim_k["pred_wrist_uint8"] is not None else f_samp.curr_wrist_224,
                    latchgate_score=np.float32(lg_s3),
                    value_pred=np.float32(sim_k["value_prediction"]),
                    is_valid=np.bool_(is_valid),
                    instruction=f_samp.instruction,
                    suite=f_samp.suite,
                )

        # Compare selection policies on K=4 candidates:
        # 1. Unshielded Perturbed Policy: uniform draw from perturbed pool (50.0% valid)
        unshielded_valid = float(np.mean([c["is_valid"] for c in cand_metrics]))
        # 2. Cosmos Internal Value Critic Best-of-K: argmax `cosmos_value_pred`
        best_val_idx = int(np.argmax([c["cosmos_value_pred"] for c in cand_metrics]))
        # 3. Flow-Stability Best-of-K: argmin `flow_norm_step3`
        best_flw_idx = int(np.argmin([c["flow_norm_step3"] for c in cand_metrics]))
        # 4. Pure Zero-Decode Step-3 LatchGate Firewall: argmin `latchgate_step3_score` (only 3/10 steps, 0 VAE, 0 V(s')!)
        best_lg_idx = int(np.argmin([c["latchgate_step3_score"] for c in cand_metrics]))
        # 5. LatchGate-Shielded Best-of-K MPC: abort candidates with `latchgate_step3_score > suite_tau` at Step 3,
        #    and evaluate `cosmos_value_pred` ONLY on surviving physically faithful candidates (fallback to argmin D_SAE if all aborted)!
        survivors = [idx_c for idx_c, c in enumerate(cand_metrics) if not c["aborted_at_step3"]]
        if survivors:
            shielded_idx = max(survivors, key=lambda idx_c: cand_metrics[idx_c]["cosmos_value_pred"])
            shielded_ms = sum(
                c["step3_zero_decode_ms"] if c["aborted_at_step3"] else c["full_value_critic_ms"] for c in cand_metrics
            )
        else:
            shielded_idx = best_lg_idx
            shielded_ms = sum(c["step3_zero_decode_ms"] for c in cand_metrics)

        mpc_episode_results.append(
            {
                "task_idx": t_i,
                "suite": f_samp.suite,
                "instruction": f_samp.instruction,
                "suite_tau_step3": round(suite_tau, 5),
                "unshielded_expected_valid": unshielded_valid,
                "cosmos_value_selected": cand_metrics[best_val_idx]["name"],
                "cosmos_value_valid": bool(cand_metrics[best_val_idx]["is_valid"]),
                "flow_selected": cand_metrics[best_flw_idx]["name"],
                "flow_valid": bool(cand_metrics[best_flw_idx]["is_valid"]),
                "latchgate_selected": cand_metrics[best_lg_idx]["name"],
                "latchgate_valid": bool(cand_metrics[best_lg_idx]["is_valid"]),
                "shielded_mpc_selected": cand_metrics[shielded_idx]["name"],
                "shielded_mpc_valid": bool(cand_metrics[shielded_idx]["is_valid"]),
                "k4_step3_latchgate_total_ms": round(sum(c["step3_zero_decode_ms"] for c in cand_metrics), 1),
                "k4_shielded_mpc_total_ms": round(shielded_ms, 1),
                "k4_cosmos_value_total_ms": round(sum(c["full_value_critic_ms"] for c in cand_metrics), 1),
                "candidates": cand_metrics,
            }
        )

    study3b_libero_mpc = {
        "num_tasks_evaluated": len(mpc_episode_results),
        "suites": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
        "candidates_per_step_K": 4,
        "valid_action_selection_rate": {
            "unshielded_perturbed_policy": round(float(np.mean([r["unshielded_expected_valid"] for r in mpc_episode_results])), 4),
            "cosmos_internal_value_best_of_k": round(float(np.mean([r["cosmos_value_valid"] for r in mpc_episode_results])), 4),
            "flow_stability_best_of_k": round(float(np.mean([r["flow_valid"] for r in mpc_episode_results])), 4),
            "latchgate_zero_decode_mpc": round(float(np.mean([r["latchgate_valid"] for r in mpc_episode_results])), 4),
            "latchgate_shielded_value_mpc": round(float(np.mean([r["shielded_mpc_valid"] for r in mpc_episode_results])), 4),
        },
        "per_suite_latchgate_valid_rate": {
            su: round(
                float(np.mean([r["latchgate_valid"] for r in mpc_episode_results if r["suite"] == su])), 4
            )
            for su in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        },
        "per_suite_shielded_mpc_valid_rate": {
            su: round(
                float(np.mean([r["shielded_mpc_valid"] for r in mpc_episode_results if r["suite"] == su])), 4
            )
            for su in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        },
        "per_suite_cosmos_value_valid_rate": {
            su: round(
                float(np.mean([r["cosmos_value_valid"] for r in mpc_episode_results if r["suite"] == su])), 4
            )
            for su in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        },
        "mean_k4_planning_latency_ms": {
            "latchgate_step3_zero_decode_ms": round(float(np.mean([r["k4_step3_latchgate_total_ms"] for r in mpc_episode_results])), 1),
            "latchgate_shielded_value_mpc_ms": round(float(np.mean([r["k4_shielded_mpc_total_ms"] for r in mpc_episode_results])), 1),
            "cosmos_full_value_critic_ms": round(float(np.mean([r["k4_cosmos_value_total_ms"] for r in mpc_episode_results])), 1),
            "cosmos_plus_vae_vlm_critic_ms": round(
                float(np.mean([r["k4_cosmos_value_total_ms"] for r in mpc_episode_results])) + 4.0 * mean_vae_plus_dino_ms, 1
            ),
        },
        "episodes": mpc_episode_results,
    }

    study3_summary = {
        "study3a_dreamgen_synthetic_firewall": study3a_dreamgen,
        "study3b_libero_mpc_action_firewall": study3b_libero_mpc,
    }
    (cfg.results_dir / "study3_interventions.json").write_text(json.dumps(study3_summary, indent=2))
    print("[Done] All 3 studies completed and written to results/*.json!")
    return {"study1": study1_summary, "study2": study2_summary, "study3": study3_summary}
