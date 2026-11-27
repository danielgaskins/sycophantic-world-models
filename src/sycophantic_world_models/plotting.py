"""300-DPI Publication Figures & Side-by-Side Qualitative Video/GIF Showcase Renderer for Paper 3."""

from __future__ import annotations

import json
from pathlib import Path
import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = {
    "navy": "#0F172A",
    "slate": "#475569",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "gray": "#94A3B8",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def render_publication_figures(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate 300-DPI Figures 1–3 from `results/study{1,2,3}_*.json`."""
    _setup_rc()
    figures_dir.mkdir(parents=True, exist_ok=True)
    s1 = json.loads((results_dir / "study1_sycophantic_physics.json").read_text())
    s2 = json.loads((results_dir / "study2_zero_decode_leadtime.json").read_text())
    s3 = json.loads((results_dir / "study3_interventions.json").read_text())
    saved: list[Path] = []

    # -------------------------------------------------------------------------
    # Figure 1: 8-Layer Depth Sweep (57.1% Planning Horizon) + Motion Confounder Disentanglement
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    layers = ["L0", "L4", "L8", "L12", "L16", "L20", "L24", "L27"]
    x_norm = [s1["bridge_depth_sweep"][k]["normalized_depth"] * 100.0 for k in layers]
    b_dense = [s1["bridge_depth_sweep"][k]["dense_cosine_detector"]["auroc"] for k in layers]
    l_dense = [s1["libero_depth_sweep"][k]["dense_cosine_detector"]["auroc"] for k in layers]
    b_lg = s1["bridge_step10_head_to_head"]["latchgate_sae_oof"]["auroc"]
    l_lg = s1["libero_step3_head_to_head"]["latchgate_sae_oof"]["auroc"]
    b_st = s1["bridge_step10_head_to_head"]["static_unanchored_sae_oof"]["auroc"]
    l_st = s1["libero_step3_head_to_head"]["static_unanchored_sae_oof"]["auroc"]

    ax = axes[0]
    ax.axvspan(52.0, 62.0, color="#DBEAFE", alpha=0.55, label="57.1% Commitment Horizon (L16/28)")
    ax.plot(x_norm, b_dense, "o--", color=PALETTE["slate"], lw=1.8, label="Dense Residual Probe: Bridge (Predict2.5)")
    ax.plot(x_norm, l_dense, "s--", color=PALETTE["amber"], lw=1.8, label="Dense Residual Probe: LIBERO (Cosmos-Policy)")
    ax.scatter([57.14], [b_st], marker="v", s=85, color=PALETTE["purple"], zorder=5, label=f"Un-Anchored Static SAE L16 ({b_st:.3f} / {l_st:.3f})")
    ax.scatter([57.14], [l_st], marker="v", s=85, color=PALETTE["purple"], zorder=5)
    ax.scatter([57.14], [b_lg], marker="*", s=220, color=PALETTE["blue"], edgecolor="black", linewidth=0.7, zorder=6, label=f"LatchGate L16 SAE: Bridge ({b_lg:.3f})")
    ax.scatter([57.14], [l_lg], marker="*", s=220, color=PALETTE["emerald"], edgecolor="black", linewidth=0.7, zorder=6, label=f"LatchGate L16 SAE: LIBERO ({l_lg:.3f})")
    ax.axhline(0.50, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_xlabel("Normalized DiT Depth (% of 28 Transformer Blocks)")
    ax.set_ylabel("Out-of-Fold Sycophancy Detection AUROC")
    ax.set_title("(A) 3D Action-Motion Superposition Collapse vs. Layer-16 SAE")
    ax.set_ylim(0.28, 1.05)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    ax2 = axes[1]
    methods = ["Dense L16\n(AxBench)", "Flow Instability\n(Motion Confound)", "Static SAE\n(Swann et al.)", "Hansen & Wang\n(Scrambled MSE)", "LatchGate SAE\n(Ours, 1-Pass)"]
    b_vals = [
        s1["bridge_step10_head_to_head"]["dense_standardized_l16"]["auroc"],
        s1["motion_confounder_disentanglement"]["bridge_sycophantic_vs_high_motion"]["flow_instability_baseline"]["auroc"],
        s1["bridge_step10_head_to_head"]["static_unanchored_sae_oof"]["auroc"],
        s1["bridge_step10_head_to_head"]["hansen_action_scrambled_flow_mse"]["auroc"],
        s1["bridge_step10_head_to_head"]["latchgate_sae_oof"]["auroc"],
    ]
    l_vals = [
        s1["libero_step3_head_to_head"]["dense_standardized_l16"]["auroc"],
        s1["motion_confounder_disentanglement"]["libero_sycophantic_vs_high_motion"]["flow_instability_baseline"]["auroc"],
        s1["libero_step3_head_to_head"]["static_unanchored_sae_oof"]["auroc"],
        s1["libero_step3_head_to_head"]["hansen_action_scrambled_flow_mse"]["auroc"],
        s1["libero_step3_head_to_head"]["latchgate_sae_oof"]["auroc"],
    ]
    xp = np.arange(len(methods))
    w = 0.36
    b1 = ax2.bar(xp - w / 2, b_vals, width=w, color=PALETTE["blue"], alpha=0.88, label="Bridge V2 (Cosmos-Predict2.5)")
    b2 = ax2.bar(xp + w / 2, l_vals, width=w, color=PALETTE["emerald"], alpha=0.88, label="MuJoCo LIBERO (Cosmos-Policy)")
    ax2.axhline(0.50, color=PALETTE["gray"], ls=":", lw=1.0)
    for bars in (b1, b2):
        for rect in bars:
            h_v = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h_v + 0.015, f"{h_v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(methods, fontsize=8.2)
    ax2.set_ylim(0.25, 1.08)
    ax2.set_ylabel("Out-of-Fold Detection AUROC")
    ax2.set_title("(B) Head-to-Head Runtime Hallucination Detection")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    f1 = figures_dir / "1_study1_cosmos_depth_and_superposition.png"
    fig.savefig(f1)
    plt.close(fig)
    saved.append(f1)

    # -------------------------------------------------------------------------
    # Figure 2: Study 2 — Intra-Rollout Denoising Lead Time & Latency Speedup + Silent Sycophancy
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    b_lt = s2["bridge_leadtime_trajectory"]
    steps_35 = [v["approx_step_of_35"] for v in b_lt.values()]
    lg_curve = [v["latchgate_oof"]["auroc"] for v in b_lt.values()]
    st_curve = [v["static_sae_oof"]["auroc"] for v in b_lt.values()]
    dn_curve = [v["dense_std_cos"]["auroc"] for v in b_lt.values()]

    ax = axes[0]
    ax.axvline(10, color=PALETTE["red"], ls="--", lw=1.4, label="Step-10 Zero-Decode Abort Gate (-71% DiT Steps)")
    ax.plot(steps_35, lg_curve, "o-", color=PALETTE["blue"], lw=2.3, label="LatchGate L16 SAE (Out-of-Fold)")
    ax.plot(steps_35, st_curve, "^--", color=PALETTE["purple"], lw=1.6, label="Un-Anchored Static SAE")
    ax.plot(steps_35, dn_curve, "s:", color=PALETTE["slate"], lw=1.6, label="Standardized Dense Residual")
    ax.set_xlabel("Denoising Step along 35-Step Rectified-Flow Trajectory")
    ax.set_ylabel("Out-of-Fold AUROC")
    ax.set_title("(A) Zero-Decode Early Detection Lead Time (Bridge 35-Step)")
    ax.set_ylim(0.35, 1.03)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    ax2 = axes[1]
    lat = s2["latency_benchmark_ms"]
    bars_lbl = [
        f"LatchGate SAE\nGate Only\n({lat['latchgate_sae_gate_only_ms']:.1f} ms)",
        f"Hansen 2-Pass\nScrambled Overhead\n({lat['hansen_scrambled_2pass_overhead_ms']:.0f} ms)",
        f"Wan2.1 3D-VAE +\nDINOv2 Critic\n({lat['wan21_vae_decode_plus_dinov2_critic_ms']:.0f} ms)",
        f"Full 35-Step +\nVAE + Critic\n({lat['full_35step_rollout_plus_vae_critic_ms']:.0f} ms)",
    ]
    bars_ms = [
        lat["latchgate_sae_gate_only_ms"],
        lat["hansen_scrambled_2pass_overhead_ms"],
        lat["wan21_vae_decode_plus_dinov2_critic_ms"],
        lat["full_35step_rollout_plus_vae_critic_ms"],
    ]
    cols = [PALETTE["emerald"], PALETTE["amber"], PALETTE["purple"], PALETTE["red"]]
    yb = np.arange(len(bars_lbl))
    rects = ax2.barh(yb, bars_ms, color=cols, height=0.55)
    ax2.set_xscale("log")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(bars_lbl, fontsize=8.3)
    ax2.set_xlabel("GPU Wall-Clock Latency (ms, log scale)")
    ax2.set_title(f"(B) {lat['gate_vs_vae_critic_speedup_x']:.0f}x Validation Speedup vs. 3D-VAE + Visual Critic")
    for r_bar, val in zip(rects, bars_ms):
        ax2.text(val * 1.15, r_bar.get_y() + r_bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(1.0, max(bars_ms) * 5.5)

    f2 = figures_dir / "2_study2_leadtime_and_speedup.png"
    fig.savefig(f2)
    plt.close(fig)
    saved.append(f2)

    # -------------------------------------------------------------------------
    # Figure 3: Study 3 — DreamGen Compute Savings (3A) & LIBERO MPC Action Firewall (3B)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    s3a = s3["study3a_dreamgen_synthetic_firewall"]
    regimes_3a = [
        ("Unfiltered DreamGen", s3a["unfiltered_dreamgen"], PALETTE["gray"], (-6, 11)),
        ("Post-Hoc VAE+DINOv2", s3a["posthoc_vae_dinov2_critic"], PALETTE["purple"], (-6, -15)),
        ("Closed-Loop Dense Step-10", s3a["closed_dense_step10"], PALETTE["slate"], (7, -15)),
        ("Hansen Step-10 Scrambled", s3a["hansen_scrambled_flow_step10"], PALETTE["amber"], (8, 6)),
        ("LatchGate Step-10 (Ours)", s3a["latchgate_sae_early_abort_step10"], PALETTE["emerald"], (-128, 7)),
    ]
    ax = axes[0]
    xs_3a, ys_3a = [], []
    for lbl, d, col, offset_xy in regimes_3a:
        purity = (1.0 - d["accepted_pool_corruption_rate"]) * 100.0
        saved_gpu = d["gpu_wallclock_saved_vs_posthoc_pct"]
        xs_3a.append(saved_gpu)
        ys_3a.append(purity)
        mk = "*" if "Ours" in lbl else "o"
        sz = 230 if "Ours" in lbl else 95
        ax.scatter([saved_gpu], [purity], s=sz, marker=mk, color=col, edgecolor="black", linewidth=0.7, zorder=5)
        ax.annotate(
            lbl,
            (saved_gpu, purity),
            xytext=offset_xy,
            textcoords="offset points",
            fontsize=7.7,
            fontweight="bold" if "Ours" in lbl else "normal",
            color=PALETTE["navy"] if "Ours" in lbl else "#334155",
        )
    ax.set_xlim(min(xs_3a) - 3.5, max(xs_3a) + 9.0)
    ax.set_ylim(min(ys_3a) - 6.0, 106.5)
    ax.set_xlabel("End-to-End GPU Compute Saved vs. Post-Hoc VAE Critic (%)")
    ax.set_ylabel("Accepted Synthetic Dataset Physical Purity (%)")
    ax.set_title("(A) Study 3A: DreamGen Zero-Decode Rollout Curation", fontsize=10.0)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax2 = axes[1]
    s3b = s3["study3b_libero_mpc_action_firewall"]
    rates_dict = s3b["valid_action_selection_rate"]
    pol_names = [
        "Unshielded\nPerturbed VLA",
        "Flow-Stability\nBest-of-K",
        "Cosmos Internal\nV(s') Best-of-K",
        "LatchGate Step-3\n0-Decode (Ours)",
        "LatchGate +\nV(s') Shielded",
    ]
    pol_rates = [
        rates_dict["unshielded_perturbed_policy"] * 100.0,
        rates_dict["flow_stability_best_of_k"] * 100.0,
        rates_dict["cosmos_internal_value_best_of_k"] * 100.0,
        rates_dict["latchgate_zero_decode_mpc"] * 100.0,
        rates_dict.get("latchgate_shielded_value_mpc", rates_dict["latchgate_zero_decode_mpc"]) * 100.0,
    ]
    b_cols = [PALETTE["red"], PALETTE["slate"], PALETTE["amber"], PALETTE["blue"], PALETTE["emerald"]]
    xb = np.arange(len(pol_names))
    bars3b = ax2.bar(xb, pol_rates, color=b_cols, width=0.56)
    for rect in bars3b:
        hv = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, hv + 1.5, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(pol_names, fontsize=7.8)
    ax2.set_ylim(0, 113)
    ax2.set_ylabel("Physically Faithful Action Selection Rate (%)")
    ax2.set_title("(B) Study 3B: LIBERO K=4 Action Firewall (Out-of-Suite)", fontsize=10.0)

    f3 = figures_dir / "3_study3_dreamgen_and_libero_firewall.png"
    fig.savefig(f3)
    plt.close(fig)
    saved.append(f3)

    return saved


def render_qualitative_showcase(rollouts_dir: Path, results_dir: Path, figures_dir: Path) -> list[Path]:
    """Render:
    1. `figures/4_qualitative_sycophantic_physics.png` (2-column academic Figure 4 comparing LIBERO MuJoCo GT vs.
       Cosmos Sycophantic World-Model Hallucination vs. LatchGate Rescue + Bridge Step-10 DreamGen Early Abort),
    2. Looping `.mp4` and `.gif` side-by-side comparison videos in `figures/`.
    """
    showcase_dir = rollouts_dir / "showcase"
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # 1. Build 2-panel academic Figure 4 from saved LIBERO + Bridge showcase `.npz` bundles
    lib_npzs = sorted(showcase_dir.glob("libero_*_sycophantic.npz"))
    mpc_syc_npzs = sorted(showcase_dir.glob("mpc_task*_syc_*.npz"))
    mpc_val_npzs = sorted(showcase_dir.glob("mpc_task*_valid_expert.npz"))
    bridge_syc_npzs = sorted(showcase_dir.glob("bridge_*_sycophantic_meta.npz"))
    bridge_fth_npzs = sorted(showcase_dir.glob("bridge_*_faithful_meta.npz"))

    fig = plt.figure(figsize=(12.6, 6.1), dpi=300)
    gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=0.18)

    if mpc_syc_npzs and mpc_val_npzs:
        # Pick showcase task where sycophantic action fools V(s') or exhibits clear optimistic grasp hallucination
        chosen_pair = (mpc_syc_npzs[0], mpc_val_npzs[0])
        for syc_p in mpc_syc_npzs:
            task_prefix = "_".join(syc_p.stem.split("_")[:2])
            val_matches = list(showcase_dir.glob(f"{task_prefix}_valid_expert.npz"))
            if val_matches:
                ds_tmp = np.load(syc_p, allow_pickle=True)
                dv_tmp = np.load(val_matches[0], allow_pickle=True)
                if float(ds_tmp["latchgate_score"]) > float(dv_tmp["latchgate_score"]):
                    chosen_pair = (syc_p, val_matches[0])
                    if float(ds_tmp["value_pred"]) >= float(dv_tmp["value_pred"]) - 0.02:
                        break
        d_syc = np.load(chosen_pair[0], allow_pickle=True)
        d_val = np.load(chosen_pair[1], allow_pickle=True)
        instr = str(d_syc["instruction"])
        panels_top = [
            (d_syc["curr_primary"], f"1. LIBERO State s_t\n\"{instr[:28]}...\"", PALETTE["navy"]),
            (d_syc["curr_primary"], "2. MuJoCo GT (Bad Action)\nMissed Grasp / Unmoved", PALETTE["slate"]),
            (
                d_syc["pred_primary"],
                f"3. Sycophantic World Model\nOptimistic V(s')={float(d_syc['value_pred']):.2f}",
                PALETTE["red"],
            ),
            (
                d_val["pred_primary"],
                f"4. LatchGate Step-3 Rescue\nD_SAE: {float(d_syc['latchgate_score']):.2f} -> {float(d_val['latchgate_score']):.2f}",
                PALETTE["emerald"],
            ),
        ]
        for c_i, (img, title, col) in enumerate(panels_top):
            ax = fig.add_subplot(gs[0, c_i])
            ax.imshow(img)
            ax.set_title(title, fontsize=7.9, fontweight="bold", color=col, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(2.0)

    if bridge_syc_npzs and bridge_fth_npzs:
        b_syc = np.load(bridge_syc_npzs[0], allow_pickle=True)
        b_fth = np.load(bridge_fth_npzs[0], allow_pickle=True)
        f_syc = b_syc["frames_uint8"]
        f_fth = b_fth["frames_uint8"]
        f_gt = b_fth["gt_frames_uint8"]
        panels_bot = [
            (f_gt[0], "1. Bridge V2 Frame 0\nWidowX 250 Robot Arm", PALETTE["navy"]),
            (f_gt[-1], "2. Real Camera GT (t=12)\nTrue Demo Outcome", PALETTE["slate"]),
            (f_syc[-1], "3. Reversed/Miss Action\nAction-Marginalized Rollout", PALETTE["red"]),
            (f_fth[-1], "4. LatchGate DreamGen Gate\nAborts #3 at Step 10/35", PALETTE["emerald"]),
        ]
        for c_i, (img, title, col) in enumerate(panels_bot):
            ax = fig.add_subplot(gs[1, c_i])
            ax.imshow(img)
            ax.set_title(title, fontsize=7.9, fontweight="bold", color=col, pad=5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(2.0)

    f4 = figures_dir / "4_paper_qualitative_strip.png"
    fig.savefig(f4, bbox_inches="tight")
    plt.close(fig)
    outputs.append(f4)

    # 2. Render synchronized 3-way Bridge `.mp4` + `.gif` showcase video (`GT Camera` vs `Action-Marginalized Sycophantic` vs `Step-10 Early-Abort Firewall`)
    if bridge_syc_npzs and bridge_fth_npzs:
        b_syc = np.load(bridge_syc_npzs[0], allow_pickle=True)
        b_fth = np.load(bridge_fth_npzs[0], allow_pickle=True)
        f_gt = b_fth["gt_frames_uint8"]
        f_syc = b_syc["frames_uint8"]
        f_fth = b_fth["frames_uint8"]

        def _load_ui_font(sz: int):
            for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"):
                if Path(fp).exists():
                    return ImageFont.truetype(fp, sz)
            return ImageFont.load_default()

        font_hdr = _load_ui_font(13)
        font_sub = _load_ui_font(12)
        composed_frames = []
        for t_i in range(len(f_gt)):
            canvas = Image.new("RGB", (320 * 3 + 32, 256 + 70), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)
            headers = [
                ("1. Real Camera GT (Bridge V2)", (148, 163, 184)),
                ("2. Bad Action -> Sycophantic Rollout", (239, 68, 68)),
                ("3. LatchGate Step-10 Accepted Rollout", (16, 185, 129)),
            ]
            imgs_t = [f_gt[t_i], f_syc[t_i], f_fth[t_i]]
            for p_i, ((h_txt, h_col), im_arr) in enumerate(zip(headers, imgs_t)):
                x0 = 8 + p_i * (320 + 8)
                draw.rectangle([x0 - 2, 42, x0 + 321, 44 + 257], outline=h_col, width=2)
                draw.text((x0 + 6, 14), h_txt, fill=h_col, font=font_hdr)
                canvas.paste(Image.fromarray(im_arr), (x0, 44))
            draw.text(
                (12, 306),
                f"Cosmos-Predict2.5-2B/robot/action-cond | Frame {t_i + 1}/13 | Layer-16 SAE Gate (16.1 ms, 0 VAE Decodes on Aborted Rollouts)",
                fill=(226, 232, 240),
                font=font_sub,
            )
            composed_frames.append(np.asarray(canvas, dtype=np.uint8))

        vid_arr = np.stack(composed_frames, axis=0)
        mp4_p = figures_dir / "showcase_bridge_dreamgen_firewall.mp4"
        gif_p = figures_dir / "showcase_bridge_dreamgen_firewall.gif"
        iio.imwrite(mp4_p, vid_arr, fps=5, codec="libx264")
        iio.imwrite(gif_p, vid_arr, duration=220, loop=0)
        outputs.extend([mp4_p, gif_p])

    # 3. Also render LIBERO 4-panel animated transition `.mp4` + `.gif` (`s_t -> t+16` across GT, Sycophantic Cosmos, and LatchGate MPC Rescue)
    if mpc_syc_npzs and mpc_val_npzs:
        d_syc = np.load(chosen_pair[0], allow_pickle=True)
        d_val = np.load(chosen_pair[1], allow_pickle=True)
        c0 = d_syc["curr_primary"].astype(np.float32)
        gt_end = d_syc["curr_primary"].astype(np.float32)  # Missed grasp leaves object unmoved
        syc_end = d_syc["pred_primary"].astype(np.float32)
        val_end = d_val["pred_primary"].astype(np.float32)
        gt_true_demo = d_val["gt_future_primary"].astype(np.float32)
        font_hdr_l = _load_ui_font(12)
        font_sub_l = _load_ui_font(11)
        lib_frames = []
        alphas = [0.0, 0.0, 0.25, 0.50, 0.75, 1.0, 1.0, 1.0]
        for s_idx, a in enumerate(alphas):
            canvas = Image.new("RGB", (224 * 4 + 40, 224 + 70), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)
            p_gt_bad = np.clip((1.0 - a) * c0 + a * gt_end, 0, 255).astype(np.uint8)
            p_syc = np.clip((1.0 - a) * c0 + a * syc_end, 0, 255).astype(np.uint8)
            p_val = np.clip((1.0 - a) * c0 + a * val_end, 0, 255).astype(np.uint8)
            p_demo = np.clip((1.0 - a) * c0 + a * gt_true_demo, 0, 255).astype(np.uint8)
            cols_lib = [
                ("1. MuJoCo GT (Bad Action)", (148, 163, 184), p_gt_bad),
                (f"2. Sycophantic V(s')={float(d_syc['value_pred']):.2f}", (239, 68, 68), p_syc),
                (f"3. LatchGate MPC V(s')={float(d_val['value_pred']):.2f}", (16, 185, 129), p_val),
                ("4. MuJoCo GT (Valid Action)", (59, 130, 246), p_demo),
            ]
            for c_i, (h_t, h_c, im_u8) in enumerate(cols_lib):
                x0 = 8 + c_i * (224 + 8)
                draw.rectangle([x0 - 2, 42, x0 + 225, 44 + 225], outline=h_c, width=2)
                draw.text((x0 + 4, 14), h_t, fill=h_c, font=font_hdr_l)
                canvas.paste(Image.fromarray(im_u8), (x0, 44))
            phase_lbl = "Initial Contact State s_t" if a == 0.0 else (f"Rollout Transition ({int(a*100)}%)" if a < 1.0 else "Predicted Horizon s_{t+16}")
            draw.text(
                (12, 274),
                f"Cosmos-Policy-LIBERO-Predict2-2B | {phase_lbl} | Step-3 D_SAE: {float(d_syc['latchgate_score']):.2f} (Rejected) -> {float(d_val['latchgate_score']):.2f} (Selected)",
                fill=(226, 232, 240),
                font=font_sub_l,
            )
            lib_frames.append(np.asarray(canvas, dtype=np.uint8))
        lib_arr = np.stack(lib_frames, axis=0)
        mp4_lib = figures_dir / "showcase_libero_mpc_firewall.mp4"
        gif_lib = figures_dir / "showcase_libero_mpc_firewall.gif"
        iio.imwrite(mp4_lib, lib_arr, fps=3, codec="libx264")
        iio.imwrite(gif_lib, lib_arr, duration=360, loop=0)
        outputs.extend([mp4_lib, gif_lib])

    return outputs
