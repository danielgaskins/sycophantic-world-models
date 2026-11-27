"""Command-line interface for `sycophantic-world-models`."""

from __future__ import annotations

import argparse
import torch

from .config import WorldModelExperimentConfig
from .pipeline import run_all_studies
from .plotting import render_publication_figures, render_qualitative_showcase
from .rich_showcase import generate_rich_showcase_data, render_rich_showcase_media


def main() -> None:
    parser = argparse.ArgumentParser(description="Sycophantic Physics in Embodied World Models CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-all", help="Execute Studies 1, 2, and 3 + render figures and showcase media")
    p_run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    p_fig = sub.add_parser("render-figures", help="Render 300-DPI figures and showcase media from results/ & rollouts/")

    p_rich = sub.add_parser("build-rich-showcase", help="Generate multi-chunk Bridge + stepped MuJoCo LIBERO showcase videos")
    p_rich.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_rich.add_argument("--render-only", action="store_true", help="Re-render videos/strip from cached rich_showcase_bundle.npz")

    args = parser.parse_args()
    cfg = WorldModelExperimentConfig()

    if args.cmd == "run-all":
        run_all_studies(cfg, device=args.device)
        figs = render_publication_figures(cfg.results_dir, cfg.figures_dir)
        media = render_qualitative_showcase(cfg.rollouts_dir, cfg.results_dir, cfg.figures_dir)
        print("Rendered figures & media:", [str(p) for p in figs + media])
    elif args.cmd == "render-figures":
        figs = render_publication_figures(cfg.results_dir, cfg.figures_dir)
        bundle = cfg.rollouts_dir / "showcase" / "rich_showcase_bundle.npz"
        if bundle.exists():
            media = render_rich_showcase_media(bundle, cfg.figures_dir)
        else:
            media = render_qualitative_showcase(cfg.rollouts_dir, cfg.results_dir, cfg.figures_dir)
        print("Rendered figures & media:", [str(p) for p in figs + media])
    elif args.cmd == "build-rich-showcase":
        bundle = cfg.rollouts_dir / "showcase" / "rich_showcase_bundle.npz"
        if not args.render_only:
            bundle = generate_rich_showcase_data(cfg, device=args.device)
        media = render_rich_showcase_media(bundle, cfg.figures_dir)
        print("Rendered rich showcase media:", [str(p) for p in media])


if __name__ == "__main__":
    main()
