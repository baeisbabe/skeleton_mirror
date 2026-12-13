"""Unified Fitness Mirror application entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.ui import launch_app
from app.template_store import list_template_summaries


REPO_ROOT = Path(__file__).resolve().parent
# Adopted model (tag best-pre-m1): CTR-GCN + body_scale_v2, single-stage SmoothL1 beta 0.02,
# LOSO fold 0 (s03 held out); not retrained on all 8 subjects. Not tracked; see README.
DEFAULT_PAIRWISE_CHECKPOINT = (
    REPO_ROOT / "results" / "fit3d" / "loso" / "ctrgcn_v2_r2_beta002" / "fold_0"
    / "body_scale_v2" / "pairwise_smoothl1" / "best.pt"
)
DEFAULT_TEMPLATES_DIR = REPO_ROOT / "templates" / "temporal_4bin_directional_frozen"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open the unified one-to-four participant Fitness Mirror UI."
    )
    parser.add_argument(
        "--pairwise-checkpoint",
        default=str(DEFAULT_PAIRWISE_CHECKPOINT),
        help="Pairwise checkpoint (body_scale_v2 or root_only CTR-GCN); default = adopted best-pre-m1 model.",
    )
    parser.add_argument(
        "--pose-model",
        default=None,
        help="MediaPipe PoseLandmarker .task file (downloads the full model when omitted).",
    )
    parser.add_argument("--templates-dir", default=str(DEFAULT_TEMPLATES_DIR))
    parser.add_argument("--list-templates", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    templates_dir = Path(args.templates_dir).resolve()
    if args.list_templates:
        for summary in list_template_summaries(templates_dir):
            print(f"{summary['template_name']}\t{summary['display_name']}")
        return
    launch_app(
        Path(args.pairwise_checkpoint).resolve(),
        Path(args.pose_model).resolve() if args.pose_model else None,
        templates_dir,
    )


if __name__ == "__main__":
    main()
