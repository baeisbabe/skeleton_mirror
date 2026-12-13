import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.template_store import DEFAULT_TEMPLATES_DIR, write_template_meta
from preprocessing.template_video import extract_video


DEFAULT_SCORE_PROFILE = {
    "cos_pool": 0.0,
    "cos_frame": 0.5,
    "part_weighted": 0.5,
}

DEFAULT_FINAL_SCORE_PROFILE = {
    "base_score": 0.60,
    "structure_score": 0.40,
}

SCORING_POLICIES = ("strict_strength", "relaxed_cardio")

PART_WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "default": {
        "spine": 0.20,
        "left_arm": 0.20,
        "right_arm": 0.20,
        "left_leg": 0.20,
        "right_leg": 0.20,
    },
    "squat": {
        "spine": 0.25,
        "left_arm": 0.10,
        "right_arm": 0.10,
        "left_leg": 0.275,
        "right_leg": 0.275,
    },
}


def parse_args() -> argparse.Namespace:
    """Build a single-exercise teacher template.

    Extracts from the input video:
    - `*_features.npy`
    - `*_skeletons.npy`
    - `*_mediapipe.npy`
    - `*_teacher_meta.json`
    """
    parser = argparse.ArgumentParser(
        description="Build a teacher template from a single-action or routine reference video."
    )
    parser.add_argument("--video", required=True, help="Path to the teacher video clip.")
    parser.add_argument(
        "--exercise",
        required=True,
        help="Exercise type, for example squat or lunge.",
    )
    parser.add_argument(
        "--template-name",
        help="Folder name under templates/. Defaults to the exercise name.",
    )
    parser.add_argument(
        "--display-name",
        help="Optional UI label. Defaults to the exercise name.",
    )
    parser.add_argument(
        "--timeline-json",
        help=(
            "Optional routine timeline JSON. "
            "Use this for multi-action teacher videos."
        ),
    )
    parser.add_argument(
        "--templates-dir",
        default=str(DEFAULT_TEMPLATES_DIR),
        help="Root directory for exercise templates.",
    )
    parser.add_argument(
        "--part-profile",
        choices=sorted(PART_WEIGHT_PRESETS.keys()),
        default="default",
        help="Preset body-part weights to store in template meta.",
    )
    parser.add_argument(
        "--scoring-policy",
        choices=SCORING_POLICIES,
        default="strict_strength",
        help="Template-level scoring policy.",
    )
    parser.add_argument(
        "--pairwise-checkpoint",
        required=True,
        help="Formal SkeletonGCL + Pairwise Head + SmoothL1 checkpoint.",
    )
    parser.add_argument("--pose-model", default=None)
    return parser.parse_args()


def select_part_weights(profile_name: str) -> Optional[Dict[str, float]]:
    """Choose default body-part weights by exercise type.

    Only a few presets are built in; finer weights can be set directly in the template meta.
    """
    return PART_WEIGHT_PRESETS.get(profile_name)


def main() -> None:
    """Build the template cache under `templates/<template_name>/`.

    Entry point for creating coach (standard movement) templates.
    """
    args = parse_args()
    video_path = Path(args.video).resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    templates_dir = Path(args.templates_dir).resolve()
    template_name = args.template_name or args.exercise
    template_dir = templates_dir / template_name
    template_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = Path(args.timeline_json).resolve() if args.timeline_json else None
    if timeline_path is not None and not timeline_path.exists():
        raise SystemExit(f"Timeline JSON not found: {timeline_path}")

    feature_output = template_dir / f"{template_name}_features.npy"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairwise_checkpoint = Path(args.pairwise_checkpoint).resolve()

    print(f"Building template '{template_name}' from {video_path}")
    print(f"Using device: {device}")
    print(f"Using checkpoint: {pairwise_checkpoint}")

    provenance = extract_video(
        str(video_path),
        str(feature_output),
        device=device,
        pairwise_checkpoint=str(pairwise_checkpoint),
        pose_model=args.pose_model,
    )

    meta_path = write_template_meta(
        template_dir=template_dir,
        exercise_type=args.exercise,
        teacher_video=video_path,
        model_checkpoint=pairwise_checkpoint,
        display_name=args.display_name or args.exercise,
        part_weights=select_part_weights(args.part_profile),
        score_profile=DEFAULT_SCORE_PROFILE,
        final_score_profile=DEFAULT_FINAL_SCORE_PROFILE,
        template_name=template_name,
        action_timeline=timeline_path,
        scoring_policy=args.scoring_policy,
        provenance=provenance,
    )
    print(f"Template metadata saved to: {meta_path}")
    print(f"Feature output saved to: {feature_output}")
    print(f"Skeleton output saved to: {template_dir / f'{template_name}_skeletons.npy'}")
    print(f"MediaPipe output saved to: {template_dir / f'{template_name}_mediapipe.npy'}")


if __name__ == "__main__":
    main()
