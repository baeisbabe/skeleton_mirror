from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch


from project_paths import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.template_store import (
    DEFAULT_TEMPLATES_DIR,
    FEATURE_FILENAME,
    SKELETON_FILENAME,
    find_template_meta_path,
    resolve_repo_path,
    to_repo_relative,
)
from preprocessing.template_video import extract_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild template feature/skeleton npy files while preserving existing meta scores."
    )
    parser.add_argument(
        "--templates-dir",
        default=str(DEFAULT_TEMPLATES_DIR),
        help="Root directory containing template folders.",
    )
    parser.add_argument(
        "--pairwise-checkpoint",
        required=True,
        help="Formal SkeletonGCL + Pairwise Head + SmoothL1 checkpoint.",
    )
    parser.add_argument("--pose-model", default=None)
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated template names to rebuild. Defaults to every usable template folder.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_device(raw_device: str) -> str:
    if raw_device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but torch.cuda.is_available() is false.")
        return "cuda"
    if raw_device == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_only(raw_value: Optional[str]) -> Optional[set[str]]:
    if raw_value is None or not raw_value.strip():
        return None
    return {item.strip() for item in raw_value.split(",") if item.strip()}


def iter_template_dirs(templates_dir: Path, only: Optional[set[str]]) -> Iterable[Path]:
    for child in sorted(templates_dir.iterdir()):
        if not child.is_dir():
            continue
        if only is not None and child.name not in only:
            continue
        yield child


def load_meta(meta_path: Path) -> Dict:
    with meta_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_meta(meta_path: Path, meta: Dict) -> None:
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def default_feature_path(template_dir: Path) -> Path:
    return template_dir / f"{template_dir.name}_features.npy"


def default_skeleton_path(template_dir: Path) -> Path:
    return template_dir / f"{template_dir.name}_skeletons.npy"


def infer_skeleton_path(feature_path: Path, template_dir: Path) -> Path:
    if "features" in feature_path.name:
        return feature_path.with_name(feature_path.name.replace("features", "skeletons"))
    return default_skeleton_path(template_dir)


def rebuild_template(template_dir: Path, checkpoint_path: Path, device: str, pose_model: str | None = None) -> Optional[dict]:
    meta_path = find_template_meta_path(template_dir)
    if meta_path is None:
        print(f"Skip {template_dir.name}: no template meta")
        return None

    meta = load_meta(meta_path)
    teacher_video = meta.get("teacher_video")
    if not teacher_video:
        print(f"Skip {template_dir.name}: teacher_video is not defined")
        return None

    video_path = resolve_repo_path(teacher_video, base_dir=template_dir)
    if not video_path.exists():
        print(f"Skip {template_dir.name}: teacher video not found: {video_path}")
        return None

    feature_path = resolve_repo_path(
        meta.get("teacher_features", str(default_feature_path(template_dir))),
        base_dir=template_dir,
    )
    skeleton_path = resolve_repo_path(
        meta.get("teacher_skeletons", str(infer_skeleton_path(feature_path, template_dir))),
        base_dir=template_dir,
    )

    print(f"Rebuilding {template_dir.name}")
    print(f"  video: {video_path}")
    print(f"  features: {feature_path}")
    print(f"  checkpoint: {checkpoint_path}")
    provenance = extract_video(
        video_path=str(video_path),
        output_path=str(feature_path),
        device=device,
        pairwise_checkpoint=str(checkpoint_path),
        pose_model=pose_model,
    )

    meta["teacher_features"] = to_repo_relative(feature_path)
    meta["teacher_skeletons"] = to_repo_relative(skeleton_path)
    mediapipe_path = feature_path.with_name(
        feature_path.name.replace("features", "mediapipe")
    )
    meta["teacher_mediapipe"] = to_repo_relative(mediapipe_path)
    meta["model_checkpoint"] = to_repo_relative(checkpoint_path)
    meta["template_status"] = "ready"
    meta["provenance"] = provenance
    write_meta(meta_path, meta)

    return {
        "template": template_dir.name,
        "meta": str(meta_path),
        "feature": str(feature_path),
        "skeleton": str(skeleton_path),
        "mediapipe": str(mediapipe_path),
        "video": str(video_path),
    }


def main() -> None:
    args = parse_args()
    templates_dir = Path(args.templates_dir).resolve()
    checkpoint_path = Path(args.pairwise_checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    only = parse_only(args.only)
    device = resolve_device(args.device)
    rebuilt = []
    for template_dir in iter_template_dirs(templates_dir, only):
        result = rebuild_template(
            template_dir=template_dir,
            checkpoint_path=checkpoint_path,
            device=device,
            pose_model=args.pose_model,
        )
        if result is not None:
            rebuilt.append(result)

    print(f"Rebuilt templates: {len(rebuilt)}")
    for result in rebuilt:
        print(f"  {result['template']}: {result['feature']}")


if __name__ == "__main__":
    main()
