import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


from project_paths import REPO_ROOT
DEFAULT_TEMPLATES_DIR = REPO_ROOT / "templates"
META_FILENAME = "teacher_meta.json"
FEATURE_FILENAME = "teacher_features.npy"
SKELETON_FILENAME = "teacher_skeletons.npy"
MEDIAPIPE_FILENAME = "teacher_mediapipe.npy"
TIMELINE_GLOB_PATTERNS = ("*_timeline.json", "*.timeline.json")


def resolve_repo_path(path_value: str, base_dir: Optional[Path] = None) -> Path:
    """Resolve a path stored in a template meta file to an absolute path.

    Supported forms:
    - an absolute path
    - a path relative to the template folder
    - a path relative to the repository root
    """
    raw_path = Path(path_value)
    if raw_path.is_absolute():
        return raw_path
    if base_dir is not None:
        candidate = (base_dir / raw_path).resolve()
        if candidate.exists():
            return candidate
        for parent in base_dir.resolve().parents:
            candidate = (parent / raw_path).resolve()
            if candidate.exists():
                return candidate
    return (REPO_ROOT / raw_path).resolve()


def to_repo_relative(path: Path) -> str:
    """Prefer a path relative to the repository root so template meta files stay portable."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def find_template_meta_path(template_dir: Path) -> Optional[Path]:
    """Find the meta file used by a template folder.

    Lookup order:
    1. `teacher_meta.json`
    2. `*_teacher_meta.json`
    3. any `.json` that contains a `teacher_features` field
    """
    preferred = template_dir / META_FILENAME
    if preferred.exists():
        return preferred

    teacher_meta_candidates = sorted(template_dir.glob("*_teacher_meta.json"))
    if teacher_meta_candidates:
        return teacher_meta_candidates[0]

    for candidate in sorted(template_dir.glob("*.json")):
        try:
            meta = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "teacher_features" in meta:
            return candidate
    return None


def find_action_timeline_path(template_dir: Path, meta: Optional[Dict] = None) -> Optional[Path]:
    """
    Find the multi-action timeline JSON for a routine folder.

    Search order:
    1. `action_timeline` field in meta json
    2. files matching `*_timeline.json`
    3. files matching `*.timeline.json`
    """
    if meta:
        raw_path = meta.get("action_timeline")
        if raw_path:
            path = resolve_repo_path(raw_path, base_dir=template_dir)
            if path.exists():
                return path

    for pattern in TIMELINE_GLOB_PATTERNS:
        matches = sorted(template_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def load_template_meta(template_dir: Path) -> Dict:
    """Load the template meta; return an empty dict when it does not exist."""
    meta_path = find_template_meta_path(template_dir)
    if meta_path is None:
        return {}
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    meta["_meta_path"] = str(meta_path)
    return meta


def load_action_timeline(path: Path) -> List[Dict]:
    """
    Load and validate a routine timeline JSON.

    Expected format:
    [
      {"label": "squat", "start_sec": 0.0, "end_sec": 5.0},
      ...
    ]
    """
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError(f"Timeline JSON must be a list: {path}")

    segments: List[Dict] = []
    for entry in data:
        label = entry.get("label") or entry.get("exercise_type")
        if not label:
            raise ValueError(f"Timeline entry is missing label: {entry}")
        start_sec = float(entry["start_sec"])
        end_sec = float(entry["end_sec"])
        if end_sec <= start_sec:
            raise ValueError(
                f"Invalid timeline segment for {label}: "
                f"end_sec ({end_sec}) must be > start_sec ({start_sec})."
            )
        segment = {
            "label": str(label),
            "start_sec": start_sec,
            "end_sec": end_sec,
        }
        scoring_policy = entry.get("scoring_policy")
        if scoring_policy:
            segment["scoring_policy"] = str(scoring_policy)
        segments.append(segment)

    segments.sort(key=lambda item: item["start_sec"])
    for previous, current in zip(segments, segments[1:]):
        if current["start_sec"] < previous["end_sec"]:
            raise ValueError(
                "Timeline segments overlap: "
                f"{previous['label']} [{previous['start_sec']}, {previous['end_sec']}) and "
                f"{current['label']} [{current['start_sec']}, {current['end_sec']})."
            )
    return segments


def get_template_summary(
    template_name: str,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
) -> Optional[Dict]:
    """Read the summary of one template.

    Only locates files and collects fields; `.npy` arrays are not loaded. Used for:
    - the template list in the GUI
    - listing templates on the command line
    - availability checks before the main program starts
    """
    template_dir = (templates_dir / template_name).resolve()
    if not template_dir.exists() or not template_dir.is_dir():
        return None

    meta = load_template_meta(template_dir)
    if meta.get("template_status", "ready") != "ready":
        return None
    feature_path = resolve_repo_path(
        meta.get("teacher_features", FEATURE_FILENAME),
        base_dir=template_dir,
    )
    if not feature_path.exists():
        return None

    skeleton_path = resolve_repo_path(
        meta.get("teacher_skeletons", SKELETON_FILENAME),
        base_dir=template_dir,
    )
    mediapipe_path = resolve_repo_path(
        meta.get("teacher_mediapipe", MEDIAPIPE_FILENAME),
        base_dir=template_dir,
    )
    teacher_video = meta.get("teacher_video")
    teacher_video_path = (
        resolve_repo_path(teacher_video, base_dir=template_dir)
        if teacher_video
        else None
    )
    model_checkpoint = meta.get("model_checkpoint")
    model_checkpoint_path = (
        resolve_repo_path(model_checkpoint, base_dir=template_dir)
        if model_checkpoint
        else None
    )
    timeline_path = find_action_timeline_path(template_dir, meta=meta)
    action_timeline = None
    if timeline_path is not None:
        action_timeline = load_action_timeline(timeline_path)

    return {
        "template_name": template_name,
        "template_dir": template_dir,
        "meta_path": meta.get("_meta_path"),
        "display_name": meta.get("display_name", template_name),
        "exercise_type": meta.get("exercise_type", template_name),
        "teacher_features_path": feature_path,
        "teacher_skeletons_path": skeleton_path if skeleton_path.exists() else None,
        "teacher_mediapipe_path": mediapipe_path if mediapipe_path.exists() else None,
        "teacher_video_path": (
            teacher_video_path if teacher_video_path and teacher_video_path.exists() else None
        ),
        "model_checkpoint_path": (
            model_checkpoint_path
            if model_checkpoint_path and model_checkpoint_path.exists()
            else model_checkpoint_path
        ),
        "timeline_path": timeline_path,
        "action_timeline": action_timeline,
        "scoring_policy": meta.get("scoring_policy"),
        "part_weights": meta.get("part_weights"),
        "score_profile": meta.get("score_profile", {}),
        "final_score_profile": meta.get("final_score_profile", {}),
        "structure_score_calibration": meta.get("structure_score_calibration", {}),
        "template_status": meta.get("template_status", "ready"),
        "provenance": meta.get("provenance", {}),
    }


def list_available_templates(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
) -> List[str]:
    """List the names of usable templates.

    A template is usable when:
    - it is a folder
    - its meta file can be parsed
    - its feature `.npy` exists
    """
    if not templates_dir.exists():
        return []

    names: List[str] = []
    for child in sorted(templates_dir.iterdir()):
        if not child.is_dir():
            continue
        summary = get_template_summary(child.name, templates_dir=templates_dir)
        if summary is not None:
            names.append(child.name)
    return names


def list_template_summaries(
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
) -> List[Dict]:
    """List the summaries of all usable templates."""
    summaries: List[Dict] = []
    for name in list_available_templates(templates_dir):
        summary = get_template_summary(name, templates_dir=templates_dir)
        if summary is not None:
            summaries.append(summary)
    return summaries


def load_template_bundle(
    template_name: str,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
) -> Dict:
    """Load the template bundle the main program needs.

    Reads:
    - `teacher_features.npy`
    - `teacher_skeletons.npy`
    - the scoring settings in the template meta
    """
    summary = get_template_summary(template_name, templates_dir=templates_dir)
    if summary is None:
        raise FileNotFoundError(f"Usable template not found: {template_name}")

    teacher_features = np.load(summary["teacher_features_path"])
    teacher_skeletons = (
        np.load(summary["teacher_skeletons_path"])
        if summary["teacher_skeletons_path"] is not None
        else None
    )
    teacher_mediapipe = (
        np.load(summary["teacher_mediapipe_path"])
        if summary["teacher_mediapipe_path"] is not None
        else None
    )

    return {
        "template_name": summary["template_name"],
        "template_dir": summary["template_dir"],
        "meta_path": summary["meta_path"],
        "display_name": summary["display_name"],
        "exercise_type": summary["exercise_type"],
        "teacher_video_path": summary["teacher_video_path"],
        "model_checkpoint_path": summary["model_checkpoint_path"],
        "timeline_path": summary["timeline_path"],
        "action_timeline": summary["action_timeline"],
        "scoring_policy": summary["scoring_policy"],
        "teacher_features": teacher_features,
        "teacher_skeletons": teacher_skeletons,
        "teacher_mediapipe": teacher_mediapipe,
        "part_weights": summary["part_weights"],
        "score_profile": summary["score_profile"],
        "final_score_profile": summary["final_score_profile"],
        "structure_score_calibration": summary["structure_score_calibration"],
        "template_status": summary["template_status"],
        "provenance": summary["provenance"],
    }


def write_template_meta(
    template_dir: Path,
    exercise_type: str,
    teacher_video: Optional[Path] = None,
    model_checkpoint: Optional[Path] = None,
    display_name: Optional[str] = None,
    part_weights: Optional[Dict[str, float]] = None,
    score_profile: Optional[Dict[str, float]] = None,
    final_score_profile: Optional[Dict[str, float]] = None,
    structure_score_calibration: Optional[Dict[str, float]] = None,
    template_name: Optional[str] = None,
    action_timeline: Optional[Path] = None,
    scoring_policy: Optional[str] = None,
    provenance: Optional[Dict[str, object]] = None,
) -> Path:
    """Write the meta json of a template.

    Stores:
    - teacher feature / skeleton file names
    - the original teacher video
    - the checkpoint used
    - body-part weights
    - base score weights
    - final score fusion weights
    """
    template_dir.mkdir(parents=True, exist_ok=True)
    file_stem = template_name or template_dir.name
    feature_filename = f"{file_stem}_features.npy"
    skeleton_filename = f"{file_stem}_skeletons.npy"
    mediapipe_filename = f"{file_stem}_mediapipe.npy"
    meta_filename = f"{file_stem}_teacher_meta.json"

    meta = {
        "template_id": f"{file_stem}_teacher",
        "exercise_type": exercise_type,
        "display_name": display_name or exercise_type,
        "teacher_features": to_repo_relative(template_dir / feature_filename),
        "teacher_skeletons": to_repo_relative(template_dir / skeleton_filename),
        "teacher_mediapipe": to_repo_relative(template_dir / mediapipe_filename),
        "template_status": "ready",
    }
    if teacher_video is not None:
        meta["teacher_video"] = to_repo_relative(teacher_video)
    if model_checkpoint is not None:
        meta["model_checkpoint"] = to_repo_relative(model_checkpoint)
    if action_timeline is not None:
        meta["action_timeline"] = to_repo_relative(action_timeline)
    if scoring_policy:
        meta["scoring_policy"] = str(scoring_policy)
    if part_weights:
        meta["part_weights"] = part_weights
    if score_profile:
        meta["score_profile"] = score_profile
    if final_score_profile:
        meta["final_score_profile"] = final_score_profile
    if structure_score_calibration:
        meta["structure_score_calibration"] = structure_score_calibration
    if provenance:
        meta["provenance"] = provenance

    meta_path = template_dir / meta_filename
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    return meta_path


def fit3d_repetition_bounds(teacher_video_path) -> Optional[List[int]]:
    """Annotated repetition borders for a Fit3D coach video, if available.

    Fit3D stores ``<subject>/rep_ann.json`` as ``{action: [b0, b1, ...]}`` frame
    indices; the coach video is ``<subject>/videos/<camera>/<action>.mp4``.
    Returns None for non-Fit3D videos (the runtime then segments automatically).
    """
    if not teacher_video_path:
        return None
    video = Path(teacher_video_path)
    annotation = video.parent.parent.parent / "rep_ann.json"
    if not annotation.is_file():
        return None
    try:
        bounds = json.loads(annotation.read_text(encoding="utf-8")).get(video.stem)
    except (OSError, ValueError):
        return None
    if not isinstance(bounds, list) or len(bounds) < 2:
        return None
    return [int(value) for value in bounds]
