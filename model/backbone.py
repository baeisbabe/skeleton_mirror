from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional



from project_paths import REPO_ROOT

# The CTR-GCN network itself is third-party code loaded from SkeletonGCL by
# model/ctrgcn_features.py (see README); this module only builds and loads it.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_CHECKPOINT = REPO_ROOT / "checkpoints" / "ctrgcn_ntu_xsub.pt"
LEGACY_BASE_CHECKPOINT = REPO_ROOT / "ctrgcn_ntu_xsub.pt"
NTU_SKELETONGCL_BEST_CHECKPOINT = REPO_ROOT / "checkpoints" / "ctrgcn_ntu_skeletongcl_best.pt"
NTU_SKELETONGCL_CHECKPOINT = REPO_ROOT / "checkpoints" / "ctrgcn_ntu_skeletongcl.pt"


def find_latest_skeletongcl_checkpoint() -> Optional[Path]:
    """Find the latest SkeletonGCL training result under checkpoints/.
    Any file matching `ctrgcn_fit3d_skeletongcl*.pt` is a candidate.
    """
    checkpoint_dir = REPO_ROOT / "checkpoints"
    candidates = [
        path
        for path in sorted(checkpoint_dir.glob("ctrgcn_fit3d*skeletongcl*.pt"))
        if "smoke" not in path.stem.lower() and "test" not in path.stem.lower()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def find_latest_ntu_skeletongcl_checkpoint() -> Optional[Path]:
    """
    Find the newest NTUGBD-trained SkeletonGCL base checkpoint.
    """
    if NTU_SKELETONGCL_BEST_CHECKPOINT.exists():
        return NTU_SKELETONGCL_BEST_CHECKPOINT
    if NTU_SKELETONGCL_CHECKPOINT.exists():
        return NTU_SKELETONGCL_CHECKPOINT

    checkpoint_dir = REPO_ROOT / "checkpoints"
    candidates = [
        path
        for path in sorted(checkpoint_dir.glob("ctrgcn_ntu_skeletongcl*.pt"))
        if "smoke" not in path.stem.lower() and "test" not in path.stem.lower()
    ]
    if not candidates:
        return None
    best_candidates = [path for path in candidates if path.stem.endswith("_best")]
    if best_candidates:
        return max(best_candidates, key=lambda path: path.stat().st_mtime)
    return max(candidates, key=lambda path: path.stat().st_mtime)


def get_base_checkpoint() -> Path:
    """Return the NTU CTR-GCN baseline checkpoint used for inference."""
    if BASE_CHECKPOINT.exists():
        return BASE_CHECKPOINT
    return LEGACY_BASE_CHECKPOINT


def resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (REPO_ROOT / path).resolve()








def resolve_model_checkpoint(
    checkpoint_path: Optional[str] = None,
    prefer_finetuned: bool = False,
) -> Path:
    """Decide which checkpoint to load.

    Rules:
    1. If `checkpoint_path` is given, use it.
    2. If `prefer_finetuned=True`:
       - first the latest Fit3D SkeletonGCL checkpoint
       - then the NTU SkeletonGCL checkpoint
    3. Otherwise fall back to the base `ctrgcn_ntu_xsub.pt`.
    """
    if checkpoint_path and checkpoint_path.strip().lower() != "auto":
        return resolve_repo_path(checkpoint_path)

    if prefer_finetuned:
        latest_fit3d = find_latest_skeletongcl_checkpoint()
        if latest_fit3d is not None:
            return latest_fit3d.resolve()

    latest_ntu = find_latest_ntu_skeletongcl_checkpoint()
    if latest_ntu is not None:
        return latest_ntu.resolve()

    return get_base_checkpoint().resolve()


def get_recommended_inference_checkpoint() -> Path:
    """Default checkpoint for inference and template building.
    Priority: Fit3D SkeletonGCL > NTU SkeletonGCL > baseline.
    """
    latest_fit3d = find_latest_skeletongcl_checkpoint()
    if latest_fit3d is not None:
        return latest_fit3d.resolve()

    latest_ntu = find_latest_ntu_skeletongcl_checkpoint()
    if latest_ntu is not None:
        return latest_ntu.resolve()

    return get_base_checkpoint().resolve()


def build_ctrgcn_model(
    num_class: int = 60,
    num_person: int = 1,
    in_channels: int = 3,
) -> Model:
    """Build the SkeletonGCL / CTR-GCN backbone.

    Notes:
    - during training `forward()` returns `(classification_logits, graph_vector)`
    - the scoring system needs the 256-D feature and must use `extract_feature()`
    """
    from model.ctrgcn_features import build_feature_ctrgcn

    return build_feature_ctrgcn(
        num_class=num_class,
        num_point=25,
        num_person=num_person,
        graph="graph.ntu_rgb_d.Graph",
        graph_args={"labeling_mode": "spatial"},
        in_channels=in_channels,
    )


ENCODER_ARCHS = ("ctrgcn", "agcn")


def normalize_encoder_arch(name: str | None) -> str:
    """Missing values mean the legacy CTR-GCN encoder."""

    value = "ctrgcn" if name is None else str(name)
    if value not in ENCODER_ARCHS:
        raise ValueError(f"Unknown encoder arch: {value}; expected one of {ENCODER_ARCHS}")
    return value


def build_encoder(
    encoder_arch: str | None = "ctrgcn",
    num_class: int = 60,
    num_person: int = 1,
    in_channels: int = 3,
):
    """Build a SkeletonGCL-compatible encoder (CTR-GCN or 2s-AGCN joint stream)."""

    arch = normalize_encoder_arch(encoder_arch)
    if arch == "ctrgcn":
        return build_ctrgcn_model(
            num_class=num_class, num_person=num_person, in_channels=in_channels
        )
    raise NotImplementedError("The 2s-AGCN encoder (encoder comparison only) is not included in this repository.")
    from model.agcn import Model as AGCNModel  # noqa: F401  (development repository only)

    return AGCNModel(
        num_class=num_class,
        num_point=25,
        num_person=num_person,
        graph="graph.ntu_rgb_d.Graph",
        graph_args={"labeling_mode": "spatial"},
        in_channels=in_channels,
    )


def _trim_two_person_batchnorm(state_dict: dict) -> None:
    """Trim two-person NTU pretrained weights to a single-person version.

    The original NTU checkpoints use:
    - 25 joints
    - 3 channels
    - 2 persons

    so `data_bn` has 25 * 3 * 2 = 150 entries. This project uses single-person input,
    so it is trimmed to 75.
    """
    if "data_bn.weight" not in state_dict:
        return
    if state_dict["data_bn.weight"].shape[0] != 150:
        return

    print("Detected two-person model weights; trimming data_bn for single-person input...")
    for key in ("data_bn.weight", "data_bn.bias", "data_bn.running_mean", "data_bn.running_var"):
        state_dict[key] = state_dict[key][:75]


def _drop_shape_mismatched_keys(model: torch.nn.Module, state_dict: dict) -> dict:
    """Drop weights whose shapes do not match.

    Typical case:
    - the checkpoint was trained for 60-class action recognition
    - the current model has a different number of classes
    - so `fc.weight` / `fc.bias` shapes differ
    """
    model_state = model.state_dict()
    cleaned = {}
    removed = []

    for key, value in state_dict.items():
        if key not in model_state:
            continue
        if model_state[key].shape != value.shape:
            removed.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        cleaned[key] = value

    for key, old_shape, new_shape in removed:
        print(f"Skip mismatched weight: {key} checkpoint={old_shape} model={new_shape}")
    return cleaned


def load_ctrgcn_weights(
    model: Model,
    checkpoint_path: str,
    device: str = "cpu",
) -> Path:
    """Load a checkpoint into the current CTR-GCN model.

    Supports:
    - a plain state_dict
    - `model_state_dict`
    - `backbone_state_dict`
    """
    import torch

    resolved_checkpoint = resolve_model_checkpoint(checkpoint_path)
    if not resolved_checkpoint.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {resolved_checkpoint}")

    try:
        checkpoint = torch.load(
            str(resolved_checkpoint),
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(str(resolved_checkpoint), map_location=device)
    if isinstance(checkpoint, dict):
        if "backbone_state_dict" in checkpoint:
            state_dict = checkpoint["backbone_state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    _trim_two_person_batchnorm(state_dict)
    state_dict = _drop_shape_mismatched_keys(model, state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.loaded_checkpoint = str(resolved_checkpoint)
    return resolved_checkpoint


def get_model(
    device: str = "cuda",
    checkpoint_path: Optional[str] = None,
    num_class: int = 60,
    num_person: int = 1,
) -> Model:
    """Build and load a usable SkeletonGCL / CTR-GCN model.

    During training:
    - `model(x)` returns `(logits, graph_vector)`

    For scoring and feature extraction:
    - call `extract_feature(model, x)` to get the 256-D backbone feature
    """
    import torch

    model = build_ctrgcn_model(
        num_class=num_class,
        num_person=num_person,
        in_channels=3,
    )

    resolved_checkpoint = load_ctrgcn_weights(
        model=model,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
    else:
        model = model.cpu()

    model.eval()
    model.loaded_checkpoint = str(resolved_checkpoint)
    return model


def extract_feature(model: Model, windows: torch.Tensor) -> torch.Tensor:
    """Extract the 256-D backbone feature from the current CTR-GCN / SkeletonGCL model.

    This is the entry point for scoring and feature extraction, because `forward()` used in
    training no longer returns a plain embedding.
    """
    if hasattr(model, "extract_feature"):
        return model.extract_feature(windows)
    return model(windows)

# Exports for the legacy my_utils compatibility module.
from preprocessing.skeleton_conversion import (mediapipe_landmarks_to_ntu, mediapipe_landmarks_to_array, mediapipe_to_ntu)
