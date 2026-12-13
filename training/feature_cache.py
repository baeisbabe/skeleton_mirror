"""Per-window encoder feature cache for frozen-encoder pairwise training.

A frozen encoder runs in eval mode, so its output for one source window and
input normalization never changes across epochs, stages or LOSO folds. The
cache stores ``PairwiseCTRGCN.encoder_features`` once per window; training then
runs only the trainable readout and head on those tensors. It is an execution
optimization: the model, loss, sampler order and checkpoints are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Iterable, Mapping

import torch
from torch.utils.data import DataLoader, Dataset

from model.pairwise import PairwiseCTRGCN
from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file
from preprocessing.proxy_targets import transform_proxy_score
from training.pairwise_data import Fit3DPairDataset, candidate_identity, reference_group


FEATURE_CACHE_SCHEMA_VERSION = 1
WindowRef = tuple[str, str, str, str]
_SIDES = ("reference", "candidate")


def window_ref(row: Mapping[str, str], side: str) -> WindowRef:
    if side not in _SIDES:
        raise ValueError(f"Unknown pair side: {side}")
    return (
        str(row[f"{side}_subject_root"]),
        str(row[f"{side}_window_path"]),
        str(row[f"{side}_window_key"]),
        str(int(row[f"{side}_phase"])),
    )


def collect_window_refs(rows: Iterable[Mapping[str, str]]) -> list[WindowRef]:
    seen: dict[WindowRef, None] = {}
    for row in rows:
        for side in _SIDES:
            seen.setdefault(window_ref(row, side), None)
    return list(seen)


@dataclass
class WindowFeatureCache:
    refs: list[WindowRef]
    features: torch.Tensor
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        if len(self.refs) != int(self.features.shape[0]):
            raise ValueError("Feature cache refs and tensor rows differ")
        self.index = {ref: position for position, ref in enumerate(self.refs)}

    def indices(self, refs: Iterable[WindowRef]) -> list[int]:
        refs = list(refs)
        missing = [ref for ref in refs if ref not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} windows missing from feature cache, e.g. {missing[0]}")
        return [self.index[ref] for ref in refs]

    def to(self, device: torch.device) -> "WindowFeatureCache":
        return WindowFeatureCache(self.refs, self.features.to(device), dict(self.metadata))


class _WindowDataset(Dataset):
    def __init__(self, source: Fit3DPairDataset, refs: list[WindowRef]) -> None:
        self.source = source
        self.refs = refs

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> torch.Tensor:
        subject_root, window_path, window_key, phase = self.refs[index]
        return self.source._load_window(subject_root, window_path, window_key, phase)


class CachedPairDataset(Fit3DPairDataset):
    """Same rows/targets as Fit3DPairDataset, but yields cache row indices."""

    def __init__(self, *args, cache: WindowFeatureCache, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.feature_cache = cache
        self.reference_indices = cache.indices(window_ref(row, "reference") for row in self.rows)
        self.candidate_indices = cache.indices(window_ref(row, "candidate") for row in self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        raw_target = float(row["proxy_score"])
        target = transform_proxy_score(raw_target, self.target_transform)
        return {
            "reference_index": self.reference_indices[index],
            "candidate_index": self.candidate_indices[index],
            "target": torch.tensor(target, dtype=torch.float32),
            "raw_target": torch.tensor(raw_target, dtype=torch.float32),
            "row_index": index,
            "pair_id": row["pair_id"],
            "pair_type": row["pair_type"],
            "action": row["candidate_action"],
            "reference_group": reference_group(row),
            "candidate_identity": candidate_identity(row),
        }


def cache_metadata(
    *,
    model: PairwiseCTRGCN,
    backbone_checkpoint: Path,
    artifacts_root: Path,
    input_normalization: str,
) -> dict[str, object]:
    return {
        "schema_version": FEATURE_CACHE_SCHEMA_VERSION,
        "encoder_arch": model.model_spec.encoder_arch,
        "readout": model.model_spec.readout,
        "backbone_checkpoint_sha256": sha256_file(backbone_checkpoint),
        "artifacts_root": str(Path(artifacts_root).resolve()),
        "input_normalization": input_normalization,
    }


def cache_path(cache_dir: Path, metadata: Mapping[str, object]) -> Path:
    name = (
        f"{metadata['encoder_arch']}_{metadata['readout']}_"
        f"{metadata['input_normalization']}_{str(metadata['backbone_checkpoint_sha256'])[:12]}.pt"
    )
    return Path(cache_dir) / name


@torch.no_grad()
def _compute_features(
    model: PairwiseCTRGCN,
    source: Fit3DPairDataset,
    refs: list[WindowRef],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    was_training = model.encoder.training
    model.encoder.eval()
    loader = DataLoader(_WindowDataset(source, refs), batch_size=batch_size, shuffle=False)
    chunks: list[torch.Tensor] = []
    try:
        for windows in loader:
            chunks.append(model.encoder_features(windows.to(device)).float().cpu())
    finally:
        model.encoder.train(was_training)
    return torch.cat(chunks, dim=0)


def load_or_build_feature_cache(
    *,
    model: PairwiseCTRGCN,
    rows: Iterable[Mapping[str, str]],
    artifacts_root: Path,
    input_normalization: str,
    backbone_checkpoint: Path,
    cache_dir: Path,
    device: torch.device,
    batch_size: int = 128,
) -> WindowFeatureCache:
    """Return a cache covering every window in ``rows``, extending the disk copy."""
    if model.model_spec.fine_tune_mode != "frozen":
        raise ValueError("Feature cache requires fine_tune_mode='frozen'")
    metadata = cache_metadata(
        model=model,
        backbone_checkpoint=backbone_checkpoint,
        artifacts_root=artifacts_root,
        input_normalization=input_normalization,
    )
    path = cache_path(cache_dir, metadata)
    refs: list[WindowRef] = []
    features: torch.Tensor | None = None
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("metadata") != metadata:
            raise RuntimeError(f"Feature cache metadata differs from this run: {path}")
        refs = [tuple(ref) for ref in payload["refs"]]
        features = payload["features"]
    known = set(refs)
    missing = [ref for ref in collect_window_refs(rows) if ref not in known]
    if missing:
        source = Fit3DPairDataset(artifacts_root, [], input_normalization=input_normalization)
        started = time.perf_counter()
        added = _compute_features(model, source, missing, device, batch_size)
        print(
            f"[FEATURE_CACHE] encoded {len(missing)} windows in "
            f"{time.perf_counter() - started:.1f}s -> {path.name}",
            flush=True,
        )
        refs = refs + missing
        features = added if features is None else torch.cat([features, added], dim=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"metadata": metadata, "refs": [list(ref) for ref in refs], "features": features}, temporary)
        os.replace(temporary, path)
        atomic_write_json(
            path.with_suffix(".json"),
            {**metadata, "windows": len(refs), "feature_shape": list(features.shape[1:])},
        )
    else:
        print(f"[FEATURE_CACHE] reused {len(refs)} windows from {path.name}", flush=True)
    assert features is not None
    return WindowFeatureCache(refs, features, metadata).to(device)
