from __future__ import annotations

import csv
from functools import lru_cache
import math
from pathlib import Path
import random
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from preprocessing.skeleton_normalization import (
    normalize_input_normalization,
    normalize_window,
)
from preprocessing.proxy_targets import (
    normalize_target_transform,
    transform_proxy_score,
)


REQUIRED_FIELDS = {
    "pair_id",
    "split",
    "pair_type",
    "reference_action",
    "candidate_action",
    "reference_subject",
    "candidate_subject",
    "reference_repetition",
    "candidate_repetition",
    "reference_phase",
    "candidate_phase",
    "reference_subject_root",
    "candidate_subject_root",
    "reference_window_path",
    "candidate_window_path",
    "reference_window_key",
    "candidate_window_key",
    "proxy_score",
}


def load_pair_rows(
    path: str | Path,
    split: str | None = None,
) -> list[dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_FIELDS - fields)
        if missing:
            raise ValueError(f"Missing pair fields: {', '.join(missing)}")
        rows = list(reader)
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def candidate_camera(row: dict[str, str]) -> str:
    path = str(row.get("candidate_window_path", "")).replace("\\", "/")
    parts = [part for part in path.split("/") if part]
    try:
        windows_index = parts.index("windows")
        camera = parts[windows_index + 2]
    except (ValueError, IndexError) as error:
        raise ValueError(f"Cannot determine candidate camera from path: {path!r}") from error
    if not camera.isdigit():
        raise ValueError(f"Invalid candidate camera in path: {path!r}")
    return camera


def reference_group(row: dict[str, str]) -> str:
    return "|".join(
        (
            row["reference_action"],
            row["reference_subject"],
            row["reference_repetition"],
            row["reference_phase"],
        )
    )


def candidate_identity(row: dict[str, str]) -> str:
    return "|".join(
        (
            row["candidate_action"],
            row["candidate_subject"],
            row["candidate_repetition"],
            row["candidate_phase"],
            row["candidate_window_path"],
            row["candidate_window_key"],
        )
    )


class ReferenceAwareBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        rows: Iterable[dict[str, str]],
        batch_size: int,
        seed: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.rows = list(rows)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch cannot be negative")
        self.epoch = epoch

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        grouped: dict[str, list[int]] = {}
        for index, row in enumerate(self.rows):
            grouped.setdefault(reference_group(row), []).append(index)

        full_batches: list[list[int]] = []
        remainders: list[list[int]] = []
        groups = sorted(grouped)
        rng.shuffle(groups)
        for group in groups:
            indices = grouped[group]
            rng.shuffle(indices)
            full_count = len(indices) // self.batch_size
            for batch_index in range(full_count):
                start = batch_index * self.batch_size
                full_batches.append(indices[start : start + self.batch_size])
            remainder = indices[full_count * self.batch_size :]
            if remainder:
                remainders.append(remainder)

        rng.shuffle(full_batches)
        remainder_batches: list[list[int]] = []
        current: list[int] = []
        for group_indices in remainders:
            offset = 0
            while offset < len(group_indices):
                capacity = self.batch_size - len(current)
                take = min(capacity, len(group_indices) - offset)
                current.extend(group_indices[offset : offset + take])
                offset += take
                if len(current) == self.batch_size:
                    remainder_batches.append(current)
                    current = []
        if current:
            remainder_batches.append(current)
        rng.shuffle(remainder_batches)
        return full_batches + remainder_batches

    def __iter__(self):
        yield from self._build_batches()

    def __len__(self) -> int:
        group_counts: dict[str, int] = {}
        for row in self.rows:
            group = reference_group(row)
            group_counts[group] = group_counts.get(group, 0) + 1
        full = sum(count // self.batch_size for count in group_counts.values())
        remaining = sum(count % self.batch_size for count in group_counts.values())
        return full + math.ceil(remaining / self.batch_size)


class Fit3DPairDataset(Dataset):
    def __init__(
        self,
        artifacts_root: str | Path,
        rows: Iterable[dict[str, str]],
        target_transform: str = "raw",
        input_normalization: str | None = "root_only",
    ) -> None:
        self.artifacts_root = Path(artifacts_root).resolve()
        self.rows = list(rows)
        self.target_transform = normalize_target_transform(target_transform)
        self.input_normalization = normalize_input_normalization(input_normalization)

    def __len__(self) -> int:
        return len(self.rows)

    @lru_cache(maxsize=256)
    def _load_npz_array(self, path: Path, key: str) -> np.ndarray:
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive:
                raise KeyError(f"Window key {key!r} not found in {path}")
            return np.asarray(archive[key], dtype=np.float32).copy()

    def _load_window(
        self,
        subject_root: str,
        window_path: str,
        window_key: str,
        phase: str,
    ) -> torch.Tensor:
        resolved = (self.artifacts_root / subject_root / window_path).resolve()
        if not resolved.is_relative_to(self.artifacts_root):
            raise ValueError(f"Window path escapes artifacts root: {resolved}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Window file not found: {resolved}")
        windows = self._load_npz_array(resolved, window_key)
        if windows.ndim != 5 or tuple(windows.shape[1:]) != (3, 64, 25, 1):
            raise ValueError(
                f"Unexpected window tensor shape in {resolved}: {windows.shape}"
            )
        phase_index = int(phase)
        if not 0 <= phase_index < windows.shape[0]:
            raise IndexError(f"Phase {phase_index} unavailable in {resolved}")
        window = windows[phase_index]
        if self.input_normalization != "root_only":
            window = normalize_window(window, self.input_normalization)
        return torch.from_numpy(window)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        raw_target = float(row["proxy_score"])
        target = transform_proxy_score(raw_target, self.target_transform)
        return {
            "reference_window": self._load_window(
                row["reference_subject_root"],
                row["reference_window_path"],
                row["reference_window_key"],
                row["reference_phase"],
            ),
            "candidate_window": self._load_window(
                row["candidate_subject_root"],
                row["candidate_window_path"],
                row["candidate_window_key"],
                row["candidate_phase"],
            ),
            "target": torch.tensor(target, dtype=torch.float32),
            "raw_target": torch.tensor(raw_target, dtype=torch.float32),
            "row_index": index,
            "pair_id": row["pair_id"],
            "pair_type": row["pair_type"],
            "action": row["candidate_action"],
            "reference_group": reference_group(row),
            "candidate_identity": candidate_identity(row),
        }
