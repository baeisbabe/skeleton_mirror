"""Leave-one-subject-out fold assignments and read-only-source fold workspaces.

A fold workspace holds only fold metadata: a fold config (source config with the
subject split replaced), a manifest whose rows differ from the source manifest
only in ``split``, and ``fold.json`` pinning the source hashes. Subject windows
stay in the source root and are never copied or modified.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Sequence
import uuid

from preprocessing.fit3d_pairwise_config import load_config
from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file


FOLD_SCHEMA_VERSION = "fit3d_loso_fold_v1"
MANIFEST_NAME = "fit3d_windows_manifest.jsonl"
SPLIT_NAME = "fit3d_pairwise_subject_split.json"


@dataclass(frozen=True)
class FoldAssignment:
    index: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
        }


def loso_fold_assignments(subjects: Sequence[str]) -> tuple[FoldAssignment, ...]:
    """Fold k: test=S[k], validation=S[(k+1) mod n], train=the rest (order kept)."""

    ordered = tuple(str(subject) for subject in subjects)
    if len(ordered) != len(set(ordered)):
        raise ValueError("LOSO subjects must be unique")
    if len(ordered) < 3:
        raise ValueError("LOSO needs at least three subjects (train, validation, test)")
    count = len(ordered)
    folds = []
    for index, test in enumerate(ordered):
        validation = ordered[(index + 1) % count]
        train = tuple(s for s in ordered if s not in {test, validation})
        folds.append(FoldAssignment(index, train, (validation,), (test,)))
    return tuple(folds)


def require_outside_source(source_root: Path, other: Path, label: str) -> None:
    """The read-only source root and any LOSO output must not contain each other."""

    source = Path(source_root).resolve()
    target = Path(other).resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError(
            f"{label} must be outside the read-only source root and must not contain it: "
            f"{target} vs source root {source}"
        )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _fold_paths(fold_root: Path) -> dict[str, Path]:
    return {
        "fold": fold_root / "fold.json",
        "config": fold_root / "fold_config.json",
        "manifest": fold_root / "metadata" / MANIFEST_NAME,
        "split": fold_root / "metadata" / SPLIT_NAME,
    }


def _source_hashes(source_root: Path, source_config_path: Path) -> dict[str, str]:
    metadata = source_root / "metadata"
    return {
        "source_config_sha256": sha256_file(source_config_path),
        "source_manifest_sha256": sha256_file(metadata / MANIFEST_NAME),
        "source_preprocess_marker_sha256": sha256_file(
            metadata / "preprocess.complete.json"
        ),
    }


def write_fold_workspace(
    source_root: Path,
    source_config_path: Path,
    fold: FoldAssignment,
    fold_root: Path,
) -> dict[str, object]:
    """Validate the source gate and publish (or confirm) one fold workspace."""

    # Imported here: proxy_calibration imports the config module, not this one.
    from preprocessing.proxy_calibration import _require_preprocess_gate

    source_root = Path(source_root).resolve()
    source_config_path = Path(source_config_path).resolve()
    fold_root = Path(fold_root).resolve()
    require_outside_source(source_root, fold_root, "Fold workspace")
    source_config = load_config(source_config_path)
    if set(fold.train + fold.validation + fold.test) != set(source_config.all_subjects):
        raise ValueError("Fold subjects must be exactly the source config subjects")
    manifest_path, _ = _require_preprocess_gate(source_root, source_config)

    source_payload = json.loads(source_config_path.read_text(encoding="utf-8"))
    fold_payload = dict(source_payload)
    fold_payload["subjects"] = {
        "train": list(fold.train),
        "validation": list(fold.validation),
        "test": list(fold.test),
    }
    fold_config_text = json.dumps(fold_payload, indent=2, sort_keys=True) + "\n"
    role = {
        subject: name
        for name, members in fold_payload["subjects"].items()
        for subject in members
    }
    lines = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["split"] = role[str(row["subject"])]
        lines.append(json.dumps(row, sort_keys=True) + "\n")
    manifest_text = "".join(lines)

    paths = _fold_paths(fold_root)
    if paths["fold"].exists():
        existing = load_fold_workspace(fold_root)
        if (
            existing.get("assignment") != fold.to_dict()
            or existing.get("source_root") != str(source_root)
            or existing.get("source_config") != str(source_config_path)
        ):
            raise ValueError(
                f"Fold workspace already exists with a different assignment or source: {fold_root}"
            )
        return existing

    _atomic_write_text(paths["config"], fold_config_text)
    load_config(paths["config"])
    _atomic_write_text(paths["manifest"], manifest_text)
    atomic_write_json(paths["split"], fold_payload["subjects"])
    payload: dict[str, object] = {
        "schema_version": FOLD_SCHEMA_VERSION,
        "assignment": fold.to_dict(),
        "source_root": str(source_root),
        "source_config": str(source_config_path),
        **_source_hashes(source_root, source_config_path),
        "fold_config_sha256": sha256_file(paths["config"]),
        "fold_manifest_sha256": sha256_file(paths["manifest"]),
        "fold_split_sha256": sha256_file(paths["split"]),
    }
    atomic_write_json(paths["fold"], payload)
    return payload


def load_fold_workspace(fold_root: Path) -> dict[str, object]:
    """Read fold.json and verify source and fold files still match its hashes."""

    paths = _fold_paths(Path(fold_root).resolve())
    if not paths["fold"].is_file():
        raise ValueError(f"Fold workspace is missing fold.json: {fold_root}")
    payload = json.loads(paths["fold"].read_text(encoding="utf-8"))
    if payload.get("schema_version") != FOLD_SCHEMA_VERSION:
        raise ValueError("Unknown fold workspace schema")
    source_root = Path(str(payload["source_root"]))
    source_config = Path(str(payload["source_config"]))
    try:
        current = _source_hashes(source_root, source_config)
    except OSError as exc:
        raise ValueError(f"Fold source is unreadable: {exc}") from exc
    for key, value in current.items():
        if payload.get(key) != value:
            raise ValueError(f"Fold source changed since workspace creation: {key}")
    for key, name in (
        ("fold_config_sha256", "config"),
        ("fold_manifest_sha256", "manifest"),
        ("fold_split_sha256", "split"),
    ):
        if not paths[name].is_file() or sha256_file(paths[name]) != payload.get(key):
            raise ValueError(f"Fold workspace file changed or missing: {paths[name]}")
    return payload
