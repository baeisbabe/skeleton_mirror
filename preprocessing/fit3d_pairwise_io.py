"""Atomic files and hash-based completion markers for Fit3D preprocessing."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        partial.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _relative_record(path: Path, base_dir: Path) -> dict[str, Any]:
    resolved = path.resolve()
    relative = resolved.relative_to(base_dir.resolve())
    return {
        "path": relative.as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def write_completion_marker(
    marker: Path,
    outputs: Iterable[Path],
    base_dir: Path,
    metadata: Mapping[str, object] | None = None,
) -> None:
    records = [_relative_record(Path(path), base_dir) for path in outputs]
    if not records:
        raise ValueError("Completion marker requires at least one output")
    atomic_write_json(
        marker,
        {
            "status": "complete",
            "metadata": dict(metadata or {}),
            "outputs": records,
        },
    )


def completion_is_valid(
    marker: Path,
    base_dir: Path,
    expected_metadata: Mapping[str, object] | None = None,
) -> bool:
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        records = payload.get("outputs")
        metadata = payload.get("metadata", {})
        if payload.get("status") != "complete":
            return False
        if not isinstance(records, list) or not records:
            return False
        if not isinstance(metadata, dict):
            return False
        if expected_metadata is not None and any(
            metadata.get(key) != value
            for key, value in expected_metadata.items()
        ):
            return False
        root = base_dir.resolve()
        for record in records:
            path = (root / record["path"]).resolve()
            path.relative_to(root)
            if not path.is_file():
                return False
            if path.stat().st_size != int(record["bytes"]):
                return False
            if sha256_file(path) != record["sha256"]:
                return False
        return True
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
