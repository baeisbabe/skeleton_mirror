"""Repository-relative paths shared by application, research and CLI modules."""
from pathlib import Path
import hashlib
import os
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parent


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def artifact_path(root: Path, relative: str) -> Path:
    """Resolve a manifest path, rejecting escapes and Windows reparse points."""
    root = root.resolve()
    value = Path(relative)
    if value.is_absolute() or value.drive or not value.parts or '..' in value.parts:
        raise ValueError(f'Invalid artifact path: {relative}')
    path = root / value
    current = root
    for part in value.parts:
        current = current / part
        if current.exists() or current.is_symlink():
            attributes = getattr(os.lstat(current), 'st_file_attributes', 0)
            if current.is_symlink() or attributes & 0x400:
                raise ValueError(f'Reparse point is not an artifact directory: {current}')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Artifact escapes root: {relative}')
    return path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_moved_path(original: Path, manifest: Mapping[str, object]) -> Path:
    """Resolve an immutable historical file through a verified relocation map."""
    original = Path(original).resolve()
    if original.exists():
        return original
    root = Path(str(manifest['root'])).resolve()
    if not original.is_relative_to(root):
        raise ValueError('Historical path is outside the manifest root')
    matches = []
    for entry in manifest['entries']:
        if entry.get('status') != 'moved':
            continue
        source = artifact_path(root, entry['source'])
        if original.is_relative_to(source):
            relative = original.relative_to(source).as_posix() if original != source else '.'
            destination = artifact_path(root, entry['destination'])
            expected = entry['files'].get(relative)
            target = destination / relative
            if expected is None or not target.is_file():
                raise FileNotFoundError(original)
            artifact_path(root, target.relative_to(root).as_posix())
            if not expected.get('sha256') or file_sha256(target) != expected['sha256']:
                raise ValueError(f'Relocated artifact hash mismatch: {target}')
            matches.append(target)
    if len(matches) > 1:
        raise ValueError('Ambiguous artifact mapping')
    if not matches:
        raise FileNotFoundError(original)
    return matches[0]
