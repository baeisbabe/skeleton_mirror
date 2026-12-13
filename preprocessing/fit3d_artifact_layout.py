"""Where Fit3D builders read source windows and write derived metadata.

Legacy layout: one artifacts root holds subjects/ and metadata/ (unchanged behaviour).
Fold layout: subjects/ and the preprocess gate stay in a read-only source root,
validated with the source config; the manifest and all derived metadata live in a
fold root, and subject roles come from the fold config.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from preprocessing.fit3d_pairwise_config import PairwiseConfig


@dataclass(frozen=True)
class ArtifactLayout:
    source_root: Path
    output_root: Path
    source_config: PairwiseConfig
    is_fold: bool = False

    @property
    def metadata_root(self) -> Path:
        return self.output_root / "metadata"

    @property
    def manifest_path(self) -> Path:
        return self.metadata_root / "fit3d_windows_manifest.jsonl"

    @property
    def source_preprocess_marker(self) -> Path:
        return self.source_root / "metadata" / "preprocess.complete.json"

    @classmethod
    def legacy(cls, artifacts_root: Path, config: PairwiseConfig) -> "ArtifactLayout":
        root = Path(artifacts_root).resolve()
        return cls(root, root, config, False)

    @classmethod
    def for_fold(
        cls,
        source_root: Path,
        source_config: PairwiseConfig,
        fold_root: Path,
    ) -> "ArtifactLayout":
        from preprocessing.loso_folds import load_fold_workspace, require_outside_source

        source = Path(source_root).resolve()
        fold = Path(fold_root).resolve()
        require_outside_source(source, fold, "Fold workspace")
        payload = load_fold_workspace(fold)
        if Path(str(payload["source_root"])).resolve() != source:
            raise ValueError("Fold workspace was created from a different source root")
        return cls(source, fold, source_config, True)

    def gate(self, config: PairwiseConfig) -> Path:
        """Validate the source gate; return the manifest the builder must read."""

        from preprocessing.loso_folds import load_fold_workspace
        from preprocessing.proxy_calibration import _require_preprocess_gate

        source_manifest, _ = _require_preprocess_gate(self.source_root, self.source_config)
        if not self.is_fold:
            return source_manifest
        assignment = load_fold_workspace(self.output_root)["assignment"]
        if (
            list(config.train_subjects) != assignment["train"]
            or list(config.validation_subjects) != assignment["validation"]
            or list(config.test_subjects) != assignment["test"]
        ):
            raise ValueError("Builder fold config does not match the fold workspace")
        if config.preprocessing_contract_id != self.source_config.preprocessing_contract_id:
            raise ValueError("Builder fold config preprocessing contract differs from source")
        return self.manifest_path


def add_source_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-root",
        type=Path,
        help=(
            "Read-only source root for a LOSO fold; ARTIFACTS_ROOT is then the fold "
            "workspace and CONFIG its fold_config.json"
        ),
    )


def layout_from_cli(
    artifacts_root: Path,
    config_path: Path,
    source_root: Path | None,
) -> tuple[PairwiseConfig, "ArtifactLayout | None"]:
    """Load the builder config and, with --source-root, the matching fold layout."""

    from preprocessing.fit3d_pairwise_config import load_config
    from preprocessing.loso_folds import load_fold_workspace

    config = load_config(config_path)
    if source_root is None:
        return config, None
    payload = load_fold_workspace(artifacts_root)
    source_config = load_config(Path(str(payload["source_config"])))
    return config, ArtifactLayout.for_fold(source_root, source_config, artifacts_root)


def resolve_layout(
    artifacts_root: Path,
    config: PairwiseConfig,
    layout: ArtifactLayout | None,
) -> ArtifactLayout:
    """Legacy layout when none is given; otherwise the fold root must be artifacts_root."""

    if layout is None:
        return ArtifactLayout.legacy(artifacts_root, config)
    if Path(artifacts_root).resolve() != layout.output_root:
        raise ValueError("artifacts_root must be the layout output root")
    return layout
