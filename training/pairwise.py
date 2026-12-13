from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.fit3d_pairwise_io import atomic_write_json, sha256_file
from preprocessing.skeleton_normalization import (
    INPUT_NORMALIZATIONS,
    normalize_input_normalization,
)
from training.pairwise_data import (
    Fit3DPairDataset,
    ReferenceAwareBatchSampler,
    candidate_camera,
    load_pair_rows,
)
from model.backbone import normalize_encoder_arch
from model.losses.pairwise import (
    APPROVED_LAMBDA_RANK,
    APPROVED_SMOOTH_L1_BETAS,
    PairwiseObjective,
)
from model.pairwise import (
    PairwiseCTRGCN,
    PairwiseModelSpec,
    build_pairwise_model,
    load_compatible_backbone,
)
from preprocessing.proxy_targets import (
    TARGET_TRANSFORMS,
    normalize_target_transform,
)
from evaluation.metrics import grouped_spearman, regression_metrics
from training.conditions import CONDITIONS, ConditionSpec
from training.feature_cache import (
    CachedPairDataset,
    WindowFeatureCache,
    load_or_build_feature_cache,
)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 32
    stage1_epochs: int = 5
    stage2_max_epochs: int = 25
    encoder_lr: float = 1e-5
    readout_lr: float = 1e-4
    head_lr: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 5
    num_workers: int = 0
    maximum_batches_per_epoch: int | None = None
    lambda_rank: float = 0.0
    selection_metric: str = "validation_front_mae"
    readout: str = "temporal_4bin_v1"
    pairwise_head: str = "directional_v1"
    fine_tune_mode: str = "last2"
    temporal_bins: int = 4
    target_transform: str = "raw"
    input_normalization: str = "root_only"
    encoder_arch: str = "ctrgcn"
    # Added 2026-12 (default reproduces every earlier run; see LEGACY_TRAINING_DEFAULTS).
    smooth_l1_beta: float = 0.1

    def __post_init__(self) -> None:
        if self.smooth_l1_beta not in APPROVED_SMOOTH_L1_BETAS:
            raise ValueError(f"smooth_l1_beta must be one of {APPROVED_SMOOTH_L1_BETAS}")
        if self.stage1_epochs < 0 or self.stage2_max_epochs < 1:
            raise ValueError("stage1_epochs must be >= 0 and stage2_max_epochs >= 1")
        if self.selection_metric == "head_macro_spearman":
            raise ValueError(
                "Spearman is diagnostic only in the current trainer; "
                "select validation_front_mae or validation_front_rmse. "
                "Historical checkpoints remain available for evaluation."
            )
        if self.selection_metric not in SELECTION_METRICS:
            raise ValueError(f"Unknown selection metric: {self.selection_metric}")
        object.__setattr__(
            self,
            "target_transform",
            normalize_target_transform(self.target_transform),
        )
        object.__setattr__(
            self,
            "input_normalization",
            normalize_input_normalization(self.input_normalization),
        )
        object.__setattr__(self, "encoder_arch", normalize_encoder_arch(self.encoder_arch))

    def model_spec(self) -> PairwiseModelSpec:
        return PairwiseModelSpec(
            readout=self.readout,
            head=self.pairwise_head,
            temporal_bins=self.temporal_bins,
            fine_tune_mode=self.fine_tune_mode,
            encoder_arch=self.encoder_arch,
        )

    def for_condition(self, condition: ConditionSpec) -> dict[str, object]:
        payload = asdict(self)
        payload.update(
            {
                "condition": condition.name,
                "checkpoint_family": condition.checkpoint_family,
                "ranking_margin": 0.05,
                "minimum_proxy_gap": 0.1,
                "maximum_ranking_pairs_per_batch": 128,
                "gap_bins": [0.1, 0.2, 0.35],
                "objective": (
                    "smooth_l1_plus_rank"
                    if self.lambda_rank > 0.0
                    else "smooth_l1"
                ),
            }
        )
        return payload


# Values older checkpoints/plans implicitly used before these fields existed.
LEGACY_TRAINING_DEFAULTS = {
    "smooth_l1_beta": 0.1,
}
# Options of 2026-12 experiments that were not adopted (constant LR, no action prior);
# dropped from stored configs before comparing so earlier runs still resume.
RETIRED_TRAINING_FIELDS = ("lr_schedule", "action_prior")


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        if patience < 1:
            raise ValueError("patience must be positive")
        self.patience = patience
        self.best = math.inf
        self.bad_epochs = 0

    def update(self, value: float) -> bool:
        if value < self.best:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, object]:
        return {"best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, payload: dict[str, object]) -> None:
        self.best = float(payload["best"])
        self.bad_epochs = int(payload["bad_epochs"])


SELECTION_METRICS = (
    "validation_front_mae",
    "validation_front_rmse",
)


def select_validation_score(
    metrics: dict[str, object],
    config: TrainingConfig,
) -> float:
    if config.selection_metric not in SELECTION_METRICS:
        raise ValueError(
            f"Unknown selection metric: {config.selection_metric}; "
            f"expected one of {SELECTION_METRICS}"
        )
    metric_key = {
        "validation_front_mae": "mae",
        "validation_front_rmse": "rmse",
    }.get(config.selection_metric, config.selection_metric)
    value = float(metrics[metric_key])
    if not math.isfinite(value):
        raise ValueError(
            f"Validation selection metric is not finite: "
            f"{config.selection_metric}={value}"
        )
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_encoder_trainable(model: PairwiseCTRGCN, trainable: bool) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad = trainable
    for parameter in model.head.parameters():
        parameter.requires_grad = True


def _trainable_block_names(fine_tune_mode: str) -> tuple[str, ...]:
    if fine_tune_mode == "frozen":
        return ()
    if fine_tune_mode == "last2":
        return ("l9", "l10")
    if fine_tune_mode == "last3":
        return ("l8", "l9", "l10")
    raise ValueError(f"Unknown fine_tune_mode: {fine_tune_mode}")


def configure_trainable_components(
    model: PairwiseCTRGCN,
    *,
    stage: int,
    fine_tune_mode: str,
) -> None:
    if stage not in (1, 2):
        raise ValueError(f"Unknown training stage: {stage}")
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    if stage == 2:
        for name in _trainable_block_names(fine_tune_mode):
            block = getattr(model.encoder, name, None)
            if not isinstance(block, torch.nn.Module):
                raise AttributeError(f"CTR-GCN encoder is missing block {name}")
            for parameter in block.parameters():
                parameter.requires_grad = True
    for parameter in model.readout.parameters():
        parameter.requires_grad = True
    for parameter in model.head.parameters():
        parameter.requires_grad = True


def enforce_frozen_encoder_eval(
    model: PairwiseCTRGCN,
    *,
    stage: int,
    fine_tune_mode: str,
) -> None:
    model.encoder.eval()
    if stage == 2:
        for name in _trainable_block_names(fine_tune_mode):
            block = getattr(model.encoder, name)
            block.train()
    model.readout.train()
    model.head.train()


def build_optimizer(
    model: PairwiseCTRGCN,
    stage: int,
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    if stage not in (1, 2):
        raise ValueError(f"Unknown training stage: {stage}")
    groups: list[dict[str, object]] = []
    encoder_parameters = [
        parameter for parameter in model.encoder.parameters() if parameter.requires_grad
    ]
    readout_parameters = [
        parameter for parameter in model.readout.parameters() if parameter.requires_grad
    ]
    head_parameters = [
        parameter for parameter in model.head.parameters() if parameter.requires_grad
    ]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": config.encoder_lr})
    if readout_parameters:
        groups.append({"params": readout_parameters, "lr": config.readout_lr})
    if head_parameters:
        groups.append({"params": head_parameters, "lr": config.head_lr})
    if not groups:
        raise ValueError("Optimizer has no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def load_training_splits(
    pair_csv: Path,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
    dict[str, dict[str, int]],
]:
    all_rows = load_pair_rows(pair_csv)
    train_rows, validation_rows, front_validation_rows = partition_training_rows(
        all_rows
    )
    unfiltered_train = [row for row in all_rows if row["split"] == "train"]
    unfiltered_validation = [
        row for row in all_rows if row["split"] == "validation"
    ]
    audit = {
        "total": {
            "train": len(unfiltered_train),
            "validation": len(unfiltered_validation),
        },
        "retained": {
            "train": len(train_rows),
            "validation": len(validation_rows),
        },
        "cross_action_filtered": {
            "train": len(unfiltered_train) - len(train_rows),
            "validation": len(unfiltered_validation) - len(validation_rows),
        },
    }
    return train_rows, validation_rows, front_validation_rows, audit


def partition_training_rows(
    rows: Iterable[dict[str, str]],
    reference_camera: str = "65906101",
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    same_action = [row for row in rows if row["pair_type"] == "same_action"]
    train_rows = [row for row in same_action if row["split"] == "train"]
    validation_rows = [
        row for row in same_action if row["split"] == "validation"
    ]
    front_validation_rows = [
        row
        for row in validation_rows
        if candidate_camera(row) == reference_camera
    ]
    if not train_rows or not validation_rows or not front_validation_rows:
        raise ValueError(
            "Same-action train, validation, and front-camera validation rows "
            "must all be non-empty"
        )
    return train_rows, validation_rows, front_validation_rows


def build_checkpoint_payload(
    *,
    model: PairwiseCTRGCN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    stage: int,
    condition: str,
    validation_metrics: dict[str, object],
    provenance: dict[str, str],
    load_report: dict[str, object],
    training_config: TrainingConfig,
    history: list[dict[str, object]],
    data_audit: dict[str, object],
    early_stopping: dict[str, object] | None = None,
    selection_value: float | None = None,
) -> dict[str, object]:
    spec = CONDITIONS[condition]
    return {
        "schema_version": "fit3d_pairwise_condition_v3",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "stage": stage,
        "condition": condition,
        "method": f"skeletongcl_{condition}",
        "seed": training_config.seed,
        "model_spec": model.model_spec_dict(),
        "selection_metric": training_config.selection_metric,
        "selection_mode": "min",
        "validation_front_mae": float(validation_metrics["mae"]),
        "validation_front_rmse": float(validation_metrics["rmse"]),
        "validation_front_metrics": validation_metrics,
        "selection_value": selection_value,
        "input_normalization": training_config.input_normalization,
        **provenance,
        "backbone_load_report": load_report,
        "training_config": training_config.for_condition(spec),
        "data_audit": data_audit,
        "history": history,
        "early_stopping": early_stopping,
    }


def validate_resume_payload(
    payload: dict[str, object],
    *,
    condition: str,
    provenance: dict[str, str],
    training_config: TrainingConfig,
) -> None:
    if payload.get("condition") != condition:
        raise RuntimeError(
            f"Resume condition mismatch: stored={payload.get('condition')} current={condition}"
        )
    expected_config = training_config.for_condition(CONDITIONS[condition])
    stored_config = dict(payload.get("training_config") or {})
    for key, legacy in LEGACY_TRAINING_DEFAULTS.items():
        stored_config.setdefault(key, legacy)
    for key in RETIRED_TRAINING_FIELDS:
        stored_config.pop(key, None)
    stored_transform = normalize_target_transform(
        str(stored_config.get("target_transform", "raw"))
    )
    expected_transform = str(expected_config["target_transform"])
    if stored_transform != expected_transform:
        raise RuntimeError(
            "Resume target_transform mismatch: "
            f"stored={stored_transform} current={expected_transform}"
        )
    stored_config["target_transform"] = stored_transform
    stored_normalization = normalize_input_normalization(
        stored_config.get("input_normalization")
    )
    expected_normalization = str(expected_config["input_normalization"])
    if stored_normalization != expected_normalization:
        raise RuntimeError(
            "Resume input_normalization mismatch: "
            f"stored={stored_normalization} current={expected_normalization}"
        )
    stored_config["input_normalization"] = stored_normalization
    if stored_config != expected_config:
        raise RuntimeError("Resume training_config mismatch")
    for key, expected in provenance.items():
        if payload.get(key) != expected:
            raise RuntimeError(
                f"Resume {key} mismatch: stored={payload.get(key)} current={expected}"
            )


def completed_resume_status(
    *,
    status_path: Path,
    last_path: Path,
    best_path: Path,
    condition: str,
    provenance: dict[str, str],
    training_config: TrainingConfig,
    device: torch.device,
) -> dict[str, object] | None:
    if not status_path.is_file():
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        return None
    if status.get("condition") != condition:
        raise RuntimeError("Completed status condition mismatch")
    if not last_path.is_file() or not best_path.is_file():
        raise RuntimeError("Completed status is missing best or last checkpoint")
    payload = _load_torch(last_path, device)
    validate_resume_payload(
        payload,
        condition=condition,
        provenance=provenance,
        training_config=training_config,
    )
    return status


def _atomic_torch_save(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_torch(path: Path, device: torch.device) -> dict[str, object]:
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise TypeError(f"Training checkpoint is not a mapping: {path}")
    return payload


def _build_provenance(
    artifacts_root: Path,
    config_path: Path,
    pair_csv: Path,
    backbone_checkpoint: Path,
    metadata_root: Path | None = None,
) -> dict[str, str]:
    """Hash training inputs; fold metadata may live outside the window source root.

    The preprocess marker always comes from ``artifacts_root`` (the window source);
    manifest, medoids, calibration and pair marker come from ``metadata_root``.
    """
    metadata = (
        Path(metadata_root) if metadata_root is not None else artifacts_root / "metadata"
    )
    sources = {
        "config_sha256": config_path,
        "dataset_manifest_sha256": metadata / "fit3d_windows_manifest.jsonl",
        "medoid_sha256": metadata / "fit3d_action_medoids.json",
        "calibration_sha256": metadata / "fit3d_proxy_calibration.json",
        "preprocess_marker_sha256": artifacts_root
        / "metadata/preprocess.complete.json",
        "pairs_marker_sha256": metadata / "pairs.complete.json",
        "pair_csv_sha256": pair_csv,
        "backbone_checkpoint_sha256": backbone_checkpoint,
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required training provenance files missing: {missing}")
    return {key: sha256_file(path) for key, path in sources.items()}


def _make_loader(
    artifacts_root: Path,
    rows: list[dict[str, str]],
    config: TrainingConfig,
    *,
    seed_offset: int,
    feature_cache: WindowFeatureCache | None = None,
) -> tuple[DataLoader, ReferenceAwareBatchSampler]:
    if feature_cache is None:
        dataset = Fit3DPairDataset(
            artifacts_root,
            rows,
            target_transform=config.target_transform,
            input_normalization=config.input_normalization,
        )
    else:
        dataset = CachedPairDataset(
            artifacts_root,
            rows,
            target_transform=config.target_transform,
            input_normalization=config.input_normalization,
            cache=feature_cache,
        )
    sampler = ReferenceAwareBatchSampler(
        rows,
        batch_size=config.batch_size,
        seed=config.seed + seed_offset,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, sampler


def _forward_for_stage(
    model: PairwiseCTRGCN,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    stage: int,
    *,
    cached: bool = False,
) -> torch.Tensor:
    if cached:
        return model.compare_embeddings(
            model.encode_cached(reference),
            model.encode_cached(candidate),
        )
    return model(reference, candidate)


def _run_epoch(
    *,
    model: PairwiseCTRGCN,
    loader: DataLoader,
    objective: PairwiseObjective,
    device: torch.device,
    stage: int,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip: float,
    maximum_batches: int | None,
) -> dict[str, object]:
    training = optimizer is not None
    if training:
        model.train()
        enforce_frozen_encoder_eval(
            model,
            stage=stage,
            fine_tune_mode=model.model_spec.fine_tune_mode,
        )
    else:
        model.eval()

    totals = {"total": 0.0, "regression": 0.0, "ranking": 0.0}
    ranking_audit = {
        "eligible_pairs": 0,
        "excluded_close": 0,
        "excluded_duplicate": 0,
        "excluded_cross_action": 0,
        "gap_bin_counts": {
            "0.10_0.20": 0,
            "0.20_0.35": 0,
            "0.35_inf": 0,
        },
    }
    examples = 0
    predictions: list[float] = []
    targets: list[float] = []
    feature_cache = getattr(loader.dataset, "feature_cache", None)
    cached = feature_cache is not None
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader):
        if maximum_batches is not None and batch_index >= maximum_batches:
            break
        if cached:
            reference = feature_cache.features[batch["reference_index"].to(feature_cache.features.device)]
            candidate = feature_cache.features[batch["candidate_index"].to(feature_cache.features.device)]
        else:
            reference = batch["reference_window"].to(device, non_blocking=True)
            candidate = batch["candidate_window"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            predicted = _forward_for_stage(
                model, reference, candidate, stage, cached=cached
            )
            result = objective(
                predicted,
                target,
                batch["reference_group"],
                batch["candidate_identity"],
                batch["pair_type"],
            )
            result.total.backward()
            if stage == 2:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        else:
            with torch.no_grad():
                predicted = _forward_for_stage(
                    model, reference, candidate, stage, cached=cached
                )
                result = objective(
                    predicted,
                    target,
                    batch["reference_group"],
                    batch["candidate_identity"],
                    batch["pair_type"],
                )

        count = int(target.shape[0])
        examples += count
        totals["total"] += float(result.total.detach().cpu()) * count
        totals["regression"] += float(result.regression.detach().cpu()) * count
        totals["ranking"] += float(result.ranking.detach().cpu()) * count
        ranking_audit["eligible_pairs"] += result.eligible_pairs
        ranking_audit["excluded_close"] += result.excluded_close
        ranking_audit["excluded_duplicate"] += result.excluded_duplicate
        ranking_audit["excluded_cross_action"] += result.excluded_cross_action
        for label, value in result.gap_bin_counts.items():
            ranking_audit["gap_bin_counts"][label] += value
        predictions.extend(predicted.detach().cpu().tolist())
        targets.extend(target.detach().cpu().tolist())

    if examples == 0:
        raise RuntimeError("No batches were processed")
    elapsed = time.perf_counter() - started
    metrics = regression_metrics(
        targets=targets,
        predictions=predictions,
        smooth_l1=totals["regression"] / examples,
    )
    metrics.update({
        "loss": totals["total"] / examples,
        "regression_loss": totals["regression"] / examples,
        "ranking_loss": totals["ranking"] / examples,
        "examples": examples,
        "ranking_audit": ranking_audit,
        "seconds": elapsed,
    })
    return metrics


def _status_payload(
    *,
    status: str,
    condition: str,
    stage: int | None,
    epoch: int | None,
    best_validation_selection_score: float,
    condition_dir: Path,
    selection_metric: str,
    target_transform: str,
    message: str | None = None,
    input_normalization: str = "root_only",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "fit3d_pairwise_training_status_v3",
        "status": status,
        "condition": condition,
        "method": f"skeletongcl_{condition}",
        "stage": stage,
        "epoch": epoch,
        "selection_metric": selection_metric,
        "selection_mode": "min",
        "target_transform": normalize_target_transform(target_transform),
        "input_normalization": normalize_input_normalization(input_normalization),
        "best_validation_selection_score": (
            best_validation_selection_score
            if math.isfinite(best_validation_selection_score)
            else None
        ),
        "best_checkpoint": str(condition_dir / "best.pt"),
        "last_checkpoint": str(condition_dir / "last.pt"),
    }
    if message is not None:
        payload["message"] = message
    return payload


def train_condition(
    *,
    condition: str,
    artifacts_root: Path,
    config_path: Path,
    pair_csv: Path,
    backbone_checkpoint: Path,
    output_root: Path,
    device: torch.device,
    training_config: TrainingConfig,
    resume: bool,
    metadata_root: Path | None = None,
    feature_cache_dir: Path | None = None,
) -> dict[str, object]:
    if feature_cache_dir is not None and training_config.fine_tune_mode != "frozen":
        raise ValueError("feature_cache_dir requires fine_tune_mode='frozen'")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    set_seed(training_config.seed)
    condition_dir = output_root / condition
    condition_dir.mkdir(parents=True, exist_ok=True)
    status_path = condition_dir / "training_status.json"
    history_path = condition_dir / "training_history.json"
    last_path = condition_dir / "last.pt"
    best_path = condition_dir / "best.pt"
    provenance = _build_provenance(
        artifacts_root,
        config_path,
        pair_csv,
        backbone_checkpoint,
        metadata_root=metadata_root,
    )
    if resume:
        completed = completed_resume_status(
            status_path=status_path,
            last_path=last_path,
            best_path=best_path,
            condition=condition,
            provenance=provenance,
            training_config=training_config,
            device=device,
        )
        if completed is not None:
            print(f"[{condition.upper()}] already complete; resume skipped", flush=True)
            return completed
    (
        train_rows,
        validation_rows,
        front_validation_rows,
        data_audit,
    ) = load_training_splits(pair_csv)
    print(
        "Pair data audit: "
        f"train={data_audit['retained']['train']} "
        f"validation={data_audit['retained']['validation']} "
        f"cross_filtered_train={data_audit['cross_action_filtered']['train']} "
        f"cross_filtered_validation="
        f"{data_audit['cross_action_filtered']['validation']}",
        flush=True,
    )
    train_loader, train_sampler = _make_loader(
        artifacts_root,
        train_rows,
        training_config,
        seed_offset=0,
    )
    validation_loader, validation_sampler = _make_loader(
        artifacts_root,
        validation_rows,
        training_config,
        seed_offset=10_000,
    )
    front_validation_loader, front_validation_sampler = _make_loader(
        artifacts_root,
        front_validation_rows,
        training_config,
        seed_offset=20_000,
    )
    encoder, load_report = load_compatible_backbone(
        backbone_checkpoint, device, encoder_arch=training_config.encoder_arch
    )
    model = build_pairwise_model(encoder, training_config.model_spec()).to(device)
    objective = PairwiseObjective(
        lambda_rank=training_config.lambda_rank, beta=training_config.smooth_l1_beta
    )
    history: list[dict[str, object]] = []
    best_validation = math.inf
    resume_payload: dict[str, object] | None = None
    if resume and last_path.is_file():
        resume_payload = _load_torch(last_path, device)
        validate_resume_payload(
            resume_payload,
            condition=condition,
            provenance=provenance,
            training_config=training_config,
        )
        model.load_state_dict(resume_payload["model_state_dict"])
        history = list(resume_payload.get("history", []))
        best_validation = min(
            (
                select_validation_score(
                    dict(row["validation_front"]),
                    training_config,
                )
                for row in history
                if int(row["stage"]) == 2
            ),
            default=math.inf,
        )
    elif last_path.exists() or best_path.exists():
        raise RuntimeError(
            f"Existing checkpoints found for {condition}; pass --resume or use a new output root"
        )
    if feature_cache_dir is not None:
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            feature_cache = load_or_build_feature_cache(
                model=model,
                rows=[*train_rows, *validation_rows, *front_validation_rows],
                artifacts_root=artifacts_root,
                input_normalization=training_config.input_normalization,
                backbone_checkpoint=backbone_checkpoint,
                cache_dir=feature_cache_dir,
                device=device,
            )
        atomic_write_json(
            condition_dir / "feature_cache.json",
            {**feature_cache.metadata, "cache_dir": str(Path(feature_cache_dir).resolve())},
        )
        train_loader, train_sampler = _make_loader(
            artifacts_root, train_rows, training_config, seed_offset=0,
            feature_cache=feature_cache,
        )
        validation_loader, validation_sampler = _make_loader(
            artifacts_root, validation_rows, training_config, seed_offset=10_000,
            feature_cache=feature_cache,
        )
        front_validation_loader, front_validation_sampler = _make_loader(
            artifacts_root, front_validation_rows, training_config, seed_offset=20_000,
            feature_cache=feature_cache,
        )

    atomic_write_json(
        status_path,
        _status_payload(
            status="running",
            condition=condition,
            stage=None,
            epoch=None,
            best_validation_selection_score=best_validation,
            condition_dir=condition_dir,
            selection_metric=training_config.selection_metric,
            target_transform=training_config.target_transform,
            input_normalization=training_config.input_normalization,
        ),
    )
    try:
        stored_stage = int(resume_payload["stage"]) if resume_payload else 0
        stored_epoch = int(resume_payload["epoch"]) if resume_payload else 0

        if stored_stage <= 1 and (
            stored_stage == 0 or stored_epoch < training_config.stage1_epochs
        ):
            configure_trainable_components(
                model,
                stage=1,
                fine_tune_mode=training_config.fine_tune_mode,
            )
            optimizer = build_optimizer(model, stage=1, config=training_config)
            start_epoch = stored_epoch + 1 if stored_stage == 1 else 1
            if stored_stage == 1 and resume_payload is not None:
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            for epoch in range(start_epoch, training_config.stage1_epochs + 1):
                train_sampler.set_epoch(epoch)
                validation_sampler.set_epoch(0)
                front_validation_sampler.set_epoch(0)
                train_metrics = _run_epoch(
                    model=model,
                    loader=train_loader,
                    objective=objective,
                    device=device,
                    stage=1,
                    optimizer=optimizer,
                    gradient_clip=training_config.gradient_clip,
                    maximum_batches=training_config.maximum_batches_per_epoch,
                )
                validation_metrics = _run_epoch(
                    model=model,
                    loader=validation_loader,
                    objective=objective,
                    device=device,
                    stage=1,
                    optimizer=None,
                    gradient_clip=training_config.gradient_clip,
                    maximum_batches=training_config.maximum_batches_per_epoch,
                )
                front_validation_metrics = _run_epoch(
                    model=model,
                    loader=front_validation_loader,
                    objective=objective,
                    device=device,
                    stage=1,
                    optimizer=None,
                    gradient_clip=training_config.gradient_clip,
                    maximum_batches=training_config.maximum_batches_per_epoch,
                )
                row = {
                    "stage": 1,
                    "epoch": epoch,
                    "train": train_metrics,
                    "validation": validation_metrics,
                    "validation_front": front_validation_metrics,
                }
                history.append(row)
                payload = build_checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    stage=1,
                    condition=condition,
                    validation_metrics=front_validation_metrics,
                    provenance=provenance,
                    load_report=load_report.to_dict(),
                    training_config=training_config,
                    history=history,
                    data_audit=data_audit,
                )
                _atomic_torch_save(last_path, payload)
                atomic_write_json(history_path, history)
                atomic_write_json(
                    status_path,
                    _status_payload(
                        status="running",
                        condition=condition,
                        stage=1,
                        epoch=epoch,
                        best_validation_selection_score=best_validation,
                        condition_dir=condition_dir,
                        selection_metric=training_config.selection_metric,
                        target_transform=training_config.target_transform,
                        input_normalization=training_config.input_normalization,
                    ),
                )
                print(
                    f"[{condition.upper()}] stage=1 epoch={epoch}/"
                    f"{training_config.stage1_epochs} "
                    f"train_loss={train_metrics['loss']:.6f} "
                    f"front_mae={front_validation_metrics['mae']:.6f} "
                    f"all_camera_mae={validation_metrics['mae']:.6f} "
                    f"rank_loss={train_metrics['ranking_loss']:.6f} "
                    f"rank_pairs={train_metrics['ranking_audit']['eligible_pairs']} "
                    f"seconds={train_metrics['seconds'] + validation_metrics['seconds'] + front_validation_metrics['seconds']:.1f}",
                    flush=True,
                )
            resume_payload = None
            stored_stage = 1
            stored_epoch = training_config.stage1_epochs

        configure_trainable_components(
            model,
            stage=2,
            fine_tune_mode=training_config.fine_tune_mode,
        )
        optimizer = build_optimizer(model, stage=2, config=training_config)
        stopper = EarlyStopping(training_config.patience)
        start_epoch = 1
        if stored_stage == 2 and resume_payload is not None:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            start_epoch = stored_epoch + 1
            stored_stopper = resume_payload.get("early_stopping")
            if isinstance(stored_stopper, dict):
                stopper.load_state_dict(stored_stopper)
            best_validation = stopper.best

        stopped_early = False
        for epoch in range(start_epoch, training_config.stage2_max_epochs + 1):
            train_sampler.set_epoch(training_config.stage1_epochs + epoch)
            validation_sampler.set_epoch(0)
            front_validation_sampler.set_epoch(0)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_metrics = _run_epoch(
                model=model,
                loader=train_loader,
                objective=objective,
                device=device,
                stage=2,
                optimizer=optimizer,
                gradient_clip=training_config.gradient_clip,
                maximum_batches=training_config.maximum_batches_per_epoch,
            )
            validation_metrics = _run_epoch(
                model=model,
                loader=validation_loader,
                objective=objective,
                device=device,
                stage=2,
                optimizer=None,
                gradient_clip=training_config.gradient_clip,
                maximum_batches=training_config.maximum_batches_per_epoch,
            )
            front_validation_metrics = _run_epoch(
                model=model,
                loader=front_validation_loader,
                objective=objective,
                device=device,
                stage=2,
                optimizer=None,
                gradient_clip=training_config.gradient_clip,
                maximum_batches=training_config.maximum_batches_per_epoch,
            )
            if device.type == "cuda":
                train_metrics["cuda_peak_memory_mib"] = (
                    torch.cuda.max_memory_allocated(device) / (1024**2)
                )
            row = {
                "stage": 2,
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
                "validation_front": front_validation_metrics,
            }
            history.append(row)
            value = select_validation_score(
                front_validation_metrics,
                training_config,
            )
            previous_best = stopper.best
            should_stop = stopper.update(value)
            best_validation = stopper.best
            payload = build_checkpoint_payload(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                stage=2,
                condition=condition,
                validation_metrics=front_validation_metrics,
                provenance=provenance,
                load_report=load_report.to_dict(),
                training_config=training_config,
                history=history,
                data_audit=data_audit,
                early_stopping=stopper.state_dict(),
                selection_value=value,
            )
            _atomic_torch_save(last_path, payload)
            if value < previous_best:
                _atomic_torch_save(best_path, payload)
            atomic_write_json(history_path, history)
            atomic_write_json(
                status_path,
                _status_payload(
                    status="running",
                    condition=condition,
                    stage=2,
                    epoch=epoch,
                    best_validation_selection_score=best_validation,
                    condition_dir=condition_dir,
                    selection_metric=training_config.selection_metric,
                    target_transform=training_config.target_transform,
                    input_normalization=training_config.input_normalization,
                ),
            )
            print(
                f"[{condition.upper()}] stage=2 epoch={epoch}/"
                f"{training_config.stage2_max_epochs} "
                f"train_loss={train_metrics['loss']:.6f} "
                f"{training_config.selection_metric}={value:.6f} "
                f"best={best_validation:.6f} "
                f"all_camera_mae={validation_metrics['mae']:.6f} "
                f"front_spearman={front_validation_metrics['spearman']} "
                f"rank_loss={train_metrics['ranking_loss']:.6f} "
                f"rank_pairs={train_metrics['ranking_audit']['eligible_pairs']} "
                f"seconds={train_metrics['seconds'] + validation_metrics['seconds'] + front_validation_metrics['seconds']:.1f}",
                flush=True,
            )
            if should_stop:
                stopped_early = True
                break

        if not best_path.is_file():
            raise RuntimeError("Stage 2 completed without producing a best checkpoint")
        final_status = _status_payload(
            status="complete",
            condition=condition,
            stage=2,
            epoch=int(history[-1]["epoch"]),
            best_validation_selection_score=best_validation,
            condition_dir=condition_dir,
            selection_metric=training_config.selection_metric,
            target_transform=training_config.target_transform,
            input_normalization=training_config.input_normalization,
        )
        final_status["stopped_early"] = stopped_early
        final_status["epochs_completed"] = len(history)
        final_status.update(provenance)
        atomic_write_json(status_path, final_status)
        return final_status
    except Exception as error:
        atomic_write_json(
            status_path,
            _status_payload(
                status="failed",
                condition=condition,
                stage=None,
                epoch=None,
                best_validation_selection_score=best_validation,
                condition_dir=condition_dir,
                selection_metric=training_config.selection_metric,
                target_transform=training_config.target_transform,
                input_normalization=training_config.input_normalization,
                message=f"{type(error).__name__}: {error}",
            ),
        )
        raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-max-epochs", type=int, default=25)
    parser.add_argument(
        "--readout",
        choices=("global_v1", "temporal_4bin_v1"),
        default="temporal_4bin_v1",
    )
    parser.add_argument(
        "--pairwise-head",
        choices=("symmetric_v1", "directional_v1"),
        default="directional_v1",
    )
    parser.add_argument(
        "--fine-tune-mode",
        choices=("frozen", "last2", "last3"),
        default="last2",
    )
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--new-module-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-batches-per-epoch", type=int)
    parser.add_argument(
        "--lambda-rank",
        type=float,
        default=0.0,
        choices=APPROVED_LAMBDA_RANK,
    )
    parser.add_argument(
        "--target-transform",
        choices=TARGET_TRANSFORMS,
        default="raw",
    )
    parser.add_argument(
        "--selection-metric",
        choices=SELECTION_METRICS,
        default="validation_front_mae",
    )
    parser.add_argument(
        "--input-normalization",
        choices=INPUT_NORMALIZATIONS,
        default="root_only",
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        help="Fold metadata directory; defaults to ARTIFACTS_ROOT/metadata",
    )
    parser.add_argument("--smooth-l1-beta", type=float, choices=APPROVED_SMOOTH_L1_BETAS, default=0.1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(value)


def main() -> int:
    args = _parse_args()
    config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        stage1_epochs=1 if args.smoke else args.stage1_epochs,
        stage2_max_epochs=1 if args.smoke else args.stage2_max_epochs,
        encoder_lr=args.encoder_lr,
        readout_lr=args.new_module_lr,
        head_lr=args.new_module_lr,
        patience=args.patience,
        readout=args.readout,
        pairwise_head=args.pairwise_head,
        fine_tune_mode=args.fine_tune_mode,
        maximum_batches_per_epoch=(
            1 if args.smoke and args.max_batches_per_epoch is None
            else args.max_batches_per_epoch
        ),
        lambda_rank=args.lambda_rank,
        target_transform=args.target_transform,
        selection_metric=args.selection_metric,
        input_normalization=args.input_normalization,
        smooth_l1_beta=args.smooth_l1_beta,
    )
    result = train_condition(
        condition=(
            "pairwise_smoothl1_rank"
            if args.lambda_rank > 0.0
            else "pairwise_smoothl1"
        ),
        artifacts_root=args.artifacts_root.resolve(),
        config_path=args.config.resolve(),
        pair_csv=args.pairs.resolve(),
        backbone_checkpoint=args.backbone_checkpoint.resolve(),
        output_root=args.output_root.resolve(),
        device=_resolve_device(args.device),
        training_config=config,
        resume=args.resume,
        metadata_root=(
            args.metadata_root.resolve() if args.metadata_root is not None else None
        ),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
