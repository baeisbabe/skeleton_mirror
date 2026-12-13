from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import nn

from model.backbone import build_ctrgcn_model, build_encoder, normalize_encoder_arch


EXCLUDED_PREFIXES = (
    "fc.",
    "classifier.",
    "projection_head.",
    "projector.",
    "head.",
)


@dataclass(frozen=True)
class BackboneLoadReport:
    checkpoint: str
    source_format: str
    coverage: float
    loaded_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    shape_mismatches: tuple[str, ...]
    excluded_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint": self.checkpoint,
            "source_format": self.source_format,
            "coverage": self.coverage,
            "loaded_keys": list(self.loaded_keys),
            "missing_keys": list(self.missing_keys),
            "unexpected_keys": list(self.unexpected_keys),
            "shape_mismatches": list(self.shape_mismatches),
            "excluded_keys": list(self.excluded_keys),
        }


def _state_dict_from_checkpoint(
    payload: object,
) -> tuple[Mapping[str, torch.Tensor], str]:
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint must contain a state dictionary")
    for key in ("backbone_state_dict", "model_state_dict", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, Mapping):
            return candidate, key
    if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload, "plain_state_dict"
    raise ValueError("Checkpoint does not contain a recognized state dictionary")


def _canonical_key(key: str) -> str:
    while key.startswith("module."):
        key = key[len("module.") :]
    if key.startswith("encoder."):
        key = key[len("encoder.") :]
    if key.startswith("backbone."):
        key = key[len("backbone.") :]
    return key


def _is_excluded(key: str) -> bool:
    return key.startswith(EXCLUDED_PREFIXES)


def _trim_single_person_batchnorm(
    key: str,
    value: torch.Tensor,
    expected: torch.Tensor,
) -> torch.Tensor:
    if (
        key
        in {
            "data_bn.weight",
            "data_bn.bias",
            "data_bn.running_mean",
            "data_bn.running_var",
        }
        and value.ndim == 1
        and value.shape[0] == expected.shape[0] * 2
    ):
        return value[: expected.shape[0]]
    return value


def load_compatible_backbone(
    checkpoint_path: str | Path,
    device: torch.device,
    minimum_coverage: float = 0.95,
    encoder_arch: str | None = "ctrgcn",
) -> tuple[nn.Module, BackboneLoadReport]:
    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Backbone checkpoint not found: {checkpoint}")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu")
    raw_state, source_format = _state_dict_from_checkpoint(payload)

    arch = normalize_encoder_arch(encoder_arch)
    if arch == "ctrgcn":
        encoder = build_ctrgcn_model(num_class=60, num_person=1, in_channels=3)
    else:
        encoder = build_encoder(arch, num_class=60, num_person=1, in_channels=3)
    model_state = encoder.state_dict()
    expected_keys = {key for key in model_state if not _is_excluded(key)}
    compatible: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    mismatched: list[str] = []
    excluded: list[str] = []

    for raw_key, raw_value in raw_state.items():
        key = _canonical_key(str(raw_key))
        if _is_excluded(key):
            excluded.append(key)
            continue
        if key not in model_state:
            unexpected.append(key)
            continue
        if not isinstance(raw_value, torch.Tensor):
            unexpected.append(key)
            continue
        value = _trim_single_person_batchnorm(key, raw_value, model_state[key])
        if value.shape != model_state[key].shape:
            mismatched.append(
                f"{key}: checkpoint={tuple(value.shape)} model={tuple(model_state[key].shape)}"
            )
            continue
        compatible[key] = value

    loaded = tuple(sorted(compatible))
    missing = tuple(sorted(expected_keys - set(compatible)))
    coverage = len(compatible) / len(expected_keys)
    report = BackboneLoadReport(
        checkpoint=str(checkpoint),
        source_format=source_format,
        coverage=coverage,
        loaded_keys=loaded,
        missing_keys=missing,
        unexpected_keys=tuple(sorted(set(unexpected))),
        shape_mismatches=tuple(sorted(mismatched)),
        excluded_keys=tuple(sorted(set(excluded))),
    )
    if coverage < minimum_coverage:
        raise RuntimeError(
            f"{arch} backbone coverage {coverage:.4f} < {minimum_coverage:.4f}; "
            f"missing={list(missing)} shape_mismatches={mismatched}"
        )
    encoder.load_state_dict(compatible, strict=False)
    encoder.loaded_checkpoint = str(checkpoint)
    encoder.encoder_arch = arch
    return encoder.to(device), report


@dataclass(frozen=True)
class PairwiseModelSpec:
    readout: str = "global_v1"
    head: str = "symmetric_v1"
    temporal_bins: int = 4
    feature_dim: int = 256
    fine_tune_mode: str = "frozen"
    output_activation: str = "sigmoid"
    encoder_arch: str = "ctrgcn"

    def __post_init__(self) -> None:
        object.__setattr__(self, "encoder_arch", normalize_encoder_arch(self.encoder_arch))
        if self.readout not in {"global_v1", "temporal_4bin_v1"}:
            raise ValueError(f"Unknown readout: {self.readout}")
        if self.head not in {"symmetric_v1", "directional_v1"}:
            raise ValueError(f"Unknown pairwise head: {self.head}")
        if self.temporal_bins < 1:
            raise ValueError("temporal_bins must be positive")
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if self.fine_tune_mode not in {"frozen", "last2", "last3"}:
            raise ValueError(f"Unknown fine_tune_mode: {self.fine_tune_mode}")
        if self.output_activation != "sigmoid":
            raise ValueError("Only sigmoid output activation is supported")

    def to_dict(self) -> dict[str, object]:
        return {
            "readout": self.readout,
            "head": self.head,
            "temporal_bins": self.temporal_bins,
            "feature_dim": self.feature_dim,
            "fine_tune_mode": self.fine_tune_mode,
            "output_activation": self.output_activation,
            "encoder_arch": self.encoder_arch,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object] | None) -> "PairwiseModelSpec":
        if payload is None:
            return cls()
        return cls(
            readout=str(payload.get("readout", "global_v1")),
            head=str(payload.get("head", "symmetric_v1")),
            temporal_bins=int(payload.get("temporal_bins", 4)),
            feature_dim=int(payload.get("feature_dim", 256)),
            fine_tune_mode=str(payload.get("fine_tune_mode", "frozen")),
            output_activation=str(payload.get("output_activation", "sigmoid")),
            encoder_arch=normalize_encoder_arch(payload.get("encoder_arch")),
        )


class TemporalQualityReadout(nn.Module):
    def __init__(self, feature_dim: int = 256, temporal_bins: int = 4) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.temporal_bins = temporal_bins
        self.temporal_pool = nn.AdaptiveAvgPool1d(temporal_bins)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim * temporal_bins, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, feature_dim),
        )

    def forward(
        self,
        feature_map: torch.Tensor,
        *,
        batch_size: int,
        num_person: int,
    ) -> torch.Tensor:
        if feature_map.ndim != 4 or feature_map.shape[1] != self.feature_dim:
            raise ValueError(
                "Expected feature map shaped "
                f"(N*M,{self.feature_dim},T,V), got {tuple(feature_map.shape)}"
            )
        if feature_map.shape[0] != batch_size * num_person:
            raise ValueError("Feature-map batch does not match N*M")
        return self.forward_temporal(
            feature_map.mean(dim=-1),
            batch_size=batch_size,
            num_person=num_person,
        )

    def forward_temporal(
        self,
        temporal: torch.Tensor,
        *,
        batch_size: int,
        num_person: int,
    ) -> torch.Tensor:
        """Readout from the joint-averaged map (N*M,C,T); the trainable part."""
        if temporal.ndim != 3 or temporal.shape[1] != self.feature_dim:
            raise ValueError(
                "Expected joint-averaged features shaped "
                f"(N*M,{self.feature_dim},T), got {tuple(temporal.shape)}"
            )
        if temporal.shape[0] != batch_size * num_person:
            raise ValueError("Temporal-feature batch does not match N*M")
        pooled = self.temporal_pool(temporal)
        projected = self.projection(pooled.flatten(start_dim=1))
        projected = projected.view(batch_size, num_person, self.feature_dim).mean(dim=1)
        return F.normalize(projected, p=2, dim=1)


def _build_pairwise_head(spec: PairwiseModelSpec) -> nn.Sequential:
    if spec.head == "symmetric_v1":
        return nn.Sequential(
            nn.Linear(spec.feature_dim * 2 + 1, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
    return nn.Sequential(
        nn.Linear(spec.feature_dim * 5 + 1, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(512, 128),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(128, 1),
        nn.Sigmoid(),
    )


class PairwiseCTRGCN(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int = 256,
        dropout: float = 0.30,
        model_spec: PairwiseModelSpec | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        if model_spec is None:
            model_spec = PairwiseModelSpec(feature_dim=feature_dim)
        if model_spec.feature_dim != feature_dim:
            feature_dim = model_spec.feature_dim
        self.model_spec = model_spec
        self.feature_dim = feature_dim
        self.readout: nn.Module
        if model_spec.readout == "temporal_4bin_v1":
            self.readout = TemporalQualityReadout(
                feature_dim=feature_dim,
                temporal_bins=model_spec.temporal_bins,
            )
        else:
            self.readout = nn.Identity()
        self.head = _build_pairwise_head(model_spec)

    def model_spec_dict(self) -> dict[str, object]:
        return self.model_spec.to_dict()

    def encode(self, windows: torch.Tensor) -> torch.Tensor:
        return self.encode_cached(self.encoder_features(windows))

    def encoder_features(self, windows: torch.Tensor) -> torch.Tensor:
        """Encoder-only output that a frozen encoder can cache per window.

        Temporal readout: joint-averaged map (N,M,C,T). Global readout: (N,C).
        ``encode_cached`` applies the trainable readout and normalization.
        """
        if self.model_spec.readout == "temporal_4bin_v1":
            if not hasattr(self.encoder, "forward_feature_map"):
                raise AttributeError("Temporal readout requires encoder.forward_feature_map()")
            feature_map, _, batch_size, num_person = self.encoder.forward_feature_map(
                windows
            )
            if feature_map.ndim != 4 or feature_map.shape[0] != batch_size * num_person:
                raise ValueError(
                    f"Unexpected encoder feature map {tuple(feature_map.shape)}"
                )
            temporal = feature_map.mean(dim=-1)
            return temporal.view(batch_size, num_person, *temporal.shape[1:])
        return self._pooled_encoder_features(windows)

    def encode_cached(self, cached: torch.Tensor) -> torch.Tensor:
        if self.model_spec.readout == "temporal_4bin_v1":
            if cached.ndim != 4:
                raise ValueError(
                    f"Expected cached temporal features (N,M,C,T), got {tuple(cached.shape)}"
                )
            batch_size, num_person = int(cached.shape[0]), int(cached.shape[1])
            features = self.readout.forward_temporal(
                cached.reshape(batch_size * num_person, *cached.shape[2:]),
                batch_size=batch_size,
                num_person=num_person,
            )
        else:
            features = cached
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"Expected (N,{self.feature_dim}) features, got {tuple(features.shape)}"
            )
        return F.normalize(features, p=2, dim=1)

    def _pooled_encoder_features(self, windows: torch.Tensor) -> torch.Tensor:
        if hasattr(self.encoder, "extract_feature"):
            features = self.encoder.extract_feature(windows)
        else:
            classifier = getattr(self.encoder, "fc", None)
            if not isinstance(classifier, nn.Module):
                raise AttributeError(
                    "CTR-GCN encoder must expose extract_feature() or an fc layer"
                )
            captured: list[torch.Tensor] = []

            def capture_classifier_input(
                _module: nn.Module,
                inputs: tuple[torch.Tensor, ...],
            ) -> None:
                captured.append(inputs[0])

            hook = classifier.register_forward_pre_hook(capture_classifier_input)
            try:
                self.encoder(windows)
            finally:
                hook.remove()
            if len(captured) != 1:
                raise RuntimeError("Could not capture the CTR-GCN pooled feature")
            features = captured[0]
        return features

    def build_pair_features(
        self,
        reference_features: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        reference = F.normalize(reference_features, p=2, dim=1)
        candidate = F.normalize(candidate_features, p=2, dim=1)
        cosine = torch.sum(reference * candidate, dim=1, keepdim=True)
        if self.model_spec.head == "symmetric_v1":
            return torch.cat(
                [torch.abs(reference - candidate), reference * candidate, cosine],
                dim=1,
            )
        return torch.cat(
            [
                reference,
                candidate,
                candidate - reference,
                torch.abs(candidate - reference),
                reference * candidate,
                cosine,
            ],
            dim=1,
        )

    def compare_embeddings(
        self,
        reference_features: torch.Tensor,
        candidate_features: torch.Tensor,
    ) -> torch.Tensor:
        pair_feature = self.build_pair_features(
            reference_features,
            candidate_features,
        )
        return self.head(pair_feature).squeeze(1)

    def forward(
        self,
        reference_windows: torch.Tensor,
        candidate_windows: torch.Tensor,
    ) -> torch.Tensor:
        return self.compare_embeddings(
            self.encode(reference_windows),
            self.encode(candidate_windows),
        )


def build_pairwise_model(
    encoder: nn.Module,
    model_spec_payload: Mapping[str, object] | PairwiseModelSpec | None,
) -> PairwiseCTRGCN:
    spec = (
        model_spec_payload
        if isinstance(model_spec_payload, PairwiseModelSpec)
        else PairwiseModelSpec.from_dict(model_spec_payload)
    )
    loaded_arch = getattr(encoder, "encoder_arch", None)
    if loaded_arch is not None and loaded_arch != spec.encoder_arch:
        raise ValueError(
            f"Encoder arch mismatch: encoder={loaded_arch} model_spec={spec.encoder_arch}"
        )
    return PairwiseCTRGCN(
        encoder,
        feature_dim=spec.feature_dim,
        model_spec=spec,
    )
