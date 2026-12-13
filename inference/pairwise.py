"""Production inference service for the SmoothL1 Pairwise CTR-GCN model."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from model.backbone import (build_ctrgcn_model)
from model.pairwise import PairwiseCTRGCN, build_pairwise_model
from preprocessing.skeleton_normalization import normalize_window

# root_only: original checkpoints; body_scale_v2: current (best-pre-m1) checkpoints.
RUNTIME_NORMALIZATIONS = ("root_only", "body_scale_v2")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class PairwiseScorer:
    model: PairwiseCTRGCN
    device: torch.device
    checkpoint_path: str
    checkpoint_sha256: str
    feature_dim: int = 256
    # Applied in encode_window; the runtime feeds raw root-centred MediaPipe-NTU windows.
    input_normalization: str = "root_only"

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "PairwiseScorer":
        path = Path(checkpoint_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Pairwise checkpoint not found: {path}")
        target = torch.device(device)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError("Pairwise checkpoint payload must be a mapping")
        condition = str(payload.get("condition", "")).lower()
        lambda_rank = float(payload.get("lambda_rank", 0.0))
        if condition and condition not in {"b1", "pairwise_smoothl1"}:
            raise ValueError(
                "Formal runtime requires a SmoothL1 pairwise checkpoint; "
                f"found {condition}"
            )
        if abs(lambda_rank) > 1e-12:
            raise ValueError("Formal runtime requires lambda_rank=0 (SmoothL1 only)")
        normalization = payload.get("input_normalization", "root_only")
        if normalization not in RUNTIME_NORMALIZATIONS:
            raise ValueError(
                f"Formal runtime supports input normalization {RUNTIME_NORMALIZATIONS}; "
                f"checkpoint uses {normalization}"
            )
        encoder_arch = (payload.get("model_spec") or {}).get("encoder_arch", "ctrgcn")
        if encoder_arch != "ctrgcn":
            raise ValueError(
                "Formal runtime supports only the CTR-GCN encoder; "
                f"checkpoint uses {encoder_arch}"
            )
        state = payload.get("model_state_dict") or payload.get("state_dict")
        if not isinstance(state, Mapping):
            raise ValueError("Pairwise checkpoint has no model_state_dict")
        encoder = build_ctrgcn_model(num_class=60, num_person=1, in_channels=3)
        model = build_pairwise_model(encoder, payload.get("model_spec"))
        model.load_state_dict(state, strict=True)
        model.to(target).eval()
        return cls(
            model=model,
            device=target,
            checkpoint_path=str(path),
            checkpoint_sha256=sha256_file(path),
            feature_dim=model.feature_dim,
            input_normalization=str(normalization),
        )

    def encode_window(self, skeleton_window: np.ndarray) -> np.ndarray:
        array = np.asarray(skeleton_window, dtype=np.float32)
        if array.shape == (3, 64, 25):
            array = array[..., None]
        if array.shape != (3, 64, 25, 1):
            raise ValueError(f"Expected skeleton window (3,64,25,1), got {array.shape}")
        if self.input_normalization != "root_only":
            array = normalize_window(array, self.input_normalization)
        tensor = torch.from_numpy(array[None]).to(self.device)
        with torch.no_grad():
            feature = self.model.encode(tensor)[0]
        result = feature.detach().cpu().numpy().astype(np.float32)
        if result.shape != (self.feature_dim,) or not np.isfinite(result).all():
            raise ValueError("Encoder returned invalid feature")
        return result

    def score_embeddings(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        """Score one reference/candidate embedding pair on a 0-100 scale."""
        ref = torch.as_tensor(reference, dtype=torch.float32, device=self.device).reshape(1, -1)
        cand = torch.as_tensor(candidate, dtype=torch.float32, device=self.device).reshape(1, -1)
        if ref.shape[1] != self.feature_dim or cand.shape[1] != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim}-D embeddings")
        with torch.no_grad():
            score = self.model.compare_embeddings(ref, cand)[0]
        return float(torch.clamp(score, 0.0, 1.0).item() * 100.0)

    def validate_template_provenance(self, provenance: Mapping[str, object]) -> None:
        template_hash = str(provenance.get("pairwise_checkpoint_sha256", ""))
        if template_hash != self.checkpoint_sha256:
            raise ValueError("Template checkpoint hash does not match runtime checkpoint")
        feature_dim = int(provenance.get("feature_dim", -1))
        if feature_dim != self.feature_dim:
            raise ValueError("Template feature dimension does not match runtime encoder")
