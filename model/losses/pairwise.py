"""Strict same-action Pairwise SmoothL1 and RankLoss objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn


APPROVED_LAMBDA_RANK = (0.0, 0.05, 0.1, 0.2, 0.5)
# 0.1 = historical/deployed; 0.02 = near-L1, aligned with MAE model selection.
APPROVED_SMOOTH_L1_BETAS = (0.1, 0.02)
GAP_BIN_LABELS = ("0.10_0.20", "0.20_0.35", "0.35_inf")


@dataclass(frozen=True)
class RankingComparison:
    higher_index: int
    lower_index: int
    gap: float
    gap_bin: str


@dataclass(frozen=True)
class PairwiseLossResult:
    total: torch.Tensor
    regression: torch.Tensor
    ranking: torch.Tensor
    eligible_pairs: int
    gap_bin_counts: dict[str, int]
    excluded_close: int
    excluded_duplicate: int
    excluded_cross_action: int


class PairwiseObjective(nn.Module):
    def __init__(
        self,
        *,
        lambda_rank: float,
        beta: float = 0.1,
        margin: float = 0.05,
        minimum_proxy_gap: float = 0.1,
        maximum_ranking_pairs: int = 128,
    ) -> None:
        super().__init__()
        if beta not in APPROVED_SMOOTH_L1_BETAS:
            raise ValueError(f"SmoothL1 beta must be one of {APPROVED_SMOOTH_L1_BETAS}")
        if margin != 0.05:
            raise ValueError("Ranking margin must be 0.05")
        if lambda_rank not in APPROVED_LAMBDA_RANK:
            raise ValueError(
                f"lambda_rank must be one of {APPROVED_LAMBDA_RANK}"
            )
        if minimum_proxy_gap != 0.1:
            raise ValueError("Minimum proxy gap must be 0.1")
        if maximum_ranking_pairs < 1:
            raise ValueError("maximum_ranking_pairs must be positive")
        self.beta = beta
        self.margin = margin
        self.lambda_rank = lambda_rank
        self.minimum_proxy_gap = minimum_proxy_gap
        self.maximum_ranking_pairs = maximum_ranking_pairs

    @staticmethod
    def _gap_bin(gap: float) -> str:
        if gap < 0.2:
            return GAP_BIN_LABELS[0]
        if gap < 0.35:
            return GAP_BIN_LABELS[1]
        return GAP_BIN_LABELS[2]

    def _select_comparisons(
        self,
        target: torch.Tensor,
        reference_groups: Sequence[str],
        candidate_identities: Sequence[str],
        pair_types: Sequence[str],
    ) -> tuple[list[RankingComparison], dict[str, int]]:
        buckets: dict[str, list[RankingComparison]] = {
            label: [] for label in GAP_BIN_LABELS
        }
        audit = {
            "excluded_close": 0,
            "excluded_duplicate": 0,
            "excluded_cross_action": 0,
        }
        batch_size = int(target.shape[0])
        detached_target = target.detach()
        for first in range(batch_size):
            for second in range(first + 1, batch_size):
                if reference_groups[first] != reference_groups[second]:
                    continue
                if (
                    pair_types[first] != "same_action"
                    or pair_types[second] != "same_action"
                ):
                    audit["excluded_cross_action"] += 1
                    continue
                if candidate_identities[first] == candidate_identities[second]:
                    audit["excluded_duplicate"] += 1
                    continue
                gap = float(
                    torch.abs(detached_target[first] - detached_target[second]).cpu()
                )
                if gap < self.minimum_proxy_gap:
                    audit["excluded_close"] += 1
                    continue
                if detached_target[first] > detached_target[second]:
                    higher, lower = first, second
                else:
                    higher, lower = second, first
                label = self._gap_bin(gap)
                buckets[label].append(
                    RankingComparison(
                        higher_index=higher,
                        lower_index=lower,
                        gap=gap,
                        gap_bin=label,
                    )
                )

        selected: list[RankingComparison] = []
        offsets = {label: 0 for label in GAP_BIN_LABELS}
        while len(selected) < self.maximum_ranking_pairs:
            made_progress = False
            for label in GAP_BIN_LABELS:
                offset = offsets[label]
                if offset >= len(buckets[label]):
                    continue
                selected.append(buckets[label][offset])
                offsets[label] += 1
                made_progress = True
                if len(selected) >= self.maximum_ranking_pairs:
                    break
            if not made_progress:
                break
        return selected, audit

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        reference_groups: Sequence[str],
        candidate_identities: Sequence[str],
        pair_types: Sequence[str],
    ) -> PairwiseLossResult:
        if predicted.ndim != 1 or target.ndim != 1:
            raise ValueError("Predicted scores and targets must be one-dimensional")
        if predicted.shape != target.shape:
            raise ValueError("Predicted scores and targets must have matching shapes")
        batch_size = int(predicted.shape[0])
        for name, values in (
            ("reference_groups", reference_groups),
            ("candidate_identities", candidate_identities),
            ("pair_types", pair_types),
        ):
            if len(values) != batch_size:
                raise ValueError(f"{name} length must match the batch size")

        regression = F.smooth_l1_loss(predicted, target, beta=self.beta)
        if self.lambda_rank == 0.0:
            zero = predicted.sum() * 0.0
            return PairwiseLossResult(
                total=regression,
                regression=regression,
                ranking=zero,
                eligible_pairs=0,
                gap_bin_counts={label: 0 for label in GAP_BIN_LABELS},
                excluded_close=0,
                excluded_duplicate=0,
                excluded_cross_action=0,
            )
        comparisons, audit = self._select_comparisons(
            target,
            reference_groups,
            candidate_identities,
            pair_types,
        )
        zero = predicted.sum() * 0.0
        gap_bin_counts = {label: 0 for label in GAP_BIN_LABELS}
        if not comparisons:
            ranking = zero
        else:
            higher_predictions = torch.stack(
                [predicted[item.higher_index] for item in comparisons]
            )
            lower_predictions = torch.stack(
                [predicted[item.lower_index] for item in comparisons]
            )
            ranking = F.margin_ranking_loss(
                higher_predictions,
                lower_predictions,
                torch.ones_like(higher_predictions),
                margin=self.margin,
            )
            for item in comparisons:
                gap_bin_counts[item.gap_bin] += 1
        total = regression + self.lambda_rank * ranking
        return PairwiseLossResult(
            total=total,
            regression=regression,
            ranking=ranking,
            eligible_pairs=len(comparisons),
            gap_bin_counts=gap_bin_counts,
            excluded_close=audit["excluded_close"],
            excluded_duplicate=audit["excluded_duplicate"],
            excluded_cross_action=audit["excluded_cross_action"],
        )
