"""Shared training-condition metadata (not an executable entrypoint)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ConditionSpec:
    name: str
    checkpoint_family: str


CONDITIONS = {
    "pairwise_smoothl1": ConditionSpec(
        "pairwise_smoothl1",
        "skeletongcl",
    ),
    "pairwise_smoothl1_rank": ConditionSpec(
        "pairwise_smoothl1_rank",
        "skeletongcl",
    ),
}
