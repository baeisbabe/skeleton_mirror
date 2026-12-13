"""Validated configuration for approved Fit3D pairwise scopes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


FULL_ACTIONS = (
    "band_pull_apart",
    "barbell_row",
    "barbell_shrug",
    "clean_and_press",
    "deadlift",
    "drag_curl",
    "dumbbell_biceps_curls",
    "dumbbell_curl_trifecta",
    "dumbbell_hammer_curls",
    "dumbbell_high_pulls",
    "dumbbell_overhead_shoulder_press",
    "dumbbell_reverse_lunge",
    "dumbbell_scaptions",
    "neutral_overhead_shoulder_press",
    "one_arm_row",
    "overhead_extension_thruster",
    "overhead_trap_raises",
    "side_lateral_raise",
    "squat",
    "standing_ab_twists",
    "w_raise",
    "warmup_10",
    "warmup_17",
    "warmup_18",
    "warmup_2",
    "warmup_3",
    "warmup_4",
    "warmup_7",
    "warmup_9",
)
FULL_EXCLUDED_ACTIONS = (
    "barbell_dead_row",
    "burpees",
    "diamond_pushup",
    "man_maker",
    "mule_kick",
    "pushup",
    "walk_the_box",
    "warmup_1",
    "warmup_11",
    "warmup_12",
    "warmup_13",
    "warmup_14",
    "warmup_15",
    "warmup_16",
    "warmup_19",
    "warmup_5",
    "warmup_6",
    "warmup_8",
)


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PairwiseConfig:
    schema_version: str
    source_directory: str
    train_subjects: tuple[str, ...]
    validation_subjects: tuple[str, ...]
    test_subjects: tuple[str, ...]
    cameras: tuple[str, ...]
    reference_camera: str
    actions: tuple[str, ...]
    excluded_actions: tuple[str, ...]
    mediapipe: dict[str, Any]
    resample_frames: int
    window_frames: int
    phase_starts: tuple[int, ...]
    vicon: dict[str, Any]
    downstream_loss: dict[str, Any]
    pilot_expectations: dict[str, int] = field(default_factory=dict)

    @property
    def all_subjects(self) -> tuple[str, ...]:
        return self.train_subjects + self.validation_subjects + self.test_subjects

    def logical_split(self, subject: str) -> str:
        for name, members in (
            ("train", self.train_subjects),
            ("validation", self.validation_subjects),
            ("test", self.test_subjects),
        ):
            if subject in members:
                return name
        raise ValueError(f"Subject is outside the fixed split: {subject}")

    def reference_contract_fields(self) -> tuple[str, ...]:
        return tuple(self.downstream_loss["same_reference_fields"])

    @property
    def preprocessing_contract_id(self) -> str:
        return _canonical_sha256(
            {
                "schema_version": self.schema_version,
                "mediapipe": self.mediapipe,
                "vicon": self.vicon,
                "temporal": {
                    "resample_frames": self.resample_frames,
                    "window_frames": self.window_frames,
                    "phase_starts": self.phase_starts,
                },
            }
        )

    def requested_scope_id(
        self,
        subject: str,
        cameras: Iterable[str],
        actions: Iterable[str],
    ) -> str:
        return _canonical_sha256(
            {
                "preprocessing_contract_id": self.preprocessing_contract_id,
                "subject": subject,
                "logical_split": self.logical_split(subject),
                "cameras": sorted(set(cameras)),
                "actions": sorted(set(actions)),
            }
        )


def _validate(config: PairwiseConfig) -> None:
    groups = (
        set(config.train_subjects),
        set(config.validation_subjects),
        set(config.test_subjects),
    )
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("Fixed subject splits overlap")
    if len(config.all_subjects) != 8 or len(set(config.all_subjects)) != 8:
        raise ValueError("Expected eight unique Fit3D subjects")
    if not config.actions or len(config.actions) != len(set(config.actions)):
        raise ValueError("Actions must be non-empty and unique")
    if len(config.excluded_actions) != len(set(config.excluded_actions)):
        raise ValueError("Excluded actions must be unique")
    if set(config.actions) & set(config.excluded_actions):
        raise ValueError("Approved and excluded actions overlap")
    if not config.cameras or len(config.cameras) != len(set(config.cameras)):
        raise ValueError("Candidate cameras must be non-empty and unique")
    if config.reference_camera not in config.cameras:
        raise ValueError("Reference camera is not in candidate cameras")
    if (
        config.resample_frames,
        config.window_frames,
        config.phase_starts,
    ) != (128, 64, (0, 16, 32, 48, 64)):
        raise ValueError("Temporal protocol differs from the approved design")
    if config.mediapipe.get("version") != "0.10.20":
        raise ValueError("MediaPipe version differs from the approved design")
    required_loss = {
        "smooth_l1_beta": 0.1,
        "ranking_margin": 0.05,
        "minimum_proxy_gap": 0.10,
        "maximum_ranking_pairs_per_batch": 128,
    }
    for key, expected_value in required_loss.items():
        if config.downstream_loss.get(key) != expected_value:
            raise ValueError(f"Downstream loss contract differs for {key}")
    if config.downstream_loss.get("lambda_rank") not in (0.0, 0.2):
        raise ValueError("Downstream loss contract differs for lambda_rank")
    pilot_counts = {"jobs": 24, "repetitions": 121, "windows": 605}
    full_counts = {"jobs": 928, "repetitions": 4772, "windows": 23860}
    if config.pilot_expectations == pilot_counts:
        if config.cameras != ("65906101",):
            raise ValueError("Pilot camera differs from the approved design")
        if config.actions != (
            "squat",
            "dumbbell_reverse_lunge",
            "deadlift",
        ):
            raise ValueError("Pilot actions differ from the approved design")
        if config.downstream_loss.get("lambda_rank") != 0.0:
            raise ValueError("Pilot lambda_rank must be zero")
    elif config.pilot_expectations == full_counts:
        if config.cameras != (
            "50591643",
            "58860488",
            "60457274",
            "65906101",
        ):
            raise ValueError("Full-scope cameras differ from the audited design")
        if config.reference_camera != "65906101":
            raise ValueError("Full-scope reference camera differs from the audited design")
        if config.actions != FULL_ACTIONS:
            raise ValueError("Full-scope actions differ from the audited design")
        if config.excluded_actions != FULL_EXCLUDED_ACTIONS:
            raise ValueError("Full-scope excluded actions differ from the audited design")
        if config.downstream_loss.get("lambda_rank") != 0.0:
            raise ValueError("Full-scope lambda_rank must be zero")
    elif config.pilot_expectations:
        raise ValueError("Configured expectations do not match an audited Fit3D scope")


def load_config(path: Path) -> PairwiseConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    subjects = data["subjects"]
    temporal = data["temporal"]
    config = PairwiseConfig(
        schema_version=str(data["schema_version"]),
        source_directory=str(data["source_directory"]),
        train_subjects=tuple(subjects["train"]),
        validation_subjects=tuple(subjects["validation"]),
        test_subjects=tuple(subjects["test"]),
        cameras=tuple(data["cameras"]),
        reference_camera=str(data["reference_camera"]),
        actions=tuple(data["actions"]),
        excluded_actions=tuple(data["excluded_actions"]),
        mediapipe=dict(data["mediapipe"]),
        resample_frames=int(temporal["resample_frames"]),
        window_frames=int(temporal["window_frames"]),
        phase_starts=tuple(int(value) for value in temporal["phase_starts"]),
        vicon=dict(data["vicon"]),
        downstream_loss=dict(data["downstream_loss"]),
        pilot_expectations={
            str(key): int(value)
            for key, value in data.get("pilot_expectations", {}).items()
        },
    )
    _validate(config)
    return config
