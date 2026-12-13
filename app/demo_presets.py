"""Built-in conference demo sources without copying Fit3D videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


from project_paths import REPO_ROOT


@dataclass(frozen=True)
class DemoPreset:
    name: str
    display_name: str
    template_name: str
    exercise_type: str
    teacher_video: Path
    student_video: Path
    participant_count: int = 1
    source_type: str = "video"
    loop_video: bool = True


_DEMO_PRESETS = (
    DemoPreset(
        name="band_pull_apart",
        display_name="Band Pull Apart",
        template_name="fit3d_band_pull_apart_s03",
        exercise_type="band_pull_apart",
        teacher_video=(
            REPO_ROOT / "train/s03/videos/65906101/band_pull_apart.mp4"
        ),
        student_video=REPO_ROOT / "test/s02/videos/band_pull_apart.mp4",
    ),
    DemoPreset(
        name="dumbbell_reverse_lunge",
        display_name="Dumbbell Reverse Lunge",
        template_name="fit3d_dumbbell_reverse_lunge_s03",
        exercise_type="dumbbell_reverse_lunge",
        teacher_video=(
            REPO_ROOT
            / "train/s03/videos/65906101/dumbbell_reverse_lunge.mp4"
        ),
        student_video=(
            REPO_ROOT / "test/s02/videos/dumbbell_reverse_lunge.mp4"
        ),
    ),
    DemoPreset(
        name="dumbbell_scaptions",
        display_name="Dumbbell Scaption",
        template_name="fit3d_dumbbell_scaptions_s03",
        exercise_type="dumbbell_scaptions",
        teacher_video=(
            REPO_ROOT / "train/s03/videos/65906101/dumbbell_scaptions.mp4"
        ),
        student_video=(
            REPO_ROOT / "train/s04/videos/65906101/dumbbell_scaptions.mp4"
        ),
    ),
    DemoPreset(
        name="dumbbell_biceps_curls",
        display_name="Dumbbell Biceps Curls",
        template_name="fit3d_dumbbell_biceps_curls_s03",
        exercise_type="dumbbell_biceps_curls",
        teacher_video=(
            REPO_ROOT / "train/s03/videos/65906101/dumbbell_biceps_curls.mp4"
        ),
        student_video=(
            REPO_ROOT / "train/s04/videos/65906101/dumbbell_biceps_curls.mp4"
        ),
    ),
    DemoPreset(
        name="neutral_overhead_shoulder_press",
        display_name="Neutral Overhead Shoulder Press",
        template_name="fit3d_neutral_overhead_shoulder_press_s05",
        exercise_type="neutral_overhead_shoulder_press",
        teacher_video=(
            REPO_ROOT
            / "train/s05/videos/65906101/neutral_overhead_shoulder_press.mp4"
        ),
        student_video=(
            REPO_ROOT
            / "train/s09/videos/65906101/neutral_overhead_shoulder_press.mp4"
        ),
    ),
)


def list_demo_presets() -> tuple[DemoPreset, ...]:
    return _DEMO_PRESETS


def get_demo_preset(name: str) -> DemoPreset:
    for preset in _DEMO_PRESETS:
        if preset.name == name:
            return preset
    raise KeyError(f"Unknown demo preset: {name}")
