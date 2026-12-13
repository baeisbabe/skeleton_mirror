"""Single non-technical Tkinter UI for one-to-four participant sessions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
import torch

from project_paths import REPO_ROOT
from app.demo_presets import DemoPreset, list_demo_presets
from app.audio import BackgroundMusicPlayer
from app.runtime import (
    STUDENT_LABELS,
    FitnessRuntime,
    RuntimeFrame,
    RuntimeSettings,
    StudentState,
)
from app.template_store import list_available_templates, load_template_meta, resolve_repo_path


BG = "#0b1220"
CARD = "#162033"
CARD_ALT = "#1d2a42"
TEXT = "#f4f7fb"
MUTED = "#9eabc0"
ACCENT = "#4f8cff"
GOOD = "#30c985"
SCORE_GOOD = GOOD
SCORE_WARNING = "#f4c95d"
SCORE_WEAK = "#ef5a66"
SCORE_WAITING = "#6f7d92"
SCORE_UPDATE_INTERVAL_SECONDS = 0.3
VIDEO_COLUMN_WEIGHTS = (1, 1)


def enable_high_dpi() -> None:
    """Render at native display resolution, not Windows bitmap virtualization.

    Must run before creating Tk. Changes this process only, never OS settings.
    Prefer system awareness for Tk 8.6: per-monitor v2 can resize its native
    widgets inconsistently on mixed-DPI displays.
    """
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def action_display_name(name: str | None) -> str:
    """Human-readable caption only; never change the actual template identifier."""
    name = name or "尚未選擇動作"
    for preset in list_demo_presets():
        if preset.template_name == name:
            return preset.display_name
    return name.replace("_", " ").title()


def resolve_demo_source(path: Path, templates_dir: Path) -> Path:
    """Worktrees can reuse the original videos next to the shared templates."""
    if path.exists():
        return path
    try:
        relative = path.relative_to(REPO_ROOT)
    except ValueError:
        return path
    shared = templates_dir.parent / relative
    return shared if shared.exists() else path


def configure_changed(widget: tk.Widget, **values) -> None:
    """Avoid repainting static labels when the displayed content did not change."""
    changes = {key: value for key, value in values.items()
               if str(widget.cget(key)) != str(value)}
    if changes:
        widget.configure(**changes)

@dataclass(frozen=True)
class ScoreWindowView:
    """What one student tab shows: the grade of the last repetition (no number),
    the recent grades and the skeleton-rule advice (no rule scores)."""

    label: str
    grade: str
    grade_color: str
    detail: str
    recent: str
    feedback: str = ""


@dataclass
class ScoreWindowVisibility:
    visible: bool = True

    def hide(self) -> None:
        self.visible = False

    def show(self) -> None:
        self.visible = True


def score_color(score: Optional[float]) -> str:
    if score is None or not np.isfinite(float(score)):
        return SCORE_WAITING
    if float(score) < 50.0:
        return SCORE_WEAK
    if float(score) < 70.0:
        return SCORE_WARNING
    return SCORE_GOOD


GRADE_COLORS = {"好": SCORE_GOOD, "普通": SCORE_WARNING, "需加強": SCORE_WEAK}


def feedback_text(state: StudentState) -> str:
    """Skeleton-rule advice for the score window (no rule scores are shown).

    Runtime lines look like "<prefix><full-width colon><advice>" (e.g. "this repetition" / "N of the last 5
    repetitions"); the prefix becomes a heading line so a sentence is never split between
    the prefix and the advice.
    """

    advice = state.score_breakdown.get("advice")
    if not advice:
        return "做完一下後顯示建議"
    lines: list[str] = []
    heading = None
    for line in advice:
        prefix, sep, message = str(line).partition("：")
        if not sep:
            lines.append(f"・{line}")
            heading = None
            continue
        if prefix != heading:
            lines.append(f"{prefix}")
            heading = prefix
        lines.append(f"・{message}")
    return "\n".join(lines)


def build_score_window_view(state: StudentState) -> ScoreWindowView:
    breakdown = state.score_breakdown
    grade = breakdown.get("rep_grade")
    if grade is None:
        return ScoreWindowView(label=state.label, grade="等待中", grade_color=SCORE_WAITING,
                               detail="做完第一下後評分", recent="", feedback=feedback_text(state))
    recent = breakdown.get("recent_grades") or []
    return ScoreWindowView(
        label=state.label,
        grade=str(grade),
        grade_color=GRADE_COLORS.get(grade, SCORE_WAITING),
        detail=f"第 {int(breakdown.get('rep_index', 0))} 下",
        recent="最近：" + "　".join(recent),
        feedback=feedback_text(state),
    )


def camera_frame_for_display(result: RuntimeFrame) -> np.ndarray:
    """Return the complete camera frame; detections must never drive UI cropping."""

    return result.student_frame


def video_canvas_size(widget_width: int, widget_height: int) -> tuple[int, int]:
    """Use the realized video panel size with a sensible first-frame fallback."""

    if widget_width <= 1 or widget_height <= 1:
        return 960, 540
    return max(1, int(widget_width) - 4), max(1, int(widget_height) - 4)


def next_frame_delay_ms(source_fps: float, elapsed_seconds: float) -> int:
    """Keep source cadence without adding a fixed delay after frame processing."""

    fps = float(source_fps)
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 30.0
    elapsed = max(0.0, float(elapsed_seconds))
    remaining = (1.0 / fps) - elapsed
    return max(1, int(round(remaining * 1000.0)))


def fit_frame_dimensions(
    source_width: int,
    source_height: int,
    canvas_width: int,
    canvas_height: int,
) -> tuple[int, int]:
    if min(source_width, source_height, canvas_width, canvas_height) <= 0:
        return 1, 1
    scale = min(canvas_width / source_width, canvas_height / source_height)
    return (
        max(1, int(round(source_width * scale))),
        max(1, int(round(source_height * scale))),
    )


@dataclass
class SetupFormState:
    template_name: Optional[str] = None
    participant_count: int = 1
    source_type: str = "camera"
    camera_index: int = 0
    video_path: Optional[Path] = None
    loop_video: bool = False
    music_path: Optional[Path] = None
    technical_details_expanded: bool = False

    def to_runtime_settings(self) -> RuntimeSettings:
        return RuntimeSettings(
            template_name=self.template_name,
            participant_count=self.participant_count,
            source_type=self.source_type,
            camera_index=self.camera_index,
            video_path=self.video_path,
            loop_video=self.loop_video,
            music_path=self.music_path,
        )


def apply_demo_preset_to_form(
    state: SetupFormState,
    preset: DemoPreset,
) -> SetupFormState:
    return replace(
        state,
        template_name=preset.template_name,
        participant_count=preset.participant_count,
        source_type=preset.source_type,
        video_path=preset.student_video,
        loop_video=preset.loop_video,
    )


def frame_to_photo(frame: np.ndarray, width: int, height: int) -> tk.PhotoImage:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if frame is not None and frame.size:
        source_h, source_w = frame.shape[:2]
        fitted_width, fitted_height = fit_frame_dimensions(
            source_w, source_h, width, height
        )
        interpolation = cv2.INTER_AREA if fitted_width < source_w else cv2.INTER_CUBIC
        resized = cv2.resize(frame, (fitted_width, fitted_height), interpolation=interpolation)
        y = (height - resized.shape[0]) // 2
        x = (width - resized.shape[1]) // 2
        canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    payload = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
    return tk.PhotoImage(data=payload, format="PPM")


class ScoreWindow:
    """Movable score-only window; closing it hides rather than ends the session."""

    _STYLE_BY_COLOR = {
        SCORE_GOOD: "ScoreGood.Horizontal.TProgressbar",
        SCORE_WARNING: "ScoreWarning.Horizontal.TProgressbar",
        SCORE_WEAK: "ScoreWeak.Horizontal.TProgressbar",
        SCORE_WAITING: "ScoreWaiting.Horizontal.TProgressbar",
    }

    def __init__(
        self,
        owner: tk.Tk,
        student_labels: tuple[str, ...],
        action_name: str,
    ) -> None:
        self.visibility = ScoreWindowVisibility()
        self.window = tk.Toplevel(owner)
        self.window.title("Fitness Mirror｜分數")
        height = min(840, owner.winfo_screenheight() - 100)
        self.window.geometry(f"540x{height}")
        self.window.minsize(460, 620)
        self.window.configure(bg=BG)
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        self.metric_widgets: dict[str, dict[str, dict[str, object]]] = {}
        self.feedback_labels: dict[str, tk.Label] = {}

        style = ttk.Style(self.window)
        style.layout("Score.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
                ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"}),
            ]}),
        ])
        style.configure("Score.Vertical.TScrollbar", background="#6f7d92",
                        troughcolor=CARD, bordercolor=CARD, lightcolor="#6f7d92",
                        darkcolor="#6f7d92", borderwidth=0, arrowsize=8,
                        width=8, gripcount=0)
        style.map("Score.Vertical.TScrollbar", background=[("active", MUTED)],
                  lightcolor=[("active", MUTED)], darkcolor=[("active", MUTED)])
        style.configure(
            "ScoreGood.Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=SCORE_GOOD,
            lightcolor=SCORE_GOOD,
            darkcolor=SCORE_GOOD,
            bordercolor=CARD_ALT,
            thickness=22,
        )
        style.configure(
            "ScoreWarning.Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=SCORE_WARNING,
            lightcolor=SCORE_WARNING,
            darkcolor=SCORE_WARNING,
            bordercolor=CARD_ALT,
            thickness=22,
        )
        style.configure(
            "ScoreWeak.Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=SCORE_WEAK,
            lightcolor=SCORE_WEAK,
            darkcolor=SCORE_WEAK,
            bordercolor=CARD_ALT,
            thickness=22,
        )
        style.configure(
            "ScoreWaiting.Horizontal.TProgressbar",
            troughcolor=CARD_ALT,
            background=SCORE_WAITING,
            lightcolor=SCORE_WAITING,
            darkcolor=SCORE_WAITING,
            bordercolor=CARD_ALT,
            thickness=22,
        )

        header = tk.Frame(self.window, bg=BG, padx=22, pady=18)
        header.pack(fill="x")
        tk.Label(
            header,
            text="動作品質",
            bg=BG,
            fg=TEXT,
            font=("Microsoft JhengHei UI", 23, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text=action_display_name(action_name),
            bg=BG,
            fg=MUTED,
            font=("Microsoft JhengHei UI", 13),
        ).pack(anchor="w", pady=(3, 0))

        legend = tk.Frame(self.window, bg=BG)
        legend.pack(fill="x", padx=22, pady=(0, 16))
        for text, color in (("●  好", SCORE_GOOD), ("●  普通", SCORE_WARNING), ("●  需加強", SCORE_WEAK)):
            tk.Label(legend, text=text, bg=BG, fg=color,
                     font=("Microsoft JhengHei UI", 11)).pack(side="left", padx=(0, 20))
        tk.Label(legend, text="每做完一下更新", bg=BG, fg=MUTED,
                 font=("Microsoft JhengHei UI", 11)).pack(side="right")
        notebook = ttk.Notebook(self.window)
        notebook.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        for label in student_labels:
            tab = tk.Frame(notebook, bg=CARD, padx=20, pady=14)
            notebook.add(tab, text=f"學生 {label}")
            self.metric_widgets[label] = {}
            tk.Label(tab, text="這一下", bg=CARD, fg=MUTED,
                     font=("Microsoft JhengHei UI", 13)).pack(anchor="w")
            grade = tk.Label(tab, text="等待中", bg=CARD, fg=SCORE_WAITING,
                             font=("Microsoft JhengHei UI", 52, "bold"))
            grade.pack(anchor="w")
            detail = tk.Label(tab, text="", bg=CARD, fg=MUTED, anchor="w",
                              font=("Microsoft JhengHei UI", 11))
            detail.pack(fill="x")
            recent = tk.Label(tab, text="", bg=CARD, fg=TEXT, anchor="w",
                              font=("Microsoft JhengHei UI", 13))
            recent.pack(fill="x", pady=(8, 0))
            ttk.Separator(tab).pack(fill="x", pady=(14, 10))
            tk.Label(tab, text="動作建議", bg=CARD, fg=TEXT,
                     font=("Microsoft JhengHei UI", 15, "bold")).pack(anchor="w")
            feedback = tk.Label(tab, text="", bg=CARD, fg=SCORE_WARNING, justify="left", anchor="w",
                                font=("Microsoft JhengHei UI", 16, "bold"), wraplength=440)
            feedback.pack(fill="x", pady=(6, 0))
            feedback.bind("<Configure>", lambda e, w=feedback: w.configure(wraplength=max(200, e.width - 8)))
            self.metric_widgets[label].update({"grade": grade, "detail": detail, "recent": recent})
            self.feedback_labels[label] = feedback

    def update_students(self, students: tuple[StudentState, ...]) -> None:
        states = {state.label: state for state in students}
        for label, widgets in self.metric_widgets.items():
            state = states.get(label, StudentState(label))
            view = build_score_window_view(state)
            configure_changed(widgets["grade"], text=view.grade, fg=view.grade_color)
            configure_changed(widgets["detail"], text=view.detail)
            configure_changed(widgets["recent"], text=view.recent)
            feedback_label = self.feedback_labels.get(label)
            if feedback_label is not None:
                configure_changed(feedback_label, text=view.feedback)

    def hide(self) -> None:
        self.visibility.hide()
        self.window.withdraw()

    def show(self) -> None:
        self.visibility.show()
        self.window.deiconify()
        self.window.lift()

    def destroy(self) -> None:
        if self.window.winfo_exists():
            self.window.destroy()


class FitnessMirrorApp:
    def __init__(
        self,
        root: tk.Tk,
        *,
        checkpoint_path: Path,
        pose_model_path: Path | None,
        templates_dir: Path,
    ) -> None:
        self.root = root
        self.checkpoint_path = checkpoint_path
        self.pose_model_path = pose_model_path
        self.templates_dir = templates_dir
        self.runtime: FitnessRuntime | None = None
        self.photos: list[tk.PhotoImage] = []
        self.score_window: ScoreWindow | None = None
        self.next_score_update = 0.0
        self._tick_after_id: str | None = None
        self._preview_after_id: str | None = None
        self._preview_frames: dict[str, np.ndarray | None] = {}
        self._preview_photos: list[tk.PhotoImage] = []
        self._fullscreen = False
        self._loading = False
        root.title("Fitness Mirror · 動作訓練")
        root.geometry("1360x820")
        root.minsize(1080, 700)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._style()
        root.bind("<F11>", self._toggle_fullscreen)
        root.bind("<Escape>", self._exit_fullscreen)
        root.bind("<space>", self._pause_shortcut)
        self.show_setup()

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font", ("Microsoft JhengHei UI", 11))
        style.configure("TCombobox", padding=8, fieldbackground=CARD_ALT,
                        background=CARD_ALT, foreground=TEXT, arrowcolor=ACCENT,
                        bordercolor=CARD_ALT)
        style.map("TCombobox", fieldbackground=[("readonly", CARD_ALT)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", CARD_ALT)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(18, 10), background=BG, foreground=MUTED)
        style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        style.configure("Vertical.TScrollbar", background=CARD_ALT, troughcolor=CARD, borderwidth=0)

    def _button(self, parent, text, command, *, primary=False, quiet=False):
        color = ACCENT if primary else (BG if quiet else CARD_ALT)
        return tk.Button(parent, text=text, command=command, bg=color,
                         fg="white" if primary else TEXT, activebackground="#3978ee" if primary else CARD_ALT,
                         activeforeground="white" if primary else TEXT, relief="flat", borderwidth=0,
                         cursor="hand2", padx=20, pady=12,
                         font=("Microsoft JhengHei UI", 11, "bold"))

    def _cancel_callbacks(self) -> None:
        for attr in ("_tick_after_id", "_preview_after_id"):
            callback = getattr(self, attr)
            if callback is not None:
                self.root.after_cancel(callback)
                setattr(self, attr, None)

    def _clear(self) -> None:
        self._cancel_callbacks()
        for child in self.root.winfo_children():
            child.destroy()
        self.photos.clear()
        self._preview_photos.clear()

    def show_setup(self) -> None:
        if self.score_window is not None:
            self.score_window.destroy()
            self.score_window = None
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self._clear()
        outer = tk.Frame(self.root, bg=BG, padx=32, pady=24)
        outer.pack(fill="both", expand=True)
        top = tk.Frame(outer, bg=BG)
        top.pack(fill="x")
        tk.Label(top, text="FM  /  FITNESS MIRROR", fg=ACCENT, bg=BG,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(outer, text="專注動作，看見差異。", fg=TEXT, bg=BG,
                 font=("Microsoft JhengHei UI", 28, "bold")).pack(anchor="w", pady=(24, 6))
        tk.Label(outer, text="選好教練與學生來源，即可開始並排比較。分數在獨立視窗呈現。",
                 fg=MUTED, bg=BG).pack(anchor="w", pady=(0, 24))
        bottom = tk.Frame(outer, bg=BG)
        bottom.pack(side="bottom", fill="x", pady=(18, 0))
        self.status_label = tk.Label(bottom, text="準備就緒後，點選開始訓練。", fg=MUTED,
                                     bg=BG, anchor="w", wraplength=650)
        self.status_label.pack(side="left", fill="x", expand=True)
        self.start_button = self._button(bottom, "開始訓練  →", self.start, primary=True)
        self.start_button.pack(side="right")
        content = tk.Frame(outer, bg=BG)
        content.pack(fill="both", expand=True)
        content.grid_columnconfigure(0, weight=0, minsize=440)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(0, weight=1)
        card = tk.Frame(content, bg=CARD, padx=22, pady=20)
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 20))
        tk.Label(card, text="01  訓練設定", fg=ACCENT, bg=CARD,
                 font=("Microsoft JhengHei UI", 14, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 14))
        templates = list_available_templates(self.templates_dir)
        self.demo_presets = list_demo_presets()
        templates = sorted(
            set(templates).union(preset.template_name for preset in self.demo_presets)
        )
        self.demo_by_display = {
            preset.display_name: preset for preset in self.demo_presets
        }
        if not hasattr(self, "demo_var"):
            self.demo_var = tk.StringVar(value="手動設定")
            self.template_var = tk.StringVar(value=templates[0] if templates else "")
            self.people_var = tk.IntVar(value=1)
            self.source_var = tk.StringVar(value="camera")
            self.camera_var = tk.IntVar(value=0)
            self.video_var = tk.StringVar()
            self.music_var = tk.StringVar()
            self.loop_var = tk.BooleanVar(value=False)

        def label(text: str, row: int) -> None:
            tk.Label(card, text=text, fg=TEXT, bg=CARD, font=("Microsoft JhengHei UI", 11, "bold")).grid(row=row, column=0, sticky="w", pady=10)

        label("快速配對", 1)
        demo = ttk.Combobox(
            card,
            textvariable=self.demo_var,
            values=("手動設定", *self.demo_by_display),
            state="readonly",
            width=22,
        )
        demo.grid(row=1, column=1, sticky="ew", padx=(14, 0))
        demo.bind("<<ComboboxSelected>>", self._apply_demo_selection)
        label("教練範本", 2)
        template_combo = ttk.Combobox(card, textvariable=self.template_var, values=templates, state="readonly", width=22)
        template_combo.grid(row=2, column=1, sticky="ew", padx=(14, 0))
        template_combo.bind("<<ComboboxSelected>>", self._manual_template_selected)
        label("參與人數", 3)
        people = tk.Frame(card, bg=CARD)
        people.grid(row=3, column=1, sticky="w", padx=(8, 0))
        for count in range(1, 5):
            tk.Radiobutton(people, text=f"{count} 人", variable=self.people_var, value=count, bg=CARD, fg=TEXT, selectcolor=CARD_ALT, activebackground=CARD, activeforeground=TEXT).pack(side="left", padx=6)
        label("學生來源", 4)
        source = tk.Frame(card, bg=CARD)
        source.grid(row=4, column=1, sticky="w", padx=(8, 0))
        tk.Radiobutton(source, text="攝影機", variable=self.source_var, value="camera", command=self._refresh_source, bg=CARD, fg=TEXT, selectcolor=CARD_ALT, activebackground=CARD, activeforeground=TEXT).pack(side="left", padx=6)
        tk.Radiobutton(source, text="影片", variable=self.source_var, value="video", command=self._refresh_source, bg=CARD, fg=TEXT, selectcolor=CARD_ALT, activebackground=CARD, activeforeground=TEXT).pack(side="left", padx=6)
        self.source_frame = tk.Frame(card, bg=CARD)
        self.source_frame.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(10, 20))
        tk.Label(card, text="背景音樂 · 選填", bg=CARD, fg=MUTED).grid(row=6, column=0, columnspan=2, sticky="w")
        music = tk.Frame(card, bg=CARD)
        music.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        tk.Entry(music, textvariable=self.music_var, bg=CARD_ALT, fg=TEXT, insertbackground=TEXT, relief="flat").pack(side="left", fill="x", expand=True, ipady=8)
        tk.Button(music, text="瀏覽", command=lambda: self._browse(self.music_var, [("Audio", "*.mp3 *.wav *.m4a *.wma")]), bg=CARD_ALT, fg=TEXT, relief="flat", padx=16, pady=8).pack(side="left", padx=(8, 0))
        card.columnconfigure(1, weight=1)
        preview = tk.Frame(content, bg=CARD, padx=20, pady=20)
        preview.grid(row=0, column=1, sticky="nsew")
        tk.Label(preview, text="02  畫面預覽", bg=CARD, fg=ACCENT,
                 font=("Microsoft JhengHei UI", 14, "bold")).pack(anchor="w")
        self.preview_title = tk.Label(preview, bg=CARD, fg=TEXT,
                                      font=("Microsoft JhengHei UI", 17, "bold"), anchor="w")
        self.preview_title.pack(fill="x", pady=(16, 12))
        self.preview_title.bind("<Configure>", lambda e: configure_changed(
            self.preview_title, wraplength=max(100, e.width - 4)))
        pair = tk.Frame(preview, bg=CARD)
        pair.pack(fill="both", expand=True)
        pair.grid_rowconfigure(0, weight=1)
        self.preview_labels = {}
        for index, (key, title) in enumerate((("student", "學生 / LEFT"), ("teacher", "教練 / RIGHT"))):
            pair.grid_columnconfigure(index, weight=1, uniform="preview")
            panel = tk.Frame(pair, bg=BG)
            panel.grid(row=0, column=index, sticky="nsew", padx=(0, 5) if index == 0 else (5, 0))
            panel.grid_propagate(False)
            panel.grid_columnconfigure(0, weight=1)
            panel.grid_rowconfigure(1, weight=1)
            tk.Label(panel, text=title, bg=BG, fg=MUTED, pady=12).grid(row=0, column=0)
            widget = tk.Label(panel, bg="#080d16", fg=MUTED, wraplength=180)
            widget.grid(row=1, column=0, sticky="nsew")
            widget.bind("<Configure>", self._queue_preview_render)
            self.preview_labels[key] = widget
        tk.Label(preview, text="等寬雙畫面  ·  完整影像不裁切  ·  保持原始比例", fg=MUTED,
                 bg=CARD, font=("Microsoft JhengHei UI", 10)).pack(anchor="w", pady=(16, 0))
        self._refresh_source()

    def _browse(self, variable: tk.StringVar, filetypes) -> None:
        path = filedialog.askopenfilename(filetypes=filetypes)
        if path:
            variable.set(path)
            if variable is self.video_var:
                self._refresh_previews()

    def _manual_template_selected(self, _event=None) -> None:
        self.demo_var.set("手動設定")
        self._refresh_previews()

    def _refresh_previews(self) -> None:
        if not hasattr(self, "preview_labels"):
            return
        self.preview_title.configure(text=action_display_name(self.template_var.get()))
        teacher_path = None
        try:
            directory = self.templates_dir / self.template_var.get()
            meta = load_template_meta(directory)
            raw = meta.get("teacher_video") or meta.get("source_video")
            if raw:
                teacher_path = resolve_repo_path(raw, directory)
        except (OSError, ValueError):
            pass
        preset = next((p for p in self.demo_presets if p.template_name == self.template_var.get()), None)
        if teacher_path is None and preset:
            teacher_path = resolve_demo_source(preset.teacher_video, self.templates_dir)
        student_path = Path(self.video_var.get()) if self.source_var.get() == "video" and self.video_var.get() else None
        for key, path in (("student", student_path), ("teacher", teacher_path)):
            frame = None
            if path is not None and path.is_file():
                capture = cv2.VideoCapture(str(path))
                try:
                    ok, image = capture.read()
                    if ok:
                        frame = image
                finally:
                    capture.release()
            self._preview_frames[key] = frame
        self._queue_preview_render()

    def _queue_preview_render(self, _event=None) -> None:
        if self._preview_after_id is not None:
            self.root.after_cancel(self._preview_after_id)
        self._preview_after_id = self.root.after(80, self._render_previews)

    def _render_previews(self) -> None:
        self._preview_after_id = None
        photos = []
        for key, widget in self.preview_labels.items():
            frame = self._preview_frames.get(key)
            if frame is None:
                text = "選擇學生影片" if key == "student" else "尚無可用教練預覽"
                if key == "student" and self.source_var.get() == "camera":
                    text = "攝影機\n開始訓練後啟用"
                widget.configure(image="", text=text)
            else:
                width, height = video_canvas_size(widget.winfo_width(), widget.winfo_height())
                photo = frame_to_photo(frame, width, height)
                widget.configure(image=photo, text="")
                photos.append(photo)
        self._preview_photos = photos

    def _apply_demo_selection(self, _event=None) -> None:
        preset = self.demo_by_display.get(self.demo_var.get())
        if preset is None:
            return
        current = SetupFormState(
            template_name=self.template_var.get() or None,
            participant_count=self.people_var.get(),
            source_type=self.source_var.get(),
            camera_index=self.camera_var.get(),
            video_path=Path(self.video_var.get()) if self.video_var.get() else None,
            loop_video=self.loop_var.get(),
            music_path=Path(self.music_var.get()) if self.music_var.get() else None,
        )
        updated = apply_demo_preset_to_form(current, preset)
        self.template_var.set(updated.template_name or "")
        self.people_var.set(updated.participant_count)
        self.source_var.set(updated.source_type)
        self.video_var.set(str(resolve_demo_source(updated.video_path, self.templates_dir)) if updated.video_path else "")
        self.loop_var.set(updated.loop_video)
        self._refresh_source()

    def _refresh_source(self) -> None:
        for child in self.source_frame.winfo_children():
            child.destroy()
        if self.source_var.get() == "camera":
            tk.Label(self.source_frame, text="攝影機編號", bg=CARD, fg=MUTED).pack(side="left")
            tk.Spinbox(self.source_frame, from_=0, to=9, textvariable=self.camera_var, width=5, bg=CARD_ALT, fg=TEXT, buttonbackground=CARD_ALT, relief="flat").pack(side="left", padx=12, ipady=6)
        else:
            entry = tk.Entry(self.source_frame, textvariable=self.video_var, bg=CARD_ALT,
                             fg=TEXT, insertbackground=TEXT, relief="flat")
            entry.pack(side="left", fill="x", expand=True, ipady=8)
            entry.bind("<FocusOut>", lambda e: self._refresh_previews())
            entry.bind("<Return>", lambda e: self._refresh_previews())
            tk.Button(self.source_frame, text="瀏覽", command=lambda: self._browse(self.video_var, [("Video", "*.mp4 *.avi *.mov *.mkv")]), bg=CARD_ALT, fg=TEXT, relief="flat", padx=16, pady=8).pack(side="left", padx=(8, 0))
            tk.Checkbutton(self.source_frame, text="循環", variable=self.loop_var, bg=CARD, fg=TEXT, selectcolor=CARD_ALT, activebackground=CARD).pack(side="left", padx=8)
        self._refresh_previews()

    def start(self) -> None:
        if self._loading:
            return
        self._loading = True
        self.start_button.configure(state="disabled", text="載入中…")
        music = None
        try:
            form = SetupFormState(
                template_name=self.template_var.get() or None,
                participant_count=self.people_var.get(),
                source_type=self.source_var.get(),
                camera_index=self.camera_var.get(),
                video_path=Path(self.video_var.get()) if self.video_var.get() else None,
                loop_video=self.loop_var.get(),
                music_path=Path(self.music_var.get()) if self.music_var.get() else None,
            )
            settings = form.to_runtime_settings()
            music = BackgroundMusicPlayer(settings.music_path)
            self.status_label.configure(text="正在載入骨架與評分模型…")
            self.root.update_idletasks()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.runtime = FitnessRuntime.open(
                settings,
                checkpoint_path=self.checkpoint_path,
                pose_model_path=self.pose_model_path,
                templates_dir=self.templates_dir,
                device=device,
                music_player=music,
            )
            music.play()
            self.show_runtime()
        except Exception as error:
            if self.runtime is not None:
                self.runtime.close()
                self.runtime = None
            if music is not None:
                music.close()
            if not self.status_label.winfo_exists():
                self.show_setup()
            self.status_label.configure(text=str(error))
            messagebox.showerror("無法開始", str(error))
        finally:
            self._loading = False
            if self.start_button.winfo_exists():
                self.start_button.configure(state="normal", text="開始訓練  →")

    def show_runtime(self) -> None:
        self._clear()
        header = tk.Frame(self.root, bg=BG, padx=24, pady=20)
        header.pack(fill="x")
        caption = tk.Frame(header, bg=BG)
        caption.pack(side="left")
        self.session_label = tk.Label(caption, text=action_display_name(self.runtime.settings.template_name),
                                      fg=TEXT, bg=BG, font=("Microsoft JhengHei UI", 19, "bold"))
        self.session_label.pack(anchor="w")
        source = "攝影機" if self.runtime.settings.source_type == "camera" else "影片比較"
        tk.Label(caption, text=f"{source}   /   {self.runtime.settings.participant_count} 位學生",
                 fg=MUTED, bg=BG, font=("Microsoft JhengHei UI", 10)).pack(anchor="w", pady=(3, 0))
        self.playback_status = tk.Label(header, text="●  訓練中", bg=CARD, fg=ACCENT,
                                        padx=16, pady=9, font=("Microsoft JhengHei UI", 11, "bold"))
        self.playback_status.pack(side="right")
        footer = tk.Frame(self.root, bg=BG, padx=24, pady=16)
        footer.pack(side="bottom", fill="x")
        self.pause_button = self._button(footer, "暫停", self._toggle_pause, primary=True)
        self.pause_button.pack(side="left")
        self._button(footer, "重新開始", self._reset_session).pack(side="left", padx=10)
        self._button(footer, "分數視窗 ↗", self._show_score_window).pack(side="left")
        self._button(footer, "返回設定", self.show_setup, quiet=True).pack(side="right")
        self._button(footer, "全螢幕", self._toggle_fullscreen).pack(side="right", padx=10)
        body = tk.Frame(self.root, bg=BG, padx=24, pady=0)
        self.video_body = body
        body.pack(fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        for column, weight in enumerate(VIDEO_COLUMN_WEIGHTS):
            body.grid_columnconfigure(column, weight=weight, uniform="video")

        student_panel = tk.Frame(body, bg=CARD, padx=6, pady=6)
        student_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        teacher_panel = tk.Frame(body, bg=CARD, padx=6, pady=6)
        teacher_panel.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        # Image dimensions must not become geometry requests: equal panels stay
        # equal even for portrait video or after shrinking the main window.
        for panel, title, subtitle, color in (
            (student_panel, "學生", "YOUR MOVEMENT", ACCENT),
            (teacher_panel, "教練", "REFERENCE", "#8fc5e8"),
        ):
            panel.grid_propagate(False)
            panel.grid_rowconfigure(1, weight=1)
            panel.grid_columnconfigure(0, weight=1)
            heading = tk.Frame(panel, bg=CARD, padx=14, pady=12)
            heading.grid(row=0, column=0, sticky="ew")
            tk.Label(
                heading,
                text=title,
                bg=CARD,
                fg=color,
                font=("Microsoft JhengHei UI", 18, "bold"),
            ).pack(side="left")
            tk.Label(heading, text=subtitle, bg=CARD, fg=MUTED,
                     font=("Segoe UI", 10)).pack(side="right")
        self.video_label = tk.Label(student_panel, bg="#080d16", fg=MUTED, text="正在準備學生畫面…")
        self.video_label.grid(row=1, column=0, sticky="nsew")
        self.teacher_label = tk.Label(teacher_panel, bg="#080d16", fg=MUTED, text="正在準備教練畫面…")
        self.teacher_label.grid(row=1, column=0, sticky="nsew")

        labels = tuple(STUDENT_LABELS[: self.runtime.settings.participant_count])
        self.score_window = ScoreWindow(
            self.root,
            labels,
            str(self.runtime.settings.template_name),
        )
        self.next_score_update = 0.0
        self._tick_after_id = self.root.after(10, self._tick)

    def _toggle_pause(self) -> None:
        if self.runtime is None:
            return
        self.runtime.toggle_pause()
        self.pause_button.configure(text="繼續" if self.runtime.paused else "暫停")
        self.playback_status.configure(text="已暫停" if self.runtime.paused else "●  訓練中",
                                       fg=SCORE_WARNING if self.runtime.paused else ACCENT)

    def _reset_session(self) -> None:
        if self.runtime is None:
            return
        self.runtime.reset()
        self.next_score_update = 0.0
        if self.score_window is not None:
            self.score_window.update_students(())
        self.pause_button.configure(text="繼續" if self.runtime.paused else "暫停")
        self.playback_status.configure(text="已暫停" if self.runtime.paused else "●  訓練中",
                                       fg=SCORE_WARNING if self.runtime.paused else ACCENT)

    def _pause_shortcut(self, _event=None):
        # Focused buttons already implement Space. Do not toggle twice through
        # both the native button binding and this window-level shortcut.
        if _event is not None and isinstance(_event.widget, (tk.Button, ttk.Button, tk.Entry, ttk.Combobox)):
            return None
        if self.runtime is not None:
            self._toggle_pause()
            return "break"

    def _toggle_fullscreen(self, _event=None):
        self._fullscreen = not self._fullscreen
        self.root.attributes("-fullscreen", self._fullscreen)
        return "break"

    def _exit_fullscreen(self, _event=None):
        self._fullscreen = False
        self.root.attributes("-fullscreen", False)
        return "break"

    def _show_score_window(self) -> None:
        if self.score_window is not None:
            self.score_window.show()

    def _tick(self) -> None:
        if self._tick_after_id is not None:
            self.root.after_cancel(self._tick_after_id)
        self._tick_after_id = None
        if self.runtime is None or self.runtime.closed:
            return
        tick_started = time.monotonic()
        try:
            result = self.runtime.tick()
        except Exception as error:
            self.show_setup()
            self.status_label.configure(text=f"播放已停止：{error}")
            messagebox.showerror("播放發生問題", str(error), parent=self.root)
            return
        if result is not None:
            if result.ended:
                messagebox.showinfo("播放完成", "學生影片已播放完成。")
                self.show_setup()
                return
            width, height = video_canvas_size(
                self.video_label.winfo_width(), self.video_label.winfo_height()
            )
            camera = frame_to_photo(camera_frame_for_display(result), width, height)
            self.video_label.configure(image=camera, text="")
            teacher_width, teacher_height = video_canvas_size(
                self.teacher_label.winfo_width(), self.teacher_label.winfo_height()
            )
            teacher = frame_to_photo(
                result.teacher_frame,
                teacher_width,
                teacher_height,
            )
            self.teacher_label.configure(image=teacher, text="")
            self.photos = [camera, teacher]
            now = time.monotonic()
            if self.score_window is not None and now >= self.next_score_update:
                self.score_window.update_students(result.students)
                self.next_score_update = now + SCORE_UPDATE_INTERVAL_SECONDS
        elapsed = time.monotonic() - tick_started
        self._tick_after_id = self.root.after(
            next_frame_delay_ms(self.runtime.fps, elapsed),
            self._tick,
        )

    def close(self) -> None:
        self._cancel_callbacks()
        if self.score_window is not None:
            self.score_window.destroy()
            self.score_window = None
        if self.runtime is not None:
            self.runtime.close()
        self.root.destroy()


def launch_app(
    checkpoint_path: Path,
    pose_model_path: Path | None,
    templates_dir: Path,
) -> None:
    enable_high_dpi()
    root = tk.Tk()
    FitnessMirrorApp(
        root,
        checkpoint_path=checkpoint_path,
        pose_model_path=pose_model_path,
        templates_dir=templates_dir,
    )
    root.mainloop()
