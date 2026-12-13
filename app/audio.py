"""Small Windows MCI music adapter used by the unified UI."""

from __future__ import annotations

import ctypes
from pathlib import Path


class BackgroundMusicPlayer:
    def __init__(self, path: str | Path | None, volume: int = 80) -> None:
        self.path = Path(path).resolve() if path else None
        self.volume = max(0, min(100, int(volume)))
        self.alias = f"fitness_music_{id(self):x}"
        self.opened = False
        self.paused = False
        self._send_fn = getattr(getattr(ctypes, "windll", None), "winmm", None)
        self._send_fn = getattr(self._send_fn, "mciSendStringW", None)

    def _send(self, command: str) -> bool:
        return bool(self._send_fn) and self._send_fn(command, None, 0, None) == 0

    def play(self) -> bool:
        if self.path is None:
            return False
        if not self.path.is_file():
            raise FileNotFoundError(f"Music file not found: {self.path}")
        if not self.opened:
            if not self._send(f'open "{self.path}" alias {self.alias}'):
                return False
            self.opened = True
            self._send(f"setaudio {self.alias} volume to {self.volume * 10}")
        self.paused = False
        return self._send(f"play {self.alias} repeat")

    def pause(self) -> None:
        if self.opened and self._send(f"pause {self.alias}"):
            self.paused = True

    def resume(self) -> None:
        if self.opened and self._send(f"resume {self.alias}"):
            self.paused = False

    def restart(self) -> None:
        if self.opened:
            self._send(f"stop {self.alias}")
            self._send(f"seek {self.alias} to start")
            self.play()

    def close(self) -> None:
        if self.opened:
            self._send(f"stop {self.alias}")
            self._send(f"close {self.alias}")
            self.opened = False
            self.paused = False
