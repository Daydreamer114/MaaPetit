"""One L row on the recording's time axis (video-editor style).

Each round occupies two bars: the LISTEN half carries the beat grid and the detected
notes, the PLAY half is a dim gap so the x axis still matches the video timeline.
The P row was removed: play-phase audio is noisy and is not used for the chart.

The view shows a configurable number of rounds around the playhead so a long recording
does not get squeezed into a few pixels.

Tunables
--------
- ``DEFAULT_VIEW_ROUNDS = 4`` (0 = show all rounds).
- ``GRID_PHASE_SEC`` mirrors ``rhythm_audio.GRID_PHASE_SEC`` for the initial grid phase.
- ``MARGIN_LEFT / MARGIN_RIGHT`` and ``ROW_H``: geometry.
- ``COLORS`` / ``GRID`` / ``PLAYHEAD``: drawing colours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import tkinter as tk

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

import rhythm_audio as ra

COLORS = {"A": "#e06060", "W": "#58c06a", "D": "#5a9ce8"}
BG = "#15151a"
ROW_L = "#25252e"
DIM = "#1b1b21"
GRID = "#3a3a46"
GRID_BEAT = "#55556a"
PLAYHEAD = "#ffd166"
TEXT = "#d7d7e0"
MARGIN_LEFT = 54
MARGIN_RIGHT = 12
ROW_H = 44
DEFAULT_VIEW_ROUNDS = 4
GRID_PHASE_SEC = ra.GRID_PHASE_SEC


class TimelineView(tk.Canvas):
    def __init__(self, master, on_seek=None, **kwargs):
        super().__init__(master, bg=BG, highlightthickness=0, **kwargs)
        self.on_seek = on_seek
        self.analysis: ra.Analysis | None = None
        self.time = 0.0
        self.phase = GRID_PHASE_SEC
        self.view_rounds = DEFAULT_VIEW_ROUNDS
        self.view_start = 0.0
        self.view_span = 1.0
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_click)

    # ------------------------------------------------------------------ API
    def clear(self) -> None:
        self.analysis = None
        self.view_start, self.view_span = 0.0, 1.0
        self.time = 0.0
        self.redraw()

    def set_analysis(self, analysis: ra.Analysis) -> None:
        self.analysis = analysis
        if analysis.rounds:
            self.view_rounds = min(DEFAULT_VIEW_ROUNDS, len(analysis.rounds))
            self._view_for_time(analysis.rounds[0].listen_start)
        else:
            self.view_start, self.view_span = 0.0, 1.0
        self.redraw()

    def set_time(self, t: float, redraw: bool = True) -> None:
        self.time = t
        if redraw:
            self._follow(t)
            self.redraw()

    def set_phase(self, phase: float) -> None:
        self.phase = phase
        self.redraw()

    def set_view_rounds(self, rounds: int) -> None:
        self.view_rounds = max(0, int(rounds))
        self._view_for_time(self.time)
        self.redraw()

    def time_to_x(self, t: float) -> float:
        width = max(1, self.winfo_width() - MARGIN_LEFT - MARGIN_RIGHT)
        return MARGIN_LEFT + (t - self.view_start) / max(1e-6, self.view_span) * width

    def x_to_time(self, x: float) -> float:
        width = max(1, self.winfo_width() - MARGIN_LEFT - MARGIN_RIGHT)
        return self.view_start + (x - MARGIN_LEFT) / max(1, width) * self.view_span

    # ----------------------------------------------------------------- view
    def _round_duration(self) -> float:
        return 2.0 * (self.analysis.bar if self.analysis else 2.181)

    def _view_for_time(self, t: float) -> None:
        if not self.analysis or not self.analysis.rounds:
            self.view_start, self.view_span = 0.0, 1.0
            return
        rounds = self.analysis.rounds
        dur = self._round_duration()
        if self.view_rounds <= 0:
            self.view_start = rounds[0].listen_start - 0.25
            self.view_span = rounds[-1].listen_start + dur + 0.35 - self.view_start
            return
        idx = 0
        for i, r in enumerate(rounds):
            if r.listen_start <= t < r.listen_start + dur:
                idx = i
                break
        else:
            idx = min(range(len(rounds)), key=lambda i: abs(rounds[i].listen_start - t))
        self.view_span = dur * self.view_rounds
        self.view_start = rounds[idx].listen_start - 0.25
        first = rounds[0].listen_start - 0.25
        last = rounds[-1].listen_start + dur + 0.35
        if self.view_span > last - first:
            self.view_span = last - first
        self.view_start = min(max(self.view_start, first), last - self.view_span)

    def _follow(self, t: float) -> None:
        if not self.analysis or not self.analysis.rounds:
            return
        lo = self.view_start + self.view_span * 0.05
        hi = self.view_start + self.view_span * 0.95
        if t < lo or t > hi or self.view_rounds <= 0:
            self._view_for_time(t)

    # ----------------------------------------------------------------- draw
    def redraw(self) -> None:
        self.delete("all")
        if not self.analysis or not self.analysis.rounds:
            self.create_text(12, 12, anchor="nw", text="尚未加载录屏", fill=TEXT)
            return
        y = 24
        self.create_text(6, y + ROW_H / 2, anchor="w", text="L", fill=TEXT,
                         font=("Consolas", 12, "bold"))
        for idx, rnd in enumerate(self.analysis.rounds, 1):
            start = rnd.listen_start
            end = start + 2 * rnd.bar
            if end < self.view_start or start > self.view_start + self.view_span:
                continue
            self._draw_round(rnd, idx, y)
        x = self.time_to_x(self.time)
        if MARGIN_LEFT - 2 <= x <= self.winfo_width() - MARGIN_RIGHT + 2:
            self.create_line(x, y - 8, x, y + ROW_H + 8, fill=PLAYHEAD, width=2)

    def _draw_round(self, rnd: ra.Round, idx: int, y: int) -> None:
        x0 = self.time_to_x(rnd.listen_start)
        x1 = self.time_to_x(rnd.listen_start + rnd.bar)
        x2 = self.time_to_x(rnd.listen_start + 2 * rnd.bar)
        current = rnd.listen_start <= self.time < rnd.listen_start + 2 * rnd.bar
        self.create_rectangle(x0, y, x1, y + ROW_H, fill=ROW_L, outline="")
        self.create_rectangle(x1, y, x2, y + ROW_H, fill=DIM, outline="")
        if current:
            self.create_rectangle(x0, y, x2, y + ROW_H, outline="#6c6c88", width=1)
        label = f"S{rnd.song} R{rnd.index:02d}" if rnd.song > 0 else f"R{rnd.index:02d}"
        self.create_text(x0 + 4, y - 7, anchor="w", text=label,
                         fill="#9a9ab0", font=("Consolas", 9))
        if rnd.song > 0 and rnd.index == 1:
            self.create_line(x0, y - 8, x0, y + ROW_H + 8, fill="#6c6c88", width=1)
        self._draw_grid(rnd, x0, x1, y)
        for note in rnd.listen_notes:
            self._draw_note(note, y)

    def _draw_grid(self, rnd: ra.Round, xa: float, xb: float, y: int) -> None:
        beat = rnd.beat or rnd.bar / 4.0
        slots = rnd.slots or 16
        downbeat = rnd.listen_start + beat + self.phase
        step = beat / ra.BEAT_SUBDIVISIONS
        for k in range(slots):
            x = self.time_to_x(downbeat + k * step)
            if x <= xa + 1 or x >= xb - 1:
                continue
            color = GRID_BEAT if k % ra.BEAT_SUBDIVISIONS == 0 else GRID
            self.create_line(x, y + 4, x, y + ROW_H - 4, fill=color, width=1)

    def _draw_note(self, note: ra.Note, y: int) -> None:
        x = self.time_to_x(note.t)
        color = COLORS.get(note.key, TEXT)
        self.create_rectangle(x - 1, y + 6, x + 2, y + ROW_H - 6, fill=color, outline="")
        self.create_text(x + 4, y + ROW_H / 2, anchor="w", text=note.key,
                         fill=color, font=("Consolas", 9, "bold"))

    # ---------------------------------------------------------------- events
    def _on_click(self, event) -> None:
        if self.on_seek:
            self.on_seek(max(0.0, self.x_to_time(event.x)))
