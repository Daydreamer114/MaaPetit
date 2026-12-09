"""L/P rows on one shared time axis (video-editor style).

Each round occupies two bars: the LISTEN half is active on the L row and dimmed on the
P row; the PLAY half is the reverse. Both rows share the same x mapping, so the empty
half always lines up with the other row's active half.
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
ROW_P = "#25252e"
DIM = "#1b1b21"
GRID = "#3a3a46"
GRID_BEAT = "#55556a"
PLAYHEAD = "#ffd166"
TEXT = "#d7d7e0"
MARGIN_LEFT = 54
MARGIN_RIGHT = 12
ROW_H = 44
ROW_GAP = 10


class TimelineView(tk.Canvas):
    def __init__(self, master, on_seek=None, **kwargs):
        super().__init__(master, bg=BG, highlightthickness=0, **kwargs)
        self.on_seek = on_seek
        self.analysis: ra.Analysis | None = None
        self.time = 0.0
        self.phase = 0.0
        self._t0 = 0.0
        self._t1 = 1.0
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_click)

    # ------------------------------------------------------------------ API
    def set_analysis(self, analysis: ra.Analysis) -> None:
        self.analysis = analysis
        if analysis.rounds:
            self._t0 = analysis.rounds[0].listen_start - 0.3
            self._t1 = analysis.rounds[-1].play_start + analysis.rounds[-1].bar + 0.3
        else:
            self._t0, self._t1 = 0.0, 1.0
        self.redraw()

    def set_time(self, t: float, redraw: bool = True) -> None:
        self.time = t
        if redraw:
            self.redraw()

    def set_phase(self, phase: float) -> None:
        self.phase = phase
        self.redraw()

    def time_to_x(self, t: float) -> float:
        width = max(1, self.winfo_width() - MARGIN_LEFT - MARGIN_RIGHT)
        return MARGIN_LEFT + (t - self._t0) / max(1e-6, self._t1 - self._t0) * width

    def x_to_time(self, x: float) -> float:
        width = max(1, self.winfo_width() - MARGIN_LEFT - MARGIN_RIGHT)
        return self._t0 + (x - MARGIN_LEFT) / max(1, width) * (self._t1 - self._t0)

    # ----------------------------------------------------------------- draw
    def redraw(self) -> None:
        self.delete("all")
        if not self.analysis or not self.analysis.rounds:
            self.create_text(12, 12, anchor="nw", text="尚未加载录屏", fill=TEXT)
            return
        y_l = 24
        y_p = y_l + ROW_H + ROW_GAP
        self.create_text(6, y_l + ROW_H / 2, anchor="w", text="L", fill=TEXT,
                         font=("Consolas", 12, "bold"))
        self.create_text(6, y_p + ROW_H / 2, anchor="w", text="P", fill=TEXT,
                         font=("Consolas", 12, "bold"))
        for idx, rnd in enumerate(self.analysis.rounds, 1):
            self._draw_round(rnd, idx, y_l, y_p)
        # playhead
        x = self.time_to_x(self.time)
        self.create_line(x, y_l - 8, x, y_p + ROW_H + 8, fill=PLAYHEAD, width=2)
        for y, label in ((y_l, "listen"), (y_p, "play")):
            self.create_text(MARGIN_LEFT, y - 6, anchor="w", text=label,
                             fill="#8a8a99", font=("Consolas", 8))

    def _draw_round(self, rnd: ra.Round, idx: int, y_l: int, y_p: int) -> None:
        x0 = self.time_to_x(rnd.listen_start)
        x1 = self.time_to_x(rnd.listen_start + rnd.bar)
        x2 = self.time_to_x(rnd.listen_start + 2 * rnd.bar)
        current = rnd.listen_start <= self.time < rnd.listen_start + 2 * rnd.bar
        # L row: active listen, dim play
        self.create_rectangle(x0, y_l, x1, y_l + ROW_H, fill=ROW_L, outline="")
        self.create_rectangle(x1, y_l, x2, y_l + ROW_H, fill=DIM, outline="")
        # P row: dim listen, active play
        self.create_rectangle(x0, y_p, x1, y_p + ROW_H, fill=DIM, outline="")
        self.create_rectangle(x1, y_p, x2, y_p + ROW_H, fill=ROW_P, outline="")
        if current:
            self.create_rectangle(x0, y_l, x2, y_p + ROW_H, outline="#6c6c88", width=1)
        self.create_text(x0 + 4, y_l - 7, anchor="w", text=f"R{idx:02d}",
                         fill="#9a9ab0", font=("Consolas", 8))
        # grids (active halves only)
        self._draw_grid(rnd, rnd.listen_start, x0, x1, y_l)
        self._draw_grid(rnd, rnd.play_start, x1, x2, y_p)
        # notes
        for note in rnd.listen_notes:
            self._draw_note(note, y_l)
        for note in rnd.play_notes:
            self._draw_note(note, y_p)

    def _draw_grid(self, rnd: ra.Round, start: float, xa: float, xb: float, y: int) -> None:
        downbeat = start + rnd.bar / 4.0 + self.phase
        step = rnd.bar / 16.0
        for k in range(16):
            t = downbeat + k * step
            x = self.time_to_x(t)
            if x <= xa + 1 or x >= xb - 1:
                continue
            color = GRID_BEAT if k % 4 == 0 else GRID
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
            self.on_seek(max(self._t0, min(self._t1, self.x_to_time(event.x))))
