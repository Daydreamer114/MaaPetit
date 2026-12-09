"""Minimal video-editor style debug UI for the rhythm audio detector.

Run from the repository root; every argument is optional:

    python -m tests.rhythm_audio_debug

With no arguments the video area itself is a large "点击选择录屏" button; the file
dialog only opens after clicking it. Loading a video extracts a 48 kHz mono WAV and a
960x540@30 proxy into ``<video_stem>_rhythm_debug/`` next to the recording.

Command-line parameters (all optional; see ``main``):

    --video PATH    load this recording at startup (skips the picker button)
    --audio PATH    reuse an already extracted 48 kHz mono WAV
    --ffmpeg PATH   explicit ffmpeg executable
    --bar SECONDS   force the bar duration instead of deriving it from whooshes
    --start SECONDS seek to this position after loading
    --check         analyze and print the L chart only; no window (requires --video)

Timeline view parameters live in ``timeline.py`` (``DEFAULT_VIEW_ROUNDS``, margins,
row height); detection thresholds live in ``agent/rhythm_audio.py``.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

import tkinter as tk
from tkinter import filedialog, ttk

from .analysis import Recording, load_recording
from .timeline import DEFAULT_VIEW_ROUNDS, GRID_PHASE_SEC, TimelineView
from .video import FrameSource, fit_frame, to_photo_image

VIDEO_W, VIDEO_H = 960, 540


class DebugApp(tk.Tk):
    def __init__(self, video: Path | None, audio: Path | None, ffmpeg: str | None,
                 bar: float | None, start: float | None = None) -> None:
        super().__init__()
        self.title("MaaPetit · 节奏挑战音频调试")
        self.geometry("1120x820")
        self.configure(bg="#101014")
        self.video_path = video
        self.audio_path = audio
        self.ffmpeg = ffmpeg
        self.bar = bar
        self.start_time = start
        self.recording: Recording | None = None
        self.frames: FrameSource | None = None
        self.playing = False
        self.speed = 1.0
        self.time = 0.0
        self.duration = 0.0
        self._last_tick = 0.0
        self._last_frame_t = -1.0
        self._photo = None
        self._messages: queue.Queue = queue.Queue()
        self._updating_slider = False
        self._load_token = 0
        self.loading = False

        self._build_ui()
        self.after(60, self._poll_messages)
        if self.video_path:
            self._start_load(self.video_path)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        top = tk.Frame(self, bg="#101014")
        top.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self.video_canvas = tk.Canvas(top, width=VIDEO_W, height=VIDEO_H,
                                      bg="#000000", highlightthickness=0)
        self.video_canvas.pack()
        self.video_canvas.bind("<Button-1>", self._on_video_click)

        transport = tk.Frame(self, bg="#101014")
        transport.pack(fill="x", padx=8, pady=4)
        self.open_btn = tk.Button(transport, text="打开视频…", command=self._choose_video)
        self.open_btn.pack(side="left", padx=(0, 6))
        self.play_btn = tk.Button(transport, text="▶", width=3, command=self.toggle_play)
        self.play_btn.pack(side="left")
        tk.Button(transport, text="⏮", width=3,
                  command=lambda: self.seek(self.time - 1.0)).pack(side="left")
        tk.Button(transport, text="⏭", width=3,
                  command=lambda: self.seek(self.time + 1.0)).pack(side="left")
        self.slider = ttk.Scale(transport, from_=0.0, to=1.0, orient="horizontal",
                                command=self._on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.time_label = tk.Label(transport, text="00:00.00 / 00:00.00", fg="#d7d7e0",
                                   bg="#101014", font=("Consolas", 9))
        self.time_label.pack(side="left", padx=6)
        for label, value in (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0)):
            tk.Button(transport, text=label, width=4,
                      command=lambda v=value: setattr(self, "speed", v)).pack(side="left")

        phase_bar = tk.Frame(self, bg="#101014")
        phase_bar.pack(fill="x", padx=8, pady=(0, 2))
        tk.Label(phase_bar, text="grid phase (s)", fg="#9a9ab0", bg="#101014",
                 font=("Consolas", 9)).pack(side="left")
        self.phase = tk.DoubleVar(value=GRID_PHASE_SEC)
        tk.Scale(phase_bar, variable=self.phase, from_=-0.15, to=0.15,
                 resolution=0.005, orient="horizontal", length=220,
                 command=lambda _v: self._on_phase()).pack(side="left", padx=6)
        tk.Label(phase_bar, text="view rounds", fg="#9a9ab0", bg="#101014",
                 font=("Consolas", 9)).pack(side="left", padx=(18, 0))
        self.view_rounds = tk.IntVar(value=DEFAULT_VIEW_ROUNDS)
        tk.Spinbox(phase_bar, from_=0, to=26, width=4, textvariable=self.view_rounds,
                   command=self._on_view_rounds).pack(side="left", padx=4)
        tk.Label(phase_bar, text="0=all", fg="#6c6c80", bg="#101014",
                 font=("Consolas", 8)).pack(side="left")

        self.timeline = TimelineView(self, on_seek=self.seek, height=104)
        self.timeline.pack(fill="x", padx=8, pady=(4, 4))

        self.status = tk.Label(self, text="等待加载录屏…", anchor="w", fg="#d7d7e0",
                               bg="#181820", font=("Consolas", 10))
        self.status.pack(fill="x", padx=8, pady=(0, 8))
        self.progress = ttk.Progressbar(self, orient="horizontal", mode="determinate")
        self.progress.pack(fill="x", padx=8, pady=(0, 8))

        if not self.video_path:
            self._show_placeholder("点击选择录屏",
                                   "支持 MP4 / MKV / MOV · 首次加载会抽取音频并生成代理")

    # ------------------------------------------------------------- picker
    def _show_placeholder(self, title: str, subtitle: str = "") -> None:
        self.video_canvas.delete("all")
        w, h = VIDEO_W, VIDEO_H
        self.video_canvas.create_rectangle(
            24, 24, w - 24, h - 24,
            outline="#3c3c50", width=2, dash=(10, 7), tags="placeholder",
        )
        self.video_canvas.create_rectangle(
            w / 2 - 150, h / 2 - 44, w / 2 + 150, h / 2 + 44,
            fill="#1c1c26", outline="#55556a", width=1, tags="placeholder",
        )
        self.video_canvas.create_text(
            w / 2, h / 2 - 18, text=title, fill="#e8e8f0",
            font=("Microsoft YaHei", 17, "bold"), tags="placeholder",
        )
        if subtitle:
            self.video_canvas.create_text(
                w / 2, h / 2 + 20, text=subtitle, fill="#9a9ab0",
                font=("Microsoft YaHei", 10), tags="placeholder",
            )
        self.video_canvas.configure(cursor="hand2")

    def _on_video_click(self, _event) -> None:
        if self.loading or self.recording is not None:
            return
        self._choose_video()

    # ----------------------------------------------------------------- load
    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="选择录屏",
            filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi *.webm"), ("All", "*.*")],
        )
        if path:
            self._start_load(Path(path))

    def _start_load(self, path: Path) -> None:
        if self.loading:
            return
        self.loading = True
        self.open_btn.configure(state="disabled")
        self.play_btn.configure(state="disabled")
        self.playing = False
        if self.frames is not None:
            self.frames.close()
            self.frames = None
        self.recording = None
        self.duration = 0.0
        self.time = 0.0
        self._last_frame_t = -1.0
        self.timeline.clear()
        self._show_placeholder("正在加载录屏…", path.name)
        self.slider.configure(to=1.0)
        self.slider.set(0.0)
        self.time_label.configure(text="00:00.00 / 00:00.00")
        self.progress.pack(fill="x", padx=8, pady=(0, 8))
        self.progress["value"] = 0
        self._load_token += 1
        token = self._load_token
        self.status.configure(text=f"加载 {path.name} …")
        thread = threading.Thread(target=self._load_worker, args=(path, token), daemon=True)
        thread.start()

    def _load_worker(self, path: Path, token: int) -> None:
        try:
            rec = load_recording(
                path,
                audio=self.audio_path,
                ffmpeg=self.ffmpeg,
                bar=self.bar,
                progress=lambda stage, frac: self._messages.put(("progress", stage, frac, token)),
            )
            self._messages.put(("loaded", rec, token))
        except Exception as exc:  # pragma: no cover - shown in the UI
            self._messages.put(("error", str(exc), token))

    def _poll_messages(self) -> None:
        try:
            while True:
                msg = self._messages.get_nowait()
                kind = msg[0]
                token = msg[-1]
                if token != self._load_token:
                    continue
                if kind == "progress":
                    self.status.configure(text=msg[1])
                    self.progress["value"] = msg[2] * 100
                elif kind == "loaded":
                    try:
                        self._on_loaded(msg[1])
                    except Exception as exc:  # pragma: no cover - shown in the UI
                        self.status.configure(text=f"加载失败：{exc}")
                        self._load_failed()
                elif kind == "error":
                    self.status.configure(text=f"加载失败：{msg[1]}")
                    self._load_failed()
        except queue.Empty:
            pass
        self.after(60, self._poll_messages)

    def _load_failed(self) -> None:
        self.loading = False
        self.open_btn.configure(state="normal")
        self.play_btn.configure(state="normal")
        self._show_placeholder("加载失败，点击重新选择", "详情见下方状态栏")

    def _on_loaded(self, rec: Recording) -> None:
        self.recording = rec
        self.video_canvas.delete("placeholder")
        self.video_canvas.configure(cursor="")
        self.frames = FrameSource(rec.proxy)
        self.duration = min(self.frames.duration, self._audio_duration(rec))
        self.slider.configure(to=max(1e-3, self.duration))
        self.timeline.set_analysis(rec.analysis)
        n = len(rec.analysis.notes)
        songs = max((r.song for r in rec.analysis.rounds), default=0)
        self.status.configure(
            text=f"已加载：{rec.video.name} · bar {rec.analysis.bar:.3f}s · "
                 f"{songs} songs · {len(rec.analysis.rounds)} rounds · {n} notes · "
                 f"321×{len(rec.analysis.countdowns)} · "
                 f"ffmpeg={'yes' if rec.ffmpeg else 'no'}"
        )
        self.progress.pack_forget()
        self.loading = False
        self.open_btn.configure(state="normal")
        self.play_btn.configure(state="normal")
        if self.start_time is not None:
            start = self.start_time
        elif rec.analysis.rounds:
            start = rec.analysis.rounds[0].listen_start - 0.5
        else:
            start = 0.0
        self.seek(max(0.0, start))

    @staticmethod
    def _audio_duration(rec: Recording) -> float:
        from scipy.io import wavfile

        sr, data = wavfile.read(str(rec.audio))
        return len(data) / float(sr)

    # ------------------------------------------------------------- playback
    def toggle_play(self) -> None:
        if self.recording is None:
            return
        self.playing = not self.playing
        self.play_btn.configure(text="⏸" if self.playing else "▶")
        if self.playing:
            self._last_tick = time.perf_counter()
            self.after(16, self._tick)

    def seek(self, t: float) -> None:
        self.time = max(0.0, min(t, self.duration))
        self.timeline.set_time(self.time)
        self._update_video(force=True)
        self._update_labels()

    def _tick(self) -> None:
        if not self.playing:
            return
        now = time.perf_counter()
        self.time += (now - self._last_tick) * self.speed
        self._last_tick = now
        if self.time >= self.duration:
            self.time = self.duration
            self.playing = False
            self.play_btn.configure(text="▶")
        self.timeline.set_time(self.time)
        self._update_video()
        self._update_labels()
        if self.playing:
            self.after(16, self._tick)

    def _on_slider(self, value) -> None:
        if self._updating_slider or not self.recording:
            return
        self.seek(float(value))

    def _update_labels(self) -> None:
        self._updating_slider = True
        try:
            self.slider.set(self.time)
        finally:
            self._updating_slider = False
        self.time_label.configure(text=f"{_fmt(self.time)} / {_fmt(self.duration)}")
        if not self.recording:
            return
        rnd = None
        for r in self.recording.analysis.rounds:
            if r.listen_start <= self.time < r.listen_start + 2 * r.bar:
                rnd = r
                break
        if rnd is None:
            self.status.configure(text=f"t={self.time:.2f}s")
            return
        phase = "LISTEN" if self.time < rnd.play_start else "PLAY"
        notes = [n for n in (rnd.listen_notes if phase == "LISTEN" else rnd.play_notes)
                 if abs(n.t - self.time) < 0.25]
        note_txt = "  ".join(f"{n.key} {n.score:.2f} {n.source}" for n in notes[:3])
        self.status.configure(
            text=f"t={self.time:7.2f}s  S{rnd.song} R{rnd.index:02d} {phase}  "
                 f"L {rnd.listen_slots.upper()}   {note_txt}"
        )

    def _update_video(self, force: bool = False) -> None:
        if not self.frames:
            return
        if not force and self.time - self._last_frame_t < 1.0 / 32.0:
            return
        frame = self.frames.frame_at(self.time)
        if frame is None:
            return
        self._last_frame_t = self.time
        frame = fit_frame(frame, VIDEO_W, VIDEO_H)
        photo = to_photo_image(frame, tk)
        if photo is not None:
            self._photo = photo
            self.video_canvas.delete("all")
            self.video_canvas.create_image(0, 0, anchor="nw", image=photo)

    def _on_phase(self) -> None:
        self.timeline.set_phase(float(self.phase.get()))

    def _on_view_rounds(self) -> None:
        self.timeline.set_view_rounds(self.view_rounds.get())

    def destroy(self) -> None:
        if self.frames:
            self.frames.close()
        super().destroy()


def _fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="节奏挑战音频调试 UI")
    parser.add_argument("--video", type=Path, help="录屏文件（mp4/mkv）")
    parser.add_argument("--audio", type=Path, help="可选：已抽取的 48k mono wav")
    parser.add_argument("--ffmpeg", help="ffmpeg 可执行文件路径")
    parser.add_argument("--bar", type=float, help="强制定小节时长（秒）")
    parser.add_argument("--start", type=float, help="启动时跳到的秒数")
    parser.add_argument("--check", action="store_true",
                        help="只跑分析并打印 L 表，不打开窗口")
    args = parser.parse_args(argv)

    if args.check:
        if not args.video:
            parser.error("--check 需要 --video")
        rec = load_recording(args.video, audio=args.audio, ffmpeg=args.ffmpeg,
                             bar=args.bar, make_proxy=False)
        an = rec.analysis
        print(f"bar {an.bar:.3f}s  whooshes {len(an.whooshes)}  notes {len(an.notes)}")
        print(f"countdowns {[round(c, 3) for c in an.countdowns]}")
        for rnd in an.rounds:
            print(f"S{rnd.song} R{rnd.index:02d} L {rnd.listen_slots.upper()}")
        return 0

    app = DebugApp(args.video, args.audio, args.ffmpeg, args.bar, args.start)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
