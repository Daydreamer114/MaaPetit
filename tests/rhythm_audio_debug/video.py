"""Video frame source and tkinter image conversion."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FrameSource:
    """Sequential/seeking frame reader over the proxy (or the original video)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频：{self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self.duration = frames / self.fps if self.fps > 0 else 0.0
        self._last_t = -1.0

    def close(self) -> None:
        self.cap.release()

    def frame_at(self, t: float) -> np.ndarray | None:
        t = max(0.0, min(t, max(0.0, self.duration - 1e-3)))
        # Seek every frame: reading sequentially advances at the decoder's rate, not
        # the timeline's, so the video slowly drifts ahead of the audio/L row.
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        self._last_t = t
        return frame


def fit_frame(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def blur_frame(frame: np.ndarray) -> np.ndarray:
    """Blur a frame enough that no text (UID, names) stays readable."""
    return cv2.GaussianBlur(frame, (0, 0), 6)


def to_photo_image(frame: np.ndarray, tk_module):
    """Convert a BGR frame to a Tk PhotoImage without Pillow."""
    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        return None
    return tk_module.PhotoImage(data=buf.tobytes())
