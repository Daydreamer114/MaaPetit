"""Load a recording and run the audio analyzer for the debug timeline."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "agent"))

import rhythm_audio as ra  # noqa: E402

from . import media  # noqa: E402

Progress = Callable[[str, float], None]


@dataclass
class Recording:
    video: Path
    audio: Path
    analysis: ra.Analysis
    ffmpeg: str | None
    proxy: Path


def load_recording(
    video: Path,
    audio: Path | None = None,
    ffmpeg: str | None = None,
    bar: float | None = None,
    progress: Progress | None = None,
    make_proxy: bool = True,
) -> Recording:
    video = Path(video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    report = progress or (lambda stage, frac: None)

    report("定位 ffmpeg...", 0.02)
    resolved_ffmpeg = media.find_ffmpeg(ffmpeg)
    cache = media.cache_dir_for(video)

    report("抽取音频...", 0.10)
    audio_path = media.ensure_audio(video, cache, resolved_ffmpeg, audio)

    if make_proxy:
        report("生成 960x540@30 视频代理...", 0.35)
        proxy = media.ensure_proxy(video, cache, resolved_ffmpeg)
    else:
        proxy = video

    report("分析音频（NCC + HPSS）...", 0.60)
    analysis = ra.analyze_file(audio_path, bar=bar)

    report("完成", 1.0)
    return Recording(video=video, audio=audio_path, analysis=analysis,
                     ffmpeg=resolved_ffmpeg, proxy=proxy)
