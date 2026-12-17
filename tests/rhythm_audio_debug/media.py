"""ffmpeg discovery, audio extraction and video proxy cache for the debug UI.

Tunables / conventions
----------------------
- Audio cache: 48 kHz mono ``pcm_f32le`` -> ``audio_48k_mono.wav``.
- Proxy: 960x540 @30 fps -> ``proxy_960_30.mp4`` (4K120 source decodes too slowly).
- Cache dir: ``<video_stem>_rhythm_debug/`` next to the recording.
- ffmpeg lookup: explicit path -> PATH -> imageio-ffmpeg -> local ``3rd/`` lab build.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_ffmpeg(explicit: str | None = None) -> str | None:
    """Find ffmpeg: explicit path, PATH, imageio-ffmpeg wheel, or the local lab build."""
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return str(path)
        found = shutil.which(explicit)
        if found:
            return found
        return None
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # optional dev-only dependency
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    for candidate in sorted(ROOT.glob("3rd/rhythm-audio-lab/tools/*/bin/ffmpeg.exe")):
        if candidate.is_file():
            return str(candidate)
    return None


def cache_dir_for(video: Path) -> Path:
    return video.parent / f"{video.stem}_rhythm_debug"


def ensure_audio(
    video: Path,
    cache_dir: Path,
    ffmpeg: str | None,
    audio: Path | None = None,
) -> Path:
    if audio is not None:
        return audio
    out = cache_dir / "audio_48k_mono.wav"
    if out.is_file() and out.stat().st_mtime >= video.stat().st_mtime:
        return out
    if not ffmpeg:
        raise RuntimeError(
            "需要 ffmpeg 抽取音频：安装 ffmpeg（winget install Gyan.FFmpeg），"
            "或用 --ffmpeg 指定路径，或直接 --audio 传入已抽取的 wav。"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-v", "error", "-y",
            "-i", str(video),
            "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_f32le",
            str(out),
        ],
        check=True,
    )
    return out


def ensure_proxy(
    video: Path,
    cache_dir: Path,
    ffmpeg: str | None,
    width: int = 960,
    fps: int = 30,
) -> Path:
    """Downscaled CFR proxy for smooth scrubbing. Falls back to the original."""
    if not ffmpeg:
        return video
    out = cache_dir / f"proxy_{width}_{fps}.mp4"
    if out.is_file() and out.stat().st_mtime >= video.stat().st_mtime:
        return out
    cache_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-v", "error", "-y",
            "-i", str(video),
            "-an", "-vf", f"fps={fps},scale={width}:-2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(out),
        ],
        check=True,
    )
    return out
