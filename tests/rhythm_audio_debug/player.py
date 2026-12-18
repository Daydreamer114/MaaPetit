"""Sound for the debug UI through the Windows waveOut API (ctypes, no extra packages).

``AudioPlayer.play`` renders the recording from a start time into one 16-bit buffer,
optionally mixed with short hit sounds, and hands it to waveOut. ``position`` reads the
device's playback position, so the UI clock (video and timeline) follows what is heard.
Slower speeds play the same samples at a lower rate, so the pitch drops with the speed.
Without waveOut (another OS, no audio device) ``play`` returns False and the UI falls
back to a silent wall clock.

Tunables
--------
- ``MAX_SECONDS = 180``: longest buffer per ``play`` call (the UI continues from its end).
- ``CLICK_HZ``: hit-sound pitch per key; ``CLICK_SEC`` / ``CLICK_DECAY``: its length.
"""
from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterable
from ctypes import wintypes

import numpy as np

MAX_SECONDS = 180.0
CLICK_HZ = {"A": 1568.0, "W": 2093.0, "D": 1175.0, "": 1760.0}
CLICK_SEC = 0.045
CLICK_DECAY = 0.010

_WAVE_MAPPER = 0xFFFFFFFF
_WAVE_FORMAT_PCM = 1
_TIME_SAMPLES = 0x0002
_TIME_BYTES = 0x0004
_WHDR_DONE = 0x00000001


class _WaveFormatEx(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WaveHdr(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


class _MMTimeUnion(ctypes.Union):
    _fields_ = [
        ("ms", wintypes.DWORD),
        ("sample", wintypes.DWORD),
        ("cb", wintypes.DWORD),
        ("ticks", wintypes.DWORD),
        ("smpte", ctypes.c_ubyte * 8),
    ]


class _MMTime(ctypes.Structure):
    _fields_ = [("wType", wintypes.UINT), ("u", _MMTimeUnion)]


def _winmm():
    if sys.platform != "win32":
        return None
    lib = ctypes.WinDLL("winmm")
    hwo = ctypes.c_void_p
    lib.waveOutOpen.argtypes = [ctypes.POINTER(hwo), wintypes.UINT, ctypes.POINTER(_WaveFormatEx),
                                ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    lib.waveOutOpen.restype = wintypes.UINT
    for name in ("waveOutPrepareHeader", "waveOutWrite", "waveOutUnprepareHeader"):
        fn = getattr(lib, name)
        fn.argtypes = [hwo, ctypes.POINTER(_WaveHdr), wintypes.UINT]
        fn.restype = wintypes.UINT
    for name in ("waveOutReset", "waveOutClose"):
        fn = getattr(lib, name)
        fn.argtypes = [hwo]
        fn.restype = wintypes.UINT
    lib.waveOutGetPosition.argtypes = [hwo, ctypes.POINTER(_MMTime), wintypes.UINT]
    lib.waveOutGetPosition.restype = wintypes.UINT
    return lib


def click_sound(key: str, sr: int) -> np.ndarray:
    t = np.arange(int(CLICK_SEC * sr)) / float(sr)
    tone = np.sin(2.0 * np.pi * CLICK_HZ.get(key, CLICK_HZ[""]) * t) * np.exp(-t / CLICK_DECAY)
    return tone.astype(np.float32)


class AudioPlayer:
    def __init__(self, samples: np.ndarray, sr: int) -> None:
        self.samples = np.asarray(samples, dtype=np.float32)
        self.sr = int(sr)
        self.error: str | None = None
        try:
            self._lib = _winmm()
        except OSError as exc:  # pragma: no cover - machine specific
            self._lib = None
            self.error = f"winmm 不可用：{exc}"
        if self._lib is None and self.error is None:
            self.error = "只支持 Windows 的 waveOut"
        self._hwo = ctypes.c_void_p()
        self._hdr: _WaveHdr | None = None
        self._pcm: np.ndarray | None = None
        self._t0 = 0.0
        self._t_end = 0.0
        self._open = False

    @property
    def end_time(self) -> float:
        """Recording time where the current buffer ends."""
        return self._t_end

    def play(self, t0: float, speed: float = 1.0, clicks: Iterable[tuple[float, str]] = (),
             music_gain: float = 1.0, click_gain: float = 0.35) -> bool:
        self.stop()
        if self._lib is None:
            return False
        i0 = max(0, int(round(t0 * self.sr)))
        i1 = min(len(self.samples), i0 + int(MAX_SECONDS * self.sr))
        if i1 - i0 < 64:
            return False
        seg = self.samples[i0:i1] * np.float32(music_gain)
        sounds: dict[str, np.ndarray] = {}
        for t, key in clicks:
            j = int(round(t * self.sr)) - i0
            if j < 0 or j >= len(seg):
                continue
            if key not in sounds:
                sounds[key] = click_sound(key, self.sr) * np.float32(click_gain)
            snd = sounds[key][: len(seg) - j]
            seg[j:j + len(snd)] += snd
        pcm = np.ascontiguousarray((np.clip(seg, -1.0, 1.0) * 32767.0).astype("<i2"))
        rate = max(4000, int(round(self.sr * speed)))
        fmt = _WaveFormatEx(_WAVE_FORMAT_PCM, 1, rate, rate * 2, 2, 16, 0)
        hwo = ctypes.c_void_p()
        rc = self._lib.waveOutOpen(ctypes.byref(hwo), _WAVE_MAPPER, ctypes.byref(fmt), 0, 0, 0)
        if rc != 0:
            self.error = f"waveOutOpen 失败（错误 {rc}）"
            return False
        hdr = _WaveHdr()
        hdr.lpData = pcm.ctypes.data
        hdr.dwBufferLength = pcm.nbytes
        size = ctypes.sizeof(hdr)
        rc = self._lib.waveOutPrepareHeader(hwo, ctypes.byref(hdr), size)
        if rc == 0:
            rc = self._lib.waveOutWrite(hwo, ctypes.byref(hdr), size)
        if rc != 0:
            self._lib.waveOutReset(hwo)
            self._lib.waveOutUnprepareHeader(hwo, ctypes.byref(hdr), size)
            self._lib.waveOutClose(hwo)
            self.error = f"waveOutWrite 失败（错误 {rc}）"
            return False
        self._hwo, self._hdr, self._pcm = hwo, hdr, pcm
        self._t0, self._t_end = i0 / self.sr, i1 / self.sr
        self._open = True
        self.error = None
        return True

    def position(self) -> float | None:
        """Recording time being heard, or None when nothing plays."""
        if not self._open or self._lib is None:
            return None
        mmt = _MMTime()
        mmt.wType = _TIME_SAMPLES
        if self._lib.waveOutGetPosition(self._hwo, ctypes.byref(mmt), ctypes.sizeof(mmt)) != 0:
            return None
        if mmt.wType == _TIME_SAMPLES:
            played = mmt.u.sample
        elif mmt.wType == _TIME_BYTES:
            played = mmt.u.cb // 2
        else:
            return None
        return self._t0 + played / float(self.sr)

    def finished(self) -> bool:
        return self._open and self._hdr is not None and bool(self._hdr.dwFlags & _WHDR_DONE)

    def stop(self) -> None:
        if not self._open or self._lib is None:
            return
        self._lib.waveOutReset(self._hwo)
        if self._hdr is not None:
            self._lib.waveOutUnprepareHeader(self._hwo, ctypes.byref(self._hdr), ctypes.sizeof(self._hdr))
        self._lib.waveOutClose(self._hwo)
        self._open = False
        self._hdr = None
        self._pcm = None

    close = stop
