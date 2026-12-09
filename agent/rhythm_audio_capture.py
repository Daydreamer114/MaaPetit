"""WASAPI loopback capture for the rhythm-challenge audio detector.

The agent runs with a pinned, minimal Python (numpy/scipy/opencv only), so this module
talks to WASAPI through ``ctypes`` directly instead of pulling in comtypes/pyaudio.
It captures the default render endpoint in shared mode, converts packets to mono
float32 @48 kHz, and hands fixed 20 ms blocks to :class:`RhythmAudioDetector`.

Threading model
---------------
- ``WasapiLoopback`` owns one capture thread and a ring of the last few seconds.
- ``RhythmAudioRuntime`` starts the capture once per assist run. For each rhythm
  session it resets the detector and starts a feed thread that first replays the
  ring's tail (so the listen-bar whoosh that happened just before the banner is not
  lost) and then follows live packets.

Only relative time matters to the chart: whoosh and note timestamps come from the
same sample counter, so their difference is sample-accurate even if the absolute
anchor is a few tens of milliseconds late.

Tunables
--------
- ``_BUFFER_HNS = 200 ms``: WASAPI shared-mode engine buffer.
- ``PREROLL_SEC = 2.6``: audio replayed into the detector at ``begin_session`` so a
  whoosh that fired just before the visual banner is not lost.
- ``RING_SEC = 6.0``: capture history kept for the pre-roll / late session starts.
- ``_POLL_SEC = 2 ms``: loopback packet poll interval.
- Resampling: 48 kHz native; everything else uses a stateful linear resampler
  (2nd-order low-pass first when the device rate is above 48 kHz).

Minimal usage::

    from rhythm_audio_capture import RhythmAudioRuntime

    rt = RhythmAudioRuntime()          # loads resource/audio/rhythm templates
    if rt.start():                     # opens the default render endpoint
        rt.begin_session()             # reset detector + replay pre-roll
        whoosh, notes = rt.round_notes(expected_listen=vision_t_listen)
        rt.end_session()
    rt.stop()
"""
from __future__ import annotations

import ctypes
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rhythm_audio import (
    BEAT_SUBDIVISIONS,
    DEFAULT_BAR,
    HOP,
    SR,
    Note,
    RhythmAudioDetector,
    beat_from_countdown,
    snap_note_to_beat,
    snap_note_to_grid,
)

# ---------------------------------------------------------------- COM plumbing
_HRESULT = ctypes.c_long
_WINFUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_COINIT_MULTITHREADED = 0x0
_CLSCTX_ALL = 23

_CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_IMMDeviceEnumerator = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_IAudioClient = "{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}"
_IID_IAudioCaptureClient = "{C8ADBD64-E71E-48a0-A4DE-185C395CD317}"

_E_RENDER = 0
_E_CONSOLE = 0
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x00000002
_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE

_KSDATAFORMAT_SUBTYPE_PCM = 1
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = 3

# 200 ms engine buffer: enough to ride out Python GC while keeping latency bounded.
_BUFFER_HNS = 2_000_000
_POLL_SEC = 0.002
PREROLL_SEC = 2.6
RING_SEC = 6.0
COUNTDOWN_WINDOW_SEC = 6.0
# The synthetic banner keeps running on the beat clock when whoosh detection drops
# out (music masking); only a long stretch without any detected note ends it. The
# in-song gap between the last note of one LISTEN bar and the first note of the
# next can reach ~2.1 bars, so leave a full bar of headroom.
PHASE_END_SILENCE_BARS = 3.0


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, text: str | None = None) -> None:
        super().__init__()
        if text:
            parts = text.strip("{}").split("-")
            self.Data1 = int(parts[0], 16)
            self.Data2 = int(parts[1], 16)
            self.Data3 = int(parts[2], 16)
            tail = parts[3] + parts[4]
            for i in range(8):
                self.Data4[i] = int(tail[i * 2:i * 2 + 2], 16)


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_ushort),
        ("nChannels", ctypes.c_ushort),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_ushort),
        ("wBitsPerSample", ctypes.c_ushort),
        ("cbSize", ctypes.c_ushort),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("Format", WAVEFORMATEX),
        ("wValidBitsPerSample", ctypes.c_ushort),
        ("dwChannelMask", ctypes.c_uint32),
        ("SubFormat", GUID),
    ]


def _com_method(ptr, index: int, restype, argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = _WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtbl[index])


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"{what} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")


def _release(ptr) -> None:
    if ptr and ptr.value:
        try:
            _com_method(ptr, 2, ctypes.c_ulong, [])(ptr)
        except Exception:
            pass


@dataclass(frozen=True)
class CaptureFormat:
    rate: int
    channels: int
    bits: int
    is_float: bool
    block_align: int


class WasapiLoopback:
    """Capture the default render endpoint into 20 ms mono blocks @48 kHz."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._blocks: deque[tuple[int, float, np.ndarray]] = deque(maxlen=int(RING_SEC * SR / HOP) + 8)
        self._next_index = 0
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self.format: CaptureFormat | None = None

        self._pending = np.empty(0, dtype=np.float64)
        self._t_next: float | None = None
        self._lp_sos = None
        self._lp_zi = None
        self._rs_last: float | None = None
        self._rs_phase = 0.0

    # ---------------------------------------------------------------- public
    @property
    def error(self) -> str | None:
        return self._error

    def start(self, timeout: float = 4.0) -> bool:
        if self._thread is not None:
            return self._error is None
        self._error = None
        self.format = None
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="rhythm-wasapi", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)
        return self._error is None

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def blocks_since(self, t_min: float) -> tuple[list[tuple[int, float, np.ndarray]], int]:
        """Return blocks with ``t >= t_min`` plus the latest block index (-1 if none)."""
        with self._cond:
            if not self._blocks:
                return [], self._next_index - 1
            latest = self._next_index - 1
            return [b for b in self._blocks if b[1] >= t_min], latest

    def wait_blocks(self, after_index: int, timeout: float = 0.1) -> tuple[list[tuple[int, float, np.ndarray]], int]:
        """Wait for blocks after ``after_index``; returns them and the latest index."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._stop.is_set():
                latest = self._next_index - 1
                if latest > after_index:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return [], latest
                self._cond.wait(remaining)
            if self._stop.is_set():
                return [], self._next_index - 1
            return [b for b in self._blocks if b[0] > after_index], self._next_index - 1

    # ------------------------------------------------------------- capture
    def _run(self) -> None:
        ole32 = ctypes.windll.ole32
        enum = ctypes.c_void_p()
        device = ctypes.c_void_p()
        client = ctypes.c_void_p()
        capture = ctypes.c_void_p()
        fmt_ptr = ctypes.c_void_p()
        com_ready = False
        try:
            _check(ole32.CoInitializeEx(None, _COINIT_MULTITHREADED), "CoInitializeEx")
            com_ready = True

            enum_iid = GUID(_IID_IMMDeviceEnumerator)
            clsid = GUID(_CLSID_MMDeviceEnumerator)
            _check(
                ole32.CoCreateInstance(
                    ctypes.byref(clsid), None, _CLSCTX_ALL, ctypes.byref(enum_iid),
                    ctypes.byref(enum),
                ),
                "CoCreateInstance(MMDeviceEnumerator)",
            )
            _check(
                _com_method(enum, 4, _HRESULT, [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)])(
                    enum, _E_RENDER, _E_CONSOLE, ctypes.byref(device)
                ),
                "GetDefaultAudioEndpoint",
            )
            client_iid = GUID(_IID_IAudioClient)
            _check(
                _com_method(
                    device, 3, _HRESULT,
                    [ctypes.POINTER(GUID), ctypes.c_ulong, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
                )(device, ctypes.byref(client_iid), _CLSCTX_ALL, None, ctypes.byref(client)),
                "IMMDevice.Activate",
            )
            _check(
                _com_method(client, 8, _HRESULT, [ctypes.POINTER(ctypes.c_void_p)])(
                    client, ctypes.byref(fmt_ptr)
                ),
                "GetMixFormat",
            )
            self.format = self._parse_format(fmt_ptr)
            self._configure_resampler(self.format)

            # Shared-mode loopback needs a non-zero buffer duration; periodicity 0.
            _check(
                _com_method(
                    client, 3, _HRESULT,
                    [ctypes.c_int, ctypes.c_ulong, ctypes.c_longlong, ctypes.c_longlong,
                     ctypes.c_void_p, ctypes.c_void_p],
                )(client, _AUDCLNT_SHAREMODE_SHARED, _AUDCLNT_STREAMFLAGS_LOOPBACK,
                  _BUFFER_HNS, 0, fmt_ptr, None),
                "IAudioClient.Initialize(loopback)",
            )
            cap_iid = GUID(_IID_IAudioCaptureClient)
            _check(
                _com_method(client, 14, _HRESULT, [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)])(
                    client, ctypes.byref(cap_iid), ctypes.byref(capture)
                ),
                "IAudioClient.GetService(IAudioCaptureClient)",
            )
            _check(_com_method(client, 10, _HRESULT, [])(client), "IAudioClient.Start")
            self._ready.set()

            packet_frames = ctypes.c_uint32()
            data_ptr = ctypes.POINTER(ctypes.c_ubyte)()
            frame_count = ctypes.c_uint32()
            flags = ctypes.c_uint32()
            dev_pos = ctypes.c_uint64()
            qpc_pos = ctypes.c_uint64()

            while not self._stop.is_set():
                _check(
                    _com_method(capture, 5, _HRESULT, [ctypes.POINTER(ctypes.c_uint32)])(
                        capture, ctypes.byref(packet_frames)
                    ),
                    "GetNextPacketSize",
                )
                if packet_frames.value == 0:
                    time.sleep(_POLL_SEC)
                    continue
                _check(
                    _com_method(
                        capture, 3, _HRESULT,
                        [ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
                         ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                         ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
                    )(capture, ctypes.byref(data_ptr), ctypes.byref(frame_count),
                      ctypes.byref(flags), ctypes.byref(dev_pos), ctypes.byref(qpc_pos)),
                    "GetBuffer",
                )
                try:
                    silent = bool(flags.value & _AUDCLNT_BUFFERFLAGS_SILENT)
                    if frame_count.value:
                        self._consume(data_ptr, frame_count.value, silent, self.format)
                finally:
                    _check(
                        _com_method(capture, 4, _HRESULT, [ctypes.c_uint32])(
                            capture, frame_count.value
                        ),
                        "ReleaseBuffer",
                    )
        except Exception as exc:  # capture must never take the agent down
            self._error = str(exc)
            self._ready.set()
        finally:
            _release(capture)
            _release(client)
            _release(device)
            _release(enum)
            if fmt_ptr:
                try:
                    ctypes.windll.ole32.CoTaskMemFree(fmt_ptr)
                except Exception:
                    pass
            if com_ready:
                try:
                    ole32.CoUninitialize()
                except Exception:
                    pass
            with self._cond:
                self._cond.notify_all()

    def _parse_format(self, fmt_ptr) -> CaptureFormat:
        fmt = ctypes.cast(fmt_ptr, ctypes.POINTER(WAVEFORMATEX)).contents
        bits = int(fmt.wBitsPerSample)
        is_float = fmt.wFormatTag == _WAVE_FORMAT_IEEE_FLOAT
        if fmt.wFormatTag == _WAVE_FORMAT_EXTENSIBLE:
            ext = ctypes.cast(fmt_ptr, ctypes.POINTER(WAVEFORMATEXTENSIBLE)).contents
            is_float = ext.SubFormat.Data1 == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
            if not is_float and ext.SubFormat.Data1 != _KSDATAFORMAT_SUBTYPE_PCM:
                raise OSError(f"unsupported mix subformat {ext.SubFormat.Data1}")
        return CaptureFormat(
            rate=int(fmt.nSamplesPerSec),
            channels=int(fmt.nChannels),
            bits=bits,
            is_float=is_float,
            block_align=int(fmt.nBlockAlign),
        )

    def _consume(self, data_ptr, frames: int, silent: bool, fmt: CaptureFormat) -> None:
        if silent:
            mono = np.zeros(frames, dtype=np.float64)
        else:
            raw = ctypes.string_at(data_ptr, frames * fmt.block_align)
            mono = self._to_mono(raw, frames, fmt)
        mono48 = self._resample(mono, fmt.rate)
        if mono48.size == 0:
            return
        self._pending = np.concatenate((self._pending, mono48))
        while self._pending.size >= HOP:
            block = self._pending[:HOP]
            self._pending = self._pending[HOP:]
            self._push(block)

    @staticmethod
    def _to_mono(raw: bytes, frames: int, fmt: CaptureFormat) -> np.ndarray:
        ch = max(1, fmt.channels)
        if fmt.is_float and fmt.bits == 32:
            data = np.frombuffer(raw, dtype=np.float32)
        elif fmt.is_float and fmt.bits == 64:
            data = np.frombuffer(raw, dtype=np.float64)
        elif fmt.bits == 16:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        elif fmt.bits == 24:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= (1 << 23), v - (1 << 24), v)
            data = v.astype(np.float64) / float(1 << 23)
        elif fmt.bits == 32:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
        else:
            raise OSError(f"unsupported PCM bit depth {fmt.bits}")
        data = data[: frames * ch].reshape(-1, ch)
        if ch == 1:
            return np.asarray(data[:, 0], dtype=np.float64)
        return np.asarray(data.mean(axis=1), dtype=np.float64)

    def _configure_resampler(self, fmt: CaptureFormat) -> None:
        self._rs_last = None
        self._rs_phase = 0.0
        self._lp_sos = None
        self._lp_zi = None
        if fmt.rate > SR:
            from scipy.signal import butter

            self._lp_sos = butter(4, 20000.0, "lowpass", fs=fmt.rate, output="sos")
            self._lp_zi = np.zeros((self._lp_sos.shape[0], 2))

    def _resample(self, x: np.ndarray, rate: int) -> np.ndarray:
        if rate == SR or x.size == 0:
            return x
        from scipy.signal import sosfilt

        y = x
        if self._lp_sos is not None and self._lp_zi is not None:
            y, self._lp_zi = sosfilt(self._lp_sos, y, zi=self._lp_zi)
        if self._rs_last is None:
            self._rs_last = float(y[0])
            self._rs_phase = 0.0
        step = rate / float(SR)
        cat = np.concatenate(([self._rs_last], y))
        max_u = len(y) - 1e-9
        if self._rs_phase > max_u:
            self._rs_last = float(y[-1])
            return np.empty(0, dtype=np.float64)
        count = int(np.floor((max_u - self._rs_phase) / step)) + 1
        u = self._rs_phase + np.arange(count, dtype=np.float64) * step
        idx = np.floor(u).astype(np.int64)
        frac = u - idx
        idx = np.clip(idx, 0, len(cat) - 2)
        out = cat[idx] * (1.0 - frac) + cat[idx + 1] * frac
        self._rs_phase = float(u[-1] + step - len(y))
        self._rs_last = float(y[-1])
        return out

    def _push(self, block: np.ndarray) -> None:
        if self._t_next is None:
            # The packet has already been played by the time we read it; a constant
            # offset is harmless because whoosh and notes share this clock.
            self._t_next = time.monotonic() - 0.1
        t = self._t_next
        self._t_next += HOP / float(SR)
        with self._cond:
            self._blocks.append((self._next_index, t, np.asarray(block, dtype=np.float64)))
            self._next_index += 1
            self._cond.notify_all()


class RhythmAudioRuntime:
    """Capture + streaming detector, scoped to one resident-assist run."""

    def __init__(self, template_dir: Path | str | None = None, bar: float = DEFAULT_BAR) -> None:
        self.capture = WasapiLoopback()
        self.detector = RhythmAudioDetector(template_dir=template_dir, bar=bar) if template_dir else RhythmAudioDetector(bar=bar)
        self.bar = float(bar)
        self._feed_stop = threading.Event()
        self._feed_thread: threading.Thread | None = None
        self._active = False
        self._anchor_whoosh: float | None = None
        self._anchor_round = 0
        self.beat_period: float | None = None
        self.beat_zero: float | None = None
        self.initial_ts: float | None = None
        self._clock_offset: float | None = None
        self._phase_origin: float | None = None

    # ---------------------------------------------------------------- public
    @property
    def error(self) -> str | None:
        return self.capture.error

    @property
    def clock_offset(self) -> float | None:
        """Session-clock minus audio-clock offset set by ``banner_frame``."""
        return self._clock_offset

    @property
    def available(self) -> bool:
        return self.capture.error is None and self.capture.format is not None

    def start(self) -> bool:
        return self.capture.start()

    def stop(self) -> None:
        self.end_session()
        self.capture.stop()

    def begin_session(self) -> bool:
        if not self.available:
            return False
        self.end_session()
        self.detector.reset()
        self._anchor_whoosh = None
        self._anchor_round = 0
        self.beat_period = None
        self.beat_zero = None
        self._clock_offset = None
        self._phase_origin = None
        count_blocks, _ = self.capture.blocks_since(time.monotonic() - COUNTDOWN_WINDOW_SEC)
        if count_blocks:
            count_audio = np.concatenate([block for _, _, block in count_blocks])
            found = beat_from_countdown(count_audio, self.detector.template_dir)
            if found is not None:
                self.beat_zero = count_blocks[0][1] + found[0]
                self.beat_period = found[1]
        self._active = True
        start_t = time.monotonic() - PREROLL_SEC
        blocks, latest = self.capture.blocks_since(start_t)
        self._feed_stop.clear()
        self._feed_thread = threading.Thread(
            target=self._feed_loop,
            args=(blocks, latest),
            name="rhythm-feed",
            daemon=True,
        )
        self._feed_thread.start()
        return True

    def end_session(self) -> None:
        if not self._active:
            return
        self._active = False
        self._feed_stop.set()
        with self.capture._cond:
            self.capture._cond.notify_all()
        if self._feed_thread is not None:
            self._feed_thread.join(timeout=2.0)
            self._feed_thread = None

    def round_notes(self, expected_listen: float, round_index: int,
                    tol: float = 1.5, bar: float | None = None) -> tuple[float, list[Note]]:
        """Notes for the LISTEN bar of ``round_index``.

        Returns ``(whoosh_time, notes)``; ``(0.0, [])`` means the audio has no anchor
        yet and the caller should leave this round without a chart.

        Whoosh recall is not reliable on every song (some cues are masked by the music),
        so a detected whoosh is only used when it lands within ``tol`` of the visual
        LISTEN start. If it is missing, the round start is extrapolated from the last
        anchored whoosh and the visually measured bar. The detector emits note
        candidates continuously; this method selects the ones inside the round window.
        """
        bar = float(self.detector.bar) if bar is None else float(bar)
        whooshes = list(self.detector.whooshes)
        if whooshes and abs(whooshes[-1] - expected_listen) <= tol:
            self._anchor_whoosh = whooshes[-1]
            self._anchor_round = round_index
            return self._anchor_whoosh, self.notes_for_whoosh(self._anchor_whoosh, bar=bar)
        if self._anchor_whoosh is None:
            return 0.0, []
        expected = self._anchor_whoosh + (round_index - self._anchor_round) * 2.0 * bar
        return expected, self.notes_for_whoosh(expected, bar=bar)

    def notes_for_window(self, start: float, bar: float) -> list[Note]:
        """Notes inside ``[start, start + bar)``, snapped to the beat grid."""
        self._refresh_beat(bar)
        best: dict[int, Note] = {}
        for note in list(self.detector.notes):
            if not (start - 0.10 <= note.t < start + bar - 0.02):
                continue
            if self.beat_period is not None and self.beat_zero is not None:
                snapped = snap_note_to_beat(note, self.beat_zero, self.beat_period)
                step = self.beat_period / BEAT_SUBDIVISIONS
                index = int(round((snapped.t - self.beat_zero) / step))
            else:
                snapped = snap_note_to_grid(note, start, bar)
                step = bar / 16.0
                downbeat = start + bar / 4.0
                index = int(round((snapped.t - downbeat) / step))
            if not (start <= snapped.t < start + bar):
                continue
            if index not in best or snapped.score > best[index].score:
                best[index] = snapped
        return [best[index] for index in sorted(best)]

    def notes_for_session(self, start: float, bar: float) -> list[Note]:
        """Notes for a session-clock LISTEN start (uses the calibrated clock offset)."""
        if self._clock_offset is None:
            return []
        return self.notes_for_window(start - self._clock_offset, bar)

    def notes_for_whoosh(self, whoosh: float, bar: float | None = None) -> list[Note]:
        """Notes belonging to ``whoosh``'s LISTEN bar, snapped to the beat grid.

        With a 3-2-1 beat clock, notes snap to the global beat subdivisions; without
        one, the round's 4/4 bar grid is the fallback. ``bar`` should be the visually
        measured LISTEN duration for the current round.
        """
        bar = float(self.detector.bar) if bar is None else float(bar)
        return self.notes_for_window(whoosh, bar)

    def _valid_whooshes(self, bar: float) -> list[float]:
        """Whooshes that actually have detected notes in their LISTEN bar.

        A whoosh-shaped false positive in the music would otherwise create an empty
        round and shift the synthetic LISTEN/PLAY phase.
        """
        notes = list(self.detector.notes)
        valid = []
        for whoosh in list(self.detector.whooshes):
            if any(whoosh - 0.05 <= note.t < whoosh + bar - 0.02 for note in notes):
                valid.append(whoosh)
        return valid

    def _refresh_beat(self, bar: float) -> None:
        """Re-anchor the beat clock to the song's bar once two valid whooshes exist.

        The 3-2-1 interval is a short two-gap estimate and can drift by a few ms per
        beat over a song. The whoosh spacing gives the actual bar; anchor ``beat_zero``
        on the newest valid whoosh and keep the count-in's beats-per-bar ratio.
        """
        if self.beat_period is None:
            return
        valid = self._valid_whooshes(bar)
        if len(valid) < 2:
            return
        beats = max(1, int(round(bar / self.beat_period)))
        self.beat_period = bar / beats
        self.beat_zero = valid[-1]

    def banner_frame(self, now: float) -> dict | None:
        """Synthetic banner phase for the audio-only session (no screen capture).

        The entry frame aligns to the first valid whoosh, which also calibrates the
        audio clock used by the chart; LISTEN/PLAY then run on the session clock.
        Later whoosh misses (the cue is often buried by the music) must not stop
        the phase: the beat clock keeps ticking and the next PLAY transition still
        needs to be caught. Only a long gap in detected notes (celebration/lobby)
        ends the session.
        """
        if self.beat_period is not None:
            bar = self.beat_period * 4.0
        else:
            bar = float(self.detector.bar) if self.detector.bar else DEFAULT_BAR
        valid = self._valid_whooshes(bar)
        if self._clock_offset is None:
            if not valid:
                return None
            base = self.initial_ts if self.initial_ts is not None else now
            self._clock_offset = base - valid[0]
            self._phase_origin = base
        base = self._phase_origin if self._phase_origin is not None else now
        if now < base - 0.05:
            return None
        index = int((now - base) // bar)
        phase = "LISTEN" if index % 2 == 0 else "PLAY"

        last_note = max((note.t for note in self.detector.notes), default=None)
        if last_note is not None:
            audio_now = now - self._clock_offset
            if audio_now > last_note + PHASE_END_SILENCE_BARS * bar + 0.1:
                return None
        return {"phase": phase}

    # --------------------------------------------------------------- feeder
    def _feed_loop(self, initial: list[tuple[int, float, np.ndarray]], latest: int) -> None:
        detector = self.detector
        index = latest
        for block_index, t, block in initial:
            if self._feed_stop.is_set():
                return
            detector.feed(block, t)
            index = block_index
        while not self._feed_stop.is_set():
            blocks, latest = self.capture.wait_blocks(index, timeout=0.05)
            for block_index, t, block in blocks:
                if self._feed_stop.is_set():
                    return
                detector.feed(block, t)
                index = block_index
