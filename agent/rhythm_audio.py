"""Audio-side detector for 阿莱舞台「节奏挑战」(Petit Planet).

The host's A/W/D demonstration sounds are fixed samples; this module detects them in
the game audio and turns them into note times. It is the audio counterpart of
`rhythm_vision.py`, with no GUI/threading dependencies and no librosa (numpy/scipy only).

Pipeline
--------
- 48 kHz mono; a 300-6000 Hz band-pass and template normalized cross-correlation give
  the raw candidate score.
- Weak candidates are re-scored on a harmonic/percussive-separated (HPSS) version of a
  rolling 2 s window; the percussive component suppresses the sustained music bed.
- A ``whoosh`` template marks the start of every LISTEN bar. The bar after the whoosh
  begins one beat later; notes are placed on a 16th grid for display.
- A -136.3 ms: the A template's reference point is about one 16th later than the sound
  (calibrated against a hand-verified chart); W/D need no correction.

The module exposes both an offline analyzer (used by the debug UI) and a streaming
detector (``feed`` + ``service_pending``) for the agent.

Tunables (module constants)
---------------------------
- ``SR = 48000`` / ``BAND = (300, 6000)``: capture rate and detection band.
- ``TEMPLATE_LEN = 0.40 s``, ``HOP = 20 ms``, ``NFFT``: streaming window / step.
- ``RAW_ACCEPT``: direct-accept NCC per key (A 0.55 / W 0.45 / D 0.55);
  ``RAW_FLOOR = 0.40`` and ``HPSS_THR`` (A 0.55 / W 0.50 / D 0.55) gate HPSS review.
- ``WHOOSH_THR = 0.50``, ``WHOOSH_MIN_GAP = 3.0 s``: LISTEN-bar whoosh.
- ``COUNTDOWN_THR = 0.60``: 3-2-1 count-in beeps (0.45–0.65 s spacing).
- ``KEY_TIME_OFFSET = {"A": -0.1363, "W": 0.0, "D": 0.0}``: A template reference is one
  16th late; W/D need no correction.
- ``DEFAULT_BAR = 2.181 s``; ``RhythmAudioDetector`` updates the bar from whoosh spacing.
- ``GRID_PHASE_SEC = 0.0``: optional 16th-grid phase calibration. Detected LISTEN
  notes are snapped to ``whoosh + bar/4 + phase + slot * bar/16`` before scheduling.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import (
    butter,
    fftconvolve,
    find_peaks,
    istft,
    resample_poly,
    sosfilt,
    stft,
)

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = ROOT / "resource"
DEFAULT_TEMPLATE_DIR = RESOURCE / "audio" / "rhythm"

SR = 48000
SR_HPSS = 22050
RESAMPLE_UP = 147  # 48000 * 147 / 320 = 22050
RESAMPLE_DOWN = 320

BAND = (300.0, 6000.0)
PRE = 0.15
POST = 0.25
TEMPLATE_LEN = int((PRE + POST) * SR)          # 19200 @48k
HPSS_TEMPLATE_LEN = int((PRE + POST) * SR_HPSS)  # 8820 @22.05k
HOP = 960                                        # 20 ms
NFFT = 1 << int(np.ceil(np.log2(TEMPLATE_LEN + HOP)))

WHOOSH_PRE = 0.08
WHOOSH_THR = 0.50
WHOOSH_MIN_GAP = 3.0
COUNTDOWN_THR = 0.60
COUNTDOWN_MIN_GAP = 0.30
COUNTDOWN_MAX_GAP = 1.00
BEAT_SUBDIVISIONS = 4

RAW_ACCEPT = {"A": 0.55, "W": 0.45, "D": 0.55}
RAW_FLOOR = 0.40
HPSS_THR = {"A": 0.55, "W": 0.50, "D": 0.55}
HPSS_WIN = 2.0
VERIFY_DELAY = 0.30

# The A template reference is one 16th later than the actual sound.
KEY_TIME_OFFSET = {"A": -0.1363, "W": 0.0, "D": 0.0}

DEFAULT_BAR = 2.181
GRID_PHASE_SEC = 0.0  # optional 16th-grid phase calibration; 0 = whoosh + bar/4
KEYS = "AWD"
WHOOSH_FILES = ("whoosh.npy",)


@dataclass(frozen=True)
class Note:
    """A detected note. ``t`` is the corrected sound time in seconds."""

    t: float
    key: str
    score: float
    source: str = "raw"  # "raw" | "hpss"

    def shifted(self, dt: float) -> "Note":
        return Note(self.t + dt, self.key, self.score, self.source)


@dataclass
class Round:
    """One LISTEN + PLAY bar pair."""

    listen_start: float
    play_start: float
    bar: float
    listen_slots: str
    play_slots: str
    listen_notes: list[Note] = field(default_factory=list)
    play_notes: list[Note] = field(default_factory=list)
    song: int = 0          # 1-based song index (split by 321 countdown / long gaps)
    index: int = 0         # 1-based round index inside the song
    beat: float = 0.0      # one beat duration used for this round's grid
    slots: int = 16        # subdivisions drawn for the LISTEN/PLAY bar


@dataclass
class Analysis:
    notes: list[Note]
    whooshes: list[float]
    rounds: list[Round]
    bar: float
    countdowns: list[float] = field(default_factory=list)
    beat_period: float = 0.0
    beat_zero: float = 0.0


def _bandpass(sr: int):
    return butter(4, BAND, "bandpass", fs=sr, output="sos")


def _load_template(path: Path, length: int | None = None) -> np.ndarray:
    t = np.load(path).astype(np.float64)
    if length is not None:
        t = t[:length]
    t = t - t.mean()
    norm = np.linalg.norm(t)
    if norm <= 1e-9:
        raise ValueError(f"empty template: {path}")
    return t / norm


def resample_48k_to_22k(x: np.ndarray) -> np.ndarray:
    return resample_poly(np.asarray(x, dtype=np.float64), RESAMPLE_UP, RESAMPLE_DOWN)


def _ncc(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Sliding normalized cross-correlation at every sample."""
    c = fftconvolve(signal, template[::-1], mode="valid")
    cs = np.concatenate(([0.0], np.cumsum(signal * signal)))
    energy = cs[len(template):] - cs[:-len(template)]
    return c / np.sqrt(np.maximum(energy, 1e-12))


def hpss_percussive(
    x: np.ndarray,
    sr: int = SR_HPSS,
    n_fft: int = 2048,
    hop: int = 512,
    kernel: int = 31,
    margin: float = 3.0,
) -> np.ndarray:
    """Harmonic/percussive separation, scipy-only (librosa-compatible soft mask)."""
    x = np.asarray(x, dtype=np.float64)
    f, t, Z = stft(
        x,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    S = np.abs(Z)
    H = median_filter(S, size=(1, kernel), mode="nearest")
    P = median_filter(S, size=(kernel, 1), mode="nearest")
    H2 = H * H
    P2 = P * P
    mask = P2 / (P2 + margin * H2 + 1e-12)
    _, out = istft(
        Z * mask,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary=True,
    )
    if len(out) < len(x):
        out = np.pad(out, (0, len(x) - len(out)))
    return out[: len(x)]


def hpss_percussive_chunked(
    x: np.ndarray,
    sr: int = SR_HPSS,
    chunk_sec: float = 30.0,
    overlap_sec: float = 1.0,
) -> np.ndarray:
    """Process long signals in chunks to keep the STFT/median memory bounded."""
    x = np.asarray(x, dtype=np.float64)
    chunk = int(chunk_sec * sr)
    overlap = int(overlap_sec * sr)
    if len(x) <= chunk:
        return hpss_percussive(x, sr)
    out = np.zeros_like(x)
    start = 0
    while start < len(x):
        end = min(len(x), start + chunk)
        seg = x[max(0, start - overlap):end]
        perc = hpss_percussive(seg, sr)
        # keep only the non-overlapped tail
        off = start - max(0, start - overlap)
        out[start:end] = perc[off:off + (end - start)]
        start = end
    return out


class RhythmAudioDetector:
    """Streaming detector. Feed 20 ms (960-sample @48k) chunks; service weak notes.

    ``feed`` returns immediately-accepted notes. Weak candidates are queued and
    resolved by ``service_pending(now)`` (run it on a worker thread in production).
    """

    def __init__(
        self,
        template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
        bar: float = DEFAULT_BAR,
        hpss: bool = True,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.bar = float(bar)
        self._default_bar = float(bar)
        self.hpss = hpss
        self.t48 = {k: _load_template(self.template_dir / f"{k.lower()}.npy") for k in KEYS}
        self.whoosh = _load_template(self.template_dir / "whoosh.npy")
        self.t22 = {
            k: _load_template(self.template_dir / f"{k.lower()}.npy", TEMPLATE_LEN)
            for k in KEYS
        }
        self.t22 = {
            k: resample_48k_to_22k(t)[:HPSS_TEMPLATE_LEN] for k, t in self.t22.items()
        }
        for k, t in self.t22.items():
            self.t22[k] = t / np.linalg.norm(t)
        self._sos48 = _bandpass(SR)
        self._sos22 = _bandpass(SR_HPSS)
        self._t48_fft = {k: np.fft.rfft(t, NFFT) for k, t in self.t48.items()}
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.bar = self._default_bar
        self._zi = np.zeros((self._sos48.shape[0], 2))
        self._buf: deque[float] = deque(maxlen=TEMPLATE_LEN + HOP)
        self._ring: deque[tuple[float, np.ndarray]] = deque()
        self._ring_len = int((HPSS_WIN + 1.0) * SR)
        self._ring_samples = 0
        self._prev = {k: (0.0, 0.0) for k in KEYS}
        self._prev_whoosh = (0.0, 0.0)
        self._pending: list[tuple[float, str, float, float]] = []
        self.listen_start: float | None = None
        self.last_whoosh = -1e9
        self.whooshes: list[float] = []
        self.notes: list[Note] = []
        self._seen: set[tuple[float, str]] = set()

    # ------------------------------------------------------------ streaming
    def feed(self, chunk: np.ndarray, t: float) -> list[Note]:
        """Feed one 20 ms chunk starting at absolute time ``t`` (seconds)."""
        chunk = np.asarray(chunk, dtype=np.float64)
        y, self._zi = sosfilt(self._sos48, chunk[:HOP], zi=self._zi)
        self._buf.extend(y)
        self._ring.append((t + len(chunk[:HOP]) / SR, y.copy()))
        self._ring_samples += len(y)
        while self._ring_samples > self._ring_len and self._ring:
            _, old = self._ring.popleft()
            self._ring_samples -= len(old)

        emitted: list[Note] = []
        if len(self._buf) == self._buf.maxlen:
            w = np.asarray(self._buf, dtype=np.float64)
            n_valid = len(w) - TEMPLATE_LEN + 1
            R = np.fft.rfft(w, NFFT)
            cs = np.concatenate(([0.0], np.cumsum(w * w)))
            starts = np.arange(n_valid)
            energy = cs[starts + TEMPLATE_LEN] - cs[starts]

            # whoosh (bar-start cue)
            nw = fftconvolve(w, self.whoosh[::-1], mode="valid")
            ew = cs[len(self.whoosh):] - cs[:-len(self.whoosh)]
            whoosh_ncc = nw / np.sqrt(np.maximum(ew, 1e-12))
            jw = int(np.argmax(whoosh_ncc))
            vw = float(whoosh_ncc[jw])
            t_whoosh = (int(t * SR) - TEMPLATE_LEN + jw) / SR + WHOOSH_PRE
            pw, _ = self._prev_whoosh
            if pw >= WHOOSH_THR and vw <= pw and (t_whoosh - self.last_whoosh) > WHOOSH_MIN_GAP:
                if self.last_whoosh > 0.0:
                    period = t_whoosh - self.last_whoosh
                    if 2.5 <= period <= 6.5:
                        self.bar = period / 2.0
                self.listen_start = t_whoosh
                self.last_whoosh = t_whoosh
                self.whooshes.append(t_whoosh)
            self._prev_whoosh = (vw, t_whoosh)

            for k in KEYS:
                c = np.fft.irfft(R * np.conj(self._t48_fft[k]), NFFT)[:n_valid]
                ncc = c / np.sqrt(np.maximum(energy, 1e-12))
                j = int(np.argmax(ncc))
                v = float(ncc[j])
                t_ref = (int(t * SR) - TEMPLATE_LEN + int(starts[j])) / SR + PRE
                pv, pt = self._prev[k]
                if pv >= RAW_FLOOR and v <= pv:
                    if pv >= RAW_ACCEPT[k]:
                        emitted.extend(self._emit(pt, k, pv, "raw"))
                    else:
                        self._pending.append((pt, k, pv, pt + VERIFY_DELAY + 0.02))
                self._prev[k] = (v, t_ref)

        emitted.extend(self.service_pending(t + len(chunk[:HOP]) / SR))
        return emitted

    def service_pending(self, now: float) -> list[Note]:
        """Resolve weak candidates whose HPSS window is complete (call from a worker)."""
        if not self._pending or not self.hpss:
            return []
        out: list[Note] = []
        still = []
        for t_ref, k, raw, ready in self._pending:
            if now < ready:
                still.append((t_ref, k, raw, ready))
                continue
            score = self._hpss_score(t_ref, k)
            if score >= HPSS_THR[k]:
                out.extend(self._emit(t_ref, k, score, "hpss"))
        self._pending = still
        return out

    def _emit(self, t_ref: float, key: str, score: float, source: str) -> list[Note]:
        t = t_ref + KEY_TIME_OFFSET[key]
        dedup = (round(t, 2), key)
        if dedup in self._seen:
            return []
        self._seen.add(dedup)
        note = Note(t=t, key=key, score=score, source=source)
        self.notes.append(note)
        return [note]

    def _hpss_score(self, t_ref: float, key: str) -> float:
        end = t_ref + VERIFY_DELAY
        start = max(0.0, end - HPSS_WIN)
        samples = np.concatenate([chunk for _, chunk in self._ring])
        # the ring covers roughly the last HPSS_WIN+1 s ending at the current chunk
        need = int((end - start) * SR)
        if len(samples) < need:
            return -9.0
        seg48 = samples[-need:]
        seg22 = resample_48k_to_22k(seg48)
        seg22 = sosfilt(self._sos22, seg22)
        perc = hpss_percussive(seg22)
        tpl = self.t22[key]
        ncc = _ncc(perc, tpl)
        exp = int(round(((t_ref - PRE) - start) * SR_HPSS))
        m = int(0.012 * SR_HPSS)
        lo, hi = max(0, exp - m), min(len(ncc), exp + m + 1)
        if hi <= lo:
            return -9.0
        return float(ncc[lo:hi].max())


# ---------------------------------------------------------------- offline API
def _detect_whooshes(audio48: np.ndarray, template_dir: Path) -> list[float]:
    band = sosfilt(_bandpass(SR), audio48)
    whoosh = _load_template(Path(template_dir) / "whoosh.npy")
    ncc = _ncc(band, whoosh)
    times = np.arange(len(ncc)) / SR + WHOOSH_PRE
    peaks, _ = find_peaks(ncc, height=WHOOSH_THR, distance=int(WHOOSH_MIN_GAP * SR))
    return [float(times[p]) for p in peaks]


def _detect_countdown_groups(audio48: np.ndarray, template_dir: Path) -> list[tuple[float, float, float]]:
    """Find 3-2-1 groups with equal beep spacing; returns (t3, t2, t1)."""
    path = Path(template_dir) / "countdown_beep.npy"
    if not path.exists():
        return []
    tpl = _load_template(path)
    band = sosfilt(_bandpass(SR), audio48)
    ncc = _ncc(band, tpl)
    times = np.arange(len(ncc)) / SR + WHOOSH_PRE
    peaks, _ = find_peaks(ncc, height=COUNTDOWN_THR, distance=int(0.15 * SR))
    beeps = [float(times[p]) for p in peaks]
    groups: list[tuple[float, float, float]] = []
    i = 0
    while i + 2 < len(beeps):
        d1 = beeps[i + 1] - beeps[i]
        d2 = beeps[i + 2] - beeps[i + 1]
        if (
            COUNTDOWN_MIN_GAP <= d1 <= COUNTDOWN_MAX_GAP
            and COUNTDOWN_MIN_GAP <= d2 <= COUNTDOWN_MAX_GAP
            and abs(d1 - d2) <= 0.15
        ):
            groups.append((beeps[i], beeps[i + 1], beeps[i + 2]))
            i += 3
        else:
            i += 1
    return groups


def _detect_countdown(audio48: np.ndarray, template_dir: Path) -> list[float]:
    """Detect the 3-2-1 count-in; returns the times of the "1" beep of each group."""
    return [group[2] for group in _detect_countdown_groups(audio48, template_dir)]


def beat_from_countdown(audio48: np.ndarray, template_dir: Path) -> tuple[float, float] | None:
    """Return ``(beat_zero, beat_period)`` from the last 3-2-1 group.

    ``beat_zero`` is the first beep of the group; the three beeps are consecutive
    beats, so the beat grid extends over the whole song from there.
    """
    groups = _detect_countdown_groups(audio48, template_dir)
    if not groups:
        return None
    t3, _, t1 = groups[-1]
    period = (t1 - t3) / 2.0
    if period <= 0.0:
        return None
    return t3, period


def _detect_notes(audio48: np.ndarray, template_dir: Path) -> list[Note]:
    mono22 = resample_48k_to_22k(audio48)
    raw22 = sosfilt(_bandpass(SR_HPSS), mono22)
    perc22 = sosfilt(_bandpass(SR_HPSS), hpss_percussive_chunked(mono22))
    t22 = {}
    for k in KEYS:
        t = _load_template(Path(template_dir) / f"{k.lower()}.npy", TEMPLATE_LEN)
        t = resample_48k_to_22k(t)[:HPSS_TEMPLATE_LEN]
        t22[k] = t / np.linalg.norm(t)
    events: list[Note] = []
    for k in KEYS:
        curve = np.maximum(_ncc(raw22, t22[k]), _ncc(perc22, t22[k]))
        times = np.arange(len(curve)) / SR_HPSS + PRE
        peaks, _ = find_peaks(curve, height=RAW_FLOOR, distance=int(0.12 * SR_HPSS))
        for p in peaks:
            # the offline path uses the real thresholds, not the streaming split
            if curve[p] < RAW_ACCEPT[k] and curve[p] < HPSS_THR[k]:
                continue
            events.append(
                Note(
                    t=float(times[p]) + KEY_TIME_OFFSET[k],
                    key=k,
                    score=float(curve[p]),
                    source="raw" if curve[p] >= RAW_ACCEPT[k] else "hpss",
                )
            )
    events.sort(key=lambda n: n.t)
    merged: list[Note] = []
    for n in events:
        if merged and n.t - merged[-1].t < 0.09:
            if n.score > merged[-1].score:
                merged[-1] = n
        else:
            merged.append(n)
    return merged


def _slot(t: float, start: float, beat: float, slots: int) -> int:
    step = beat / BEAT_SUBDIVISIONS
    origin = start + beat
    return int(round((t - origin) / step))


def snap_note_to_beat(note: Note, beat_zero: float, beat_period: float,
                      subdivisions: int = BEAT_SUBDIVISIONS) -> Note:
    """Move a detected note to the nearest beat-subdivision line."""
    if beat_period <= 0.0 or subdivisions <= 0:
        return note
    step = beat_period / subdivisions
    index = int(round((note.t - beat_zero) / step))
    target = beat_zero + index * step
    return note.shifted(target - note.t)


def snap_note_to_grid(note: Note, whoosh: float, bar: float,
                      phase: float = GRID_PHASE_SEC) -> Note:
    """Bar-based fallback: snap to the 4/4 16th grid when no beat clock exists."""
    if bar <= 0.0:
        return note
    step = bar / 16.0
    downbeat = whoosh + bar / 4.0 + phase
    slot = int(round((note.t - downbeat) / step))
    target = downbeat + slot * step
    if not (whoosh <= target < whoosh + bar):
        return note
    return note.shifted(target - note.t)


def _slots(notes: list[Note], start: float, beat: float, slots: int) -> str:
    grid = ["."] * max(0, slots)
    best: dict[int, Note] = {}
    for n in notes:
        j = _slot(n.t, start, beat, slots)
        if 0 <= j < slots and (j not in best or n.score > best[j].score):
            best[j] = n
    for j, n in best.items():
        grid[j] = n.key
    return "".join(grid)


def _fill_missing_whooshes(whooshes: list[float], bar: float) -> list[float]:
    """Interpolate a missed whoosh when the gap is 2-3 round periods."""
    if len(whooshes) < 2:
        return whooshes
    period = float(np.median(np.diff(whooshes)))
    if period <= 0:
        return whooshes
    filled: list[float] = [whooshes[0]]
    for w in whooshes[1:]:
        gap = w - filled[-1]
        n = int(round(gap / period))
        if 2 <= n <= 3:
            start = filled[-1]
            for k in range(1, n):
                filled.append(start + k * period)
        filled.append(w)
    return filled


def _drop_empty_whooshes(whooshes: list[float], notes: list[Note], bar: float) -> list[float]:
    """Drop whoosh candidates with no detected notes in their listen+play span."""
    kept = []
    for w in whooshes:
        if any(w - 0.10 <= n.t < w + 2 * bar for n in notes):
            kept.append(w)
    return kept


def _split_songs(
    whooshes: list[float],
    bar: float,
    countdowns: list[float] | None,
) -> list[list[float]]:
    """Split the whoosh sequence into songs.

    A new song starts at a whoosh that follows a long gap (> max(8 s, 4 bars)) or that
    comes 0..2 s after a 3-2-1 count-in's "1" beep.
    """
    if not whooshes:
        return []
    gap = max(8.0, 4.0 * bar)
    segments: list[list[float]] = [[whooshes[0]]]
    for w in whooshes[1:]:
        new_song = (w - segments[-1][-1]) > gap
        if not new_song and countdowns:
            new_song = any(0.0 < (w - c) <= 2.0 for c in countdowns)
        if new_song:
            segments.append([w])
        else:
            segments[-1].append(w)
    return segments


def build_rounds(
    notes: list[Note],
    whooshes: list[float],
    bar: float | None = None,
    countdowns: list[float] | None = None,
    beat_period: float | None = None,
    beat_zero: float | None = None,
) -> tuple[list[Round], float]:
    """Group notes into LISTEN+PLAY rounds. Returns (rounds, bar)."""
    if not whooshes:
        return [], float(bar or DEFAULT_BAR)
    if bar is None:
        if len(whooshes) >= 2:
            bar = float(np.median(np.diff(whooshes))) / 2.0
        else:
            bar = DEFAULT_BAR
    bar = float(bar)
    whooshes = _fill_missing_whooshes(whooshes, bar)
    whooshes = _drop_empty_whooshes(whooshes, notes, bar)
    rounds: list[Round] = []
    for song_idx, segment in enumerate(_split_songs(whooshes, bar, countdowns), 1):
        for round_idx, L0 in enumerate(segment, 1):
            play0 = L0 + bar
            if beat_period and beat_period > 0.0:
                beat = float(beat_period)
                beats = max(1, int(round(bar / beat)))
                slots = beats * BEAT_SUBDIVISIONS
                snap_zero = beat_zero if beat_zero is not None else L0 + beat
            else:
                beat = bar / 4.0
                slots = 16
                snap_zero = L0 + beat
            ln = [snap_note_to_beat(n, snap_zero, beat) for n in notes
                  if L0 - 0.05 <= n.t < L0 + bar - 0.05]
            pn = [n for n in notes if play0 - 0.05 <= n.t < play0 + bar - 0.05]
            rounds.append(
                Round(
                    listen_start=L0,
                    play_start=play0,
                    bar=bar,
                    listen_slots=_slots(ln, L0, beat, slots),
                    play_slots=_slots(pn, play0, beat, slots),
                    listen_notes=ln,
                    play_notes=pn,
                    song=song_idx,
                    index=round_idx,
                    beat=beat,
                    slots=slots,
                )
            )
    return rounds, bar


def analyze(
    audio: np.ndarray,
    sr: int = SR,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
    bar: float | None = None,
) -> Analysis:
    """Analyze a mono recording (offline). ``audio`` is float32/float64 in [-1, 1]."""
    audio = np.asarray(audio, dtype=np.float64)
    if sr != SR:
        audio = resample_poly(audio, SR, sr)
    whooshes = _detect_whooshes(audio, Path(template_dir))
    countdowns = _detect_countdown(audio, Path(template_dir))
    notes = _detect_notes(audio, Path(template_dir))
    rounds, used_bar = build_rounds(notes, whooshes, bar, countdowns=countdowns)
    return Analysis(
        notes=notes,
        whooshes=whooshes,
        rounds=rounds,
        bar=used_bar,
        countdowns=countdowns,
    )


def analyze_file(
    path: Path | str,
    template_dir: Path | str = DEFAULT_TEMPLATE_DIR,
    bar: float | None = None,
) -> Analysis:
    sr, data = wavfile.read(Path(path))
    data = np.asarray(data, dtype=np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        data = data / float(np.iinfo(data.dtype).max)
    return analyze(data, sr=sr, template_dir=template_dir, bar=bar)
