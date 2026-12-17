"""Rhythm-challenge audio runtime on the shared game audio capture.

``maapetit.agent.game_audio.GameAudioCapture`` records the game (process loopback of
the game window's process, or the default playback device when that is not
available) as 20 ms mono blocks at 48 kHz. This module feeds those blocks to
:class:`RhythmAudioDetector` and turns its detections into a beat clock and
per-round charts.

Threading model
---------------
- ``RhythmAudioRuntime`` owns one ``GameAudioCapture`` for the whole assist run.
  For each rhythm session it resets the detector and starts a feed thread whose
  cursor first replays the capture history (so the listen-bar whoosh that sounded
  just before the banner is not lost) and then follows live blocks.

Block times ``t`` are ``time.perf_counter()`` stamps from the audio engine, and the
detector derives every whoosh and note time from them. The session runs on the same
clock, so the phase clock starts at the first valid whoosh itself and
``clock_offset`` is 0; how late the session saw its first banner only goes to the
log (``banner_delay``). Audio that the capture lost (a gap or blocks the cursor
missed) is fed to the detector as silence, up to the 2 s the detector looks back, so
detections right after it still get the right times.

Tunables
--------
- ``PREROLL_SEC = 2.6``: audio replayed into the detector at ``begin_session`` so a
  whoosh that fired just before the visual banner is not lost.
- ``COUNTDOWN_WINDOW_SEC = 6.0``: audio searched for the 3-2-1 count-in. The capture
  keeps 6 s of history by default, which covers both.

Usage::

    from maapetit.agent.rhythm_audio_runtime import RhythmAudioRuntime

    rt = RhythmAudioRuntime(pid)       # loads resource/audio/rhythm templates
    if rt.start():                     # opens the game's audio (pid None: playback device)
        rt.begin_session(now)          # reset detector + replay pre-roll
        phase = rt.banner_phase(now)   # "LISTEN" / "PLAY" / None
        notes = rt.notes_for_session(listen_start, bar)
        rt.end_session()
    rt.stop()
"""
from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path
import threading
import time

import numpy as np

from maapetit.agent.game_audio import AudioBlock, AudioReader, GameAudioCapture
from maapetit.agent.rhythm_audio import (
    BEAT_SUBDIVISIONS,
    DEFAULT_BAR,
    DEFAULT_TEMPLATE_DIR,
    HOP,
    HPSS_WIN,
    SR,
    Note,
    RhythmAudioDetector,
    beat_from_countdown,
    snap_note_to_beat,
    snap_note_to_grid,
)
from maapetit.agent.rhythm_dsp import Signal

_LOG = logging.getLogger(__name__)

PREROLL_SEC = 2.6
COUNTDOWN_WINDOW_SEC = 6.0
# How long one cursor read waits, so the feed thread notices a stop within 50 ms.
_READ_TIMEOUT = 0.05
# Lost audio is replaced by silence up to the detector's longest look back, the HPSS
# review of the last HPSS_WIN (the correlation window is shorter): anything older
# never reaches a detection.
_FILL_BLOCKS = math.ceil(HPSS_WIN * SR / HOP)
_SILENCE = np.zeros(HOP, dtype=np.float64)
_SILENCE.setflags(write=False)
# The synthetic banner keeps running on the beat clock when whoosh detection drops
# out (music masking); only a long stretch without any detected note ends it. The
# in-song gap between the last note of one LISTEN bar and the first note of the
# next can reach ~2.1 bars, so leave a full bar of headroom.
PHASE_END_SILENCE_BARS = 3.0
# Whooshes mark LISTEN starts two bars apart. Adjacent valid whooshes in this range
# give the real song tempo (the 3-2-1 count-in is only a two-gap estimate).
WHOOSH_TEMPO_MIN_GAP = 3.0
WHOOSH_TEMPO_MAX_GAP = 6.5
# A valid whoosh re-anchors the session phase only if it lands this close to the
# LISTEN start predicted by the running beat clock; this rejects cue-shaped noise.
PHASE_ANCHOR_TOL = 0.3
# Tempo fitting: each newly validated whoosh blends its implied beat into the running
# estimate with a weight that starts at 0.3 and falls to 0.01 by the last bar.
# The song length is ~17 rounds x 2 bars = 34 bars; the cubic ease keeps early cues
# decisive (correcting a biased 3-2-1 count-in) and late cues to noise damping.
TEMPO_WEIGHT_START = 0.3
TEMPO_WEIGHT_MIN = 0.01
TEMPO_WEIGHT_DECAY_BARS = 34.0


def _join(blocks: list[AudioBlock]) -> tuple[float, Signal]:
    """Samples of ``blocks`` on one timeline, with silence where audio is missing.

    Returns the time of the first sample and the samples. ``position`` advances by the
    missing time across a gap, so the result spans the same time as the blocks.
    """
    first = blocks[0]
    out = np.zeros(blocks[-1].position + HOP - first.position, dtype=np.float64)
    for block in blocks:
        at = block.position - first.position
        out[at:at + HOP] = block.samples
    return first.t, out


class RhythmAudioRuntime:
    """Game audio capture + streaming detector, scoped to one resident-assist run.

    ``process_id`` is the game process (``None`` records the default playback device);
    ``capture`` replaces the capture the runtime would create, for tests.
    """

    def __init__(self, process_id: int | None = None, *, template_dir: Path | str | None = None,
                 bar: float = DEFAULT_BAR, capture: GameAudioCapture | None = None) -> None:
        self.capture = capture if capture is not None else GameAudioCapture(process_id)
        self.detector = RhythmAudioDetector(template_dir=template_dir or DEFAULT_TEMPLATE_DIR, bar=bar)
        self.bar = float(bar)
        self._feed_thread: threading.Thread | None = None
        # The session's cursor; closing it ends that session's feed thread.
        self._reader: AudioReader | None = None
        # Position the next fed block should start at, to find lost audio.
        self._next_position: int | None = None
        self._active = False
        self._anchor_whoosh: float | None = None
        self._anchor_round = 0
        self.beat_period: float | None = None
        self.beat_zero: float | None = None
        self._beats_per_bar: int | None = None
        self._tempo_last_whoosh: float | None = None
        self._tempo_intervals = 0
        self.initial_ts: float | None = None
        self._clock_offset: float | None = None
        self._phase_origin: float | None = None
        self._banner_delay: float | None = None

    # ---------------------------------------------------------------- public
    @property
    def error(self) -> str | None:
        return self.capture.error

    @property
    def clock_offset(self) -> float | None:
        """Session clock minus audio clock: 0.0 once ``banner_phase`` has started the
        phase clock (both are ``time.perf_counter()``), ``None`` before."""
        return self._clock_offset

    @property
    def banner_delay(self) -> float | None:
        """How long after the first valid whoosh the session's first banner frame came
        (``initial_ts`` minus the whoosh), for logs; ``None`` until ``banner_phase`` has
        started the phase clock, or without ``initial_ts``."""
        return self._banner_delay

    @property
    def bar_period(self) -> float | None:
        """Canonical bar duration from the whoosh-fitted beat clock, if known."""
        return self._beat_bar()

    @property
    def available(self) -> bool:
        return self.capture.running

    def start(self, stopped: Callable[[], bool] = lambda: False) -> bool:
        """Open the game audio; ``stopped`` is polled while it opens (see ``GameAudioCapture``)."""
        return self.capture.start(stopped=stopped)

    def stop(self) -> None:
        self.end_session()
        self.capture.stop()

    def begin_session(self, initial_ts: float | None = None) -> bool:
        """Reset the detector and start feeding it; ``False`` if capture is unavailable.

        ``initial_ts`` is the session-clock time of the first banner frame. It only
        measures ``banner_delay``: the phase clock starts at the first valid whoosh.
        """
        if not self.available:
            return False
        self.end_session()
        self.detector.reset()
        self._anchor_whoosh = None
        self._anchor_round = 0
        self.beat_period = None
        self.beat_zero = None
        self._beats_per_bar = None
        self._tempo_last_whoosh = None
        self._tempo_intervals = 0
        self.initial_ts = initial_ts
        self._clock_offset = None
        self._phase_origin = None
        self._banner_delay = None
        now = time.perf_counter()  # the capture's clock
        count_blocks = self.capture.blocks_since(now - COUNTDOWN_WINDOW_SEC)
        if count_blocks:
            count_t, count_audio = _join(count_blocks)
            found = beat_from_countdown(count_audio, self.detector.template_dir)
            if found is not None:
                self.beat_zero = count_t + found[0]
                self.beat_period = found[1]
        self._active = True
        self._next_position = None
        self._reader = self.capture.reader(since=now - PREROLL_SEC)
        self._feed_thread = threading.Thread(
            target=self._feed_loop,
            args=(self._reader,),
            name="rhythm-feed",
            daemon=True,
        )
        self._feed_thread.start()
        return True

    def end_session(self) -> None:
        if not self._active:
            return
        self._active = False
        if self._reader is not None:
            self._reader.close()  # ends the feed thread and wakes it at once
            self._reader = None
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
        bar = (self._beat_bar() or float(self.detector.bar)) if bar is None else float(bar)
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
        self._refresh_beat(bar, start=start)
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
        """Notes for the LISTEN bar the session saw start at ``start`` (session clock).

        ``start`` is when the session noticed the bar (the banner frame in round 1, a
        phase poll later), a little after it began, so the window starts at the phase
        clock's LISTEN start nearest to it and a note on the first beat stays in the
        chart. The window uses the bar derived from whoosh spacing rather than the
        synthetic bar passed by the session; ``_refresh_beat`` anchors the grid to the
        whoosh nearest the window start.
        """
        if self._clock_offset is None:
            return []
        valid = self._valid_whooshes(bar)
        audio_bar = self._update_tempo(valid)
        if audio_bar is None:
            audio_bar = self._beat_bar() or (
                float(self.detector.bar) if self.detector.bar else bar
            )
        start_audio = self._listen_start(start - self._clock_offset, audio_bar)
        return self.notes_for_window(start_audio, audio_bar)

    def _listen_start(self, t: float, bar: float) -> float:
        """The phase clock's LISTEN start nearest to ``t`` (``t`` itself before it runs)."""
        origin = self._phase_origin
        if origin is None or bar <= 0.0:
            return t
        return origin + 2.0 * bar * round((t - origin) / (2.0 * bar))

    def notes_for_whoosh(self, whoosh: float, bar: float | None = None) -> list[Note]:
        """Notes belonging to ``whoosh``'s LISTEN bar, snapped to the beat grid.

        With a 3-2-1 beat clock, notes snap to the global beat subdivisions; without
        one, the round's 4/4 bar grid is the fallback. ``bar`` should be the visually
        measured LISTEN duration for the current round.
        """
        if bar is None:
            hint = self._beat_bar() or float(self.detector.bar)
            audio_bar = self._update_tempo(self._valid_whooshes(hint))
            bar = audio_bar or hint
        else:
            bar = float(bar)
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

    def _beat_bar(self) -> float | None:
        """Bar duration implied by the current beat clock, if one exists."""
        if self.beat_period is not None:
            return self.beat_period * (self._beats_per_bar or 4)
        return None

    @staticmethod
    def _tempo_weight(bars_elapsed: float) -> float:
        """Weight of a new whoosh observation at ``bars_elapsed`` bars into the song.

        0.3 at the start, easing (1 - s^3) down to 0.01 at ~34 bars (17 rounds).
        """
        s = min(1.0, max(0.0, bars_elapsed / TEMPO_WEIGHT_DECAY_BARS))
        return TEMPO_WEIGHT_MIN + (TEMPO_WEIGHT_START - TEMPO_WEIGHT_MIN) * (1.0 - s ** 3)

    def _update_tempo(self, valid: list[float]) -> float | None:
        """Blend each newly recognized whoosh into the running beat period.

        Whooshes sound every two bars. A new valid whoosh gives a beat observation
        from its distance to the previous valid whoosh; if cues were missed, the
        distance is divided by the inferred number of two-bar intervals. The
        observation is blended in with a decaying weight (see ``_tempo_weight``):
        early whooshes correct the biased 3-2-1 count-in quickly, late whooshes only
        damp noise instead of jumping the tempo. Each whoosh is applied once.
        """
        if not valid:
            return self._beat_bar()
        if self._tempo_last_whoosh is None:
            self._tempo_last_whoosh = valid[0]
        last = self._tempo_last_whoosh
        first_new = next((i for i, w in enumerate(valid) if w > last + 1e-6), None)
        if first_new is None:
            return self._beat_bar()
        for i in range(first_new, len(valid)):
            w = valid[i]
            prev_w = valid[i - 1] if i > 0 else last
            gap = w - prev_w
            if gap < WHOOSH_TEMPO_MIN_GAP:
                self._tempo_last_whoosh = w
                continue
            bar_hint = self._beat_bar() or (
                float(self.detector.bar) if self.detector.bar else None
            )
            n = (
                max(1, int(round(gap / (2.0 * bar_hint))))
                if bar_hint and bar_hint > 0.0
                else 1
            )
            if n > 8 or gap > WHOOSH_TEMPO_MAX_GAP * n:
                self._tempo_last_whoosh = w
                continue
            two_bar = gap / n
            if self._beats_per_bar is None:
                if self.beat_period is not None and self.beat_period > 0.0:
                    beats = int(round((two_bar / 2.0) / self.beat_period))
                    self._beats_per_bar = max(1, min(8, beats))
                else:
                    # The game's charts are 4-beat bars (4/4 and 4/2); the fallback
                    # 16-slot grid already assumes the same.
                    self._beats_per_bar = 4
            self._tempo_intervals += n
            bars = 2.0 * self._tempo_intervals
            obs_beat = two_bar / (2.0 * self._beats_per_bar)
            if self.beat_period is None or self.beat_period <= 0.0:
                self.beat_period = obs_beat
            else:
                weight = self._tempo_weight(bars)
                self.beat_period += weight * (obs_beat - self.beat_period)
            self._tempo_last_whoosh = w
        return self._beat_bar()

    def _refresh_beat(self, bar: float, start: float | None = None) -> None:
        """Update tempo from whooshes and anchor the grid to the nearest whoosh.

        ``beat_zero`` is the valid whoosh closest to ``start`` (the LISTEN window
        start), so a missed current whoosh falls back to the previous grid line
        instead of an unrelated/newer cue. Tempo comes from whoosh spacing, never
        from the synthetic session bar.
        """
        valid = self._valid_whooshes(bar)
        self._update_tempo(valid)
        if self.beat_period is None or not valid:
            return
        if start is not None:
            self.beat_zero = min(valid, key=lambda w: abs(w - start))
        else:
            self.beat_zero = valid[-1]

    def banner_phase(self, now: float) -> str | None:
        """Synthetic banner phase for the audio-only session: "LISTEN", "PLAY" or None.

        The phase clock starts at the first valid whoosh, the LISTEN start it marks:
        the session shares the audio clock, and the banner frame (``initial_ts``)
        only came later by the time the resident loop took to see it. The tempo is
        then re-derived from whoosh spacing, and every valid whoosh within
        ``PHASE_ANCHOR_TOL`` of the predicted LISTEN start re-anchors the phase (a
        cue-shaped false positive farther away is ignored). Missing whooshes only
        free-run between anchors; only a long gap in detected notes
        (celebration/lobby) ends the session.
        """
        hint = self._beat_bar() or (
            float(self.detector.bar) if self.detector.bar else DEFAULT_BAR
        )
        valid = self._valid_whooshes(hint)
        bar = self._update_tempo(valid)
        if bar is None:
            bar = float(self.detector.bar) if self.detector.bar else DEFAULT_BAR
        if self._clock_offset is None:
            if not valid:
                return None
            # Timing the phase from the banner frame would add its detection delay
            # (50-150 ms, different every session) to every press.
            self._clock_offset = 0.0
            self._phase_origin = valid[0]
            if self.initial_ts is not None:
                self._banner_delay = self.initial_ts - valid[0]
        offset = self._clock_offset
        base = self._phase_origin if self._phase_origin is not None else now
        if valid:
            anchor = valid[-1] + offset
            k = int(round((anchor - base) / (2.0 * bar)))
            predicted = base + 2.0 * k * bar
            if abs(anchor - predicted) <= PHASE_ANCHOR_TOL:
                self._phase_origin = anchor
                base = anchor
        if now < base - 0.05:
            return None
        index = int((now - base) // bar)
        phase = "LISTEN" if index % 2 == 0 else "PLAY"

        last_note = max((note.t for note in self.detector.notes), default=None)
        if last_note is not None:
            audio_now = now - offset
            if audio_now > last_note + PHASE_END_SILENCE_BARS * bar + 0.1:
                return None
        return phase

    # --------------------------------------------------------------- feeder
    def _feed_loop(self, reader: AudioReader) -> None:
        try:
            # Ends when the capture fails too; the session then runs out on its
            # silence timeout and the next one falls back to vision.
            while not reader.closed and self.capture.running:
                for block in reader.read(timeout=_READ_TIMEOUT):
                    if reader.closed:
                        return
                    self._feed(block)
        except Exception:
            # The session falls back to its silence timeout without new notes.
            _LOG.exception("rhythm audio feed stopped")
        finally:
            reader.close()

    def _feed(self, block: AudioBlock) -> None:
        """Feed one block, after silence for audio lost just before it."""
        if self._next_position is not None:
            lost = min((block.position - self._next_position) // HOP, _FILL_BLOCKS)
            for k in range(lost, 0, -1):
                self.detector.feed(_SILENCE, block.t - k * HOP / SR)
        self.detector.feed(block.samples, block.t)
        self._next_position = block.position + HOP
