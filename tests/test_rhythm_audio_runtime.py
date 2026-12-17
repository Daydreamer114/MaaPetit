"""Offline tests for the rhythm audio runtime on a fake game audio capture (no audio device)."""
from __future__ import annotations

from collections.abc import Callable
import threading
import time
import unittest
from unittest import mock

import numpy as np

from maapetit.agent import rhythm_audio_runtime as rar
from maapetit.agent.game_audio import AudioBlock, GameAudioCapture
from maapetit.agent.rhythm_audio import HOP, HPSS_WIN, SR, WINDOW_LEN, Note

BLOCK_SEC = HOP / SR


class _FakeReader:
    def __init__(self, capture: _FakeCapture, start: int) -> None:
        self._capture = capture
        self._next = start
        self.closed = False

    def read(self, timeout: float = 0.05) -> list[AudioBlock]:
        with self._capture.cond:
            if not self.closed and self._next >= len(self._capture.blocks):
                self._capture.cond.wait(timeout)
            if self.closed:
                return []
            blocks = self._capture.blocks[self._next:]
            self._next += len(blocks)
            return blocks

    def close(self) -> None:
        with self._capture.cond:
            self.closed = True
            self._capture.cond.notify_all()


class _FakeCapture:
    """The public surface of ``GameAudioCapture`` the runtime uses, fed by the test."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.blocks: list[AudioBlock] = []
        self.readers: list[_FakeReader] = []
        self.running = False
        self.error: str | None = None
        self.stopped: Callable[[], bool] | None = None
        self.stops = 0

    def start(self, timeout: float = 4.0, *, stopped: Callable[[], bool] = lambda: False) -> bool:
        self.stopped = stopped
        self.running = True
        return True

    def stop(self) -> None:
        self.stops += 1
        self.running = False

    def push(self, t: float, position: int | None = None,
             samples: np.ndarray | None = None) -> AudioBlock:
        with self.cond:
            if position is None:
                position = self.blocks[-1].position + HOP if self.blocks else 0
            data = np.zeros(HOP) if samples is None else np.array(samples, dtype=np.float64)
            data.setflags(write=False)  # the real capture hands out read-only arrays
            block = AudioBlock(len(self.blocks), t, position, data, False)
            self.blocks.append(block)
            self.cond.notify_all()
            return block

    def blocks_since(self, t_min: float) -> list[AudioBlock]:
        with self.cond:
            return [block for block in self.blocks if block.t >= t_min]

    def reader(self, since: float | None = None) -> _FakeReader:
        with self.cond:
            start = len(self.blocks)
            if since is not None:
                start = next((b.index for b in self.blocks if b.t >= since), start)
            reader = _FakeReader(self, start)
            self.readers.append(reader)
            return reader


class _RecordingDetector:
    template_dir = rar.DEFAULT_TEMPLATE_DIR

    def __init__(self) -> None:
        self.fed: list[tuple[float, bool]] = []

    def feed(self, chunk: np.ndarray, t: float) -> list[Note]:
        self.fed.append((t, not np.any(chunk)))
        return []

    def reset(self) -> None:
        pass


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while not condition():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.005)
    return True


def _started_runtime(**kwargs: object) -> tuple[rar.RhythmAudioRuntime, _FakeCapture]:
    capture = _FakeCapture()
    rt = rar.RhythmAudioRuntime(capture=capture, **kwargs)  # type: ignore[arg-type]
    rt.start()
    return rt, capture


class TestRuntimeCapture(unittest.TestCase):
    def test_creates_a_capture_for_the_game_process(self) -> None:
        rt = rar.RhythmAudioRuntime(4321)
        self.assertIsInstance(rt.capture, GameAudioCapture)
        self.assertEqual(rt.capture.process_id, 4321)
        self.assertFalse(rt.available)
        self.assertFalse(rt.begin_session(1.0))

    def test_start_and_stop_drive_the_capture(self) -> None:
        capture = _FakeCapture()
        rt = rar.RhythmAudioRuntime(capture=capture)  # type: ignore[arg-type]
        stopped = mock.Mock(return_value=False)
        self.assertTrue(rt.start(stopped))
        self.assertIs(capture.stopped, stopped)
        self.assertTrue(rt.available)
        capture.error = "device removed"
        self.assertEqual(rt.error, "device removed")
        rt.stop()
        self.assertEqual(capture.stops, 1)
        self.assertFalse(rt.available)


class TestRuntimeSession(unittest.TestCase):
    def test_session_replays_preroll_and_follows_live_blocks(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        # Captured before the session: only the last PREROLL_SEC is replayed.
        for i in range(20):
            capture.push(now - rar.PREROLL_SEC - 1.0 + i * BLOCK_SEC)
        replayed = 10
        for i in range(replayed):
            capture.push(now - 1.0 + i * BLOCK_SEC)
        try:
            self.assertTrue(rt.begin_session(5.0))
            self.assertEqual(rt.initial_ts, 5.0)
            for i in range(5):  # captured during the session
                capture.push(now + i * BLOCK_SEC)
            expected = (replayed + 5) * HOP
            self.assertTrue(_wait_for(lambda: rt.detector._signal.total >= expected))
            time.sleep(0.05)
            self.assertEqual(rt.detector._signal.total, expected)
        finally:
            rt.end_session()
        self.assertIsNone(rt._feed_thread)
        self.assertTrue(capture.readers[0].closed)

    def test_end_session_wakes_a_waiting_feed_thread(self) -> None:
        rt, capture = _started_runtime()
        with mock.patch.object(rar, "_READ_TIMEOUT", 30.0):
            self.assertTrue(rt.begin_session())
            thread = rt._feed_thread
            assert thread is not None
            time.sleep(0.05)  # let it block in read()
            started = time.perf_counter()
            rt.end_session()
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertFalse(thread.is_alive())

    def test_feed_thread_ends_when_the_capture_stops(self) -> None:
        rt, capture = _started_runtime()
        self.assertTrue(rt.begin_session())
        thread = rt._feed_thread
        assert thread is not None
        capture.running = False  # the device was removed
        self.assertTrue(_wait_for(lambda: not thread.is_alive(), timeout=2.0))
        self.assertTrue(capture.readers[0].closed)
        self.assertFalse(rt.begin_session())  # the next session runs on vision
        rt.end_session()

    def test_a_new_session_does_not_revive_the_old_feed_thread(self) -> None:
        rt, capture = _started_runtime()
        self.assertTrue(rt.begin_session())
        first = rt._feed_thread
        self.assertTrue(rt.begin_session())
        assert first is not None
        self.assertFalse(first.is_alive())
        self.assertTrue(capture.readers[0].closed)
        self.assertFalse(capture.readers[1].closed)
        rt.end_session()

    def test_a_new_session_restarts_the_phase_clock(self) -> None:
        rt, _capture = _started_runtime()
        rt.initial_ts = 10.13
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertIsNotNone(rt.banner_delay)
        try:
            self.assertTrue(rt.begin_session(20.0))
            self.assertIsNone(rt.clock_offset)
            self.assertIsNone(rt.banner_delay)
            self.assertIsNone(rt.banner_phase(20.1))  # no whoosh in this session yet
        finally:
            rt.end_session()

    def test_countdown_is_searched_on_one_timeline(self) -> None:
        rt, capture = _started_runtime()
        now = time.perf_counter()
        capture.push(now - 9.0)  # outside the countdown window
        first = capture.push(now - 2.0, position=100 * HOP, samples=np.full(HOP, 0.25))
        capture.push(now - 2.0 + BLOCK_SEC, samples=np.full(HOP, 0.5))
        # 30 ms of audio lost before the last block
        capture.push(now - 2.0 + 3 * BLOCK_SEC + 0.03, position=103 * HOP + 1440,
                     samples=np.full(HOP, 0.75))
        seen: list[np.ndarray] = []

        def fake_countdown(audio: np.ndarray, _template_dir: object) -> tuple[float, float]:
            seen.append(audio)
            return 0.5, 0.6

        with mock.patch.object(rar, "beat_from_countdown", fake_countdown):
            self.assertTrue(rt.begin_session())
        rt.end_session()
        audio = seen[0]
        self.assertEqual(len(audio), 4 * HOP + 1440)
        np.testing.assert_array_equal(audio[:HOP], 0.25)
        np.testing.assert_array_equal(audio[HOP:2 * HOP], 0.5)
        np.testing.assert_array_equal(audio[2 * HOP:3 * HOP + 1440], 0.0)
        np.testing.assert_array_equal(audio[3 * HOP + 1440:], 0.75)
        self.assertEqual(rt.beat_zero, first.t + 0.5)
        self.assertEqual(rt.beat_period, 0.6)


class TestRuntimeLostAudio(unittest.TestCase):
    def _feed(self, *blocks: tuple[float, int]) -> list[tuple[float, bool]]:
        rt = rar.RhythmAudioRuntime(capture=_FakeCapture())  # type: ignore[arg-type]
        detector = _RecordingDetector()
        rt.detector = detector  # type: ignore[assignment]
        for index, (t, position) in enumerate(blocks):
            data = np.ones(HOP)
            data.setflags(write=False)
            rt._feed(AudioBlock(index, t, position, data, index > 0))
        return detector.fed

    def test_continuous_blocks_are_fed_as_they_are(self) -> None:
        fed = self._feed((1.0, 0), (1.02, HOP), (1.04, 2 * HOP))
        self.assertEqual(fed, [(1.0, False), (1.02, False), (1.04, False)])

    def test_lost_audio_is_fed_as_silence_before_the_next_block(self) -> None:
        # 3 blocks and 300 samples lost: the silence ends where the new block starts.
        fed = self._feed((1.0, 0), (1.0 + 4 * BLOCK_SEC + 300 / SR, 4 * HOP + 300))
        t = 1.0 + 4 * BLOCK_SEC + 300 / SR
        self.assertEqual(len(fed), 5)
        self.assertEqual([silent for _, silent in fed], [False, True, True, True, False])
        for (got, _), want in zip(fed[1:], [t - 3 * BLOCK_SEC, t - 2 * BLOCK_SEC, t - BLOCK_SEC, t]):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_silence_for_long_losses_stops_at_the_detector_look_back(self) -> None:
        fed = self._feed((1.0, 0), (31.0, 30 * SR))
        silent = [t for t, quiet in fed if quiet]
        self.assertEqual(len(silent), rar._FILL_BLOCKS)
        self.assertGreaterEqual(rar._FILL_BLOCKS * HOP, WINDOW_LEN)
        self.assertGreaterEqual(rar._FILL_BLOCKS * HOP, HPSS_WIN * SR)
        self.assertLess((rar._FILL_BLOCKS - 1) * HOP, HPSS_WIN * SR)
        self.assertAlmostEqual(silent[0], 31.0 - rar._FILL_BLOCKS * BLOCK_SEC, delta=1e-9)
        self.assertEqual(fed[-1], (31.0, False))

    def test_a_new_session_does_not_fill_from_the_last_one(self) -> None:
        rt, capture = _started_runtime()
        detector = _RecordingDetector()
        rt.detector = detector  # type: ignore[assignment]
        now = time.perf_counter()
        with mock.patch.object(rar, "beat_from_countdown", return_value=None):
            self.assertTrue(rt.begin_session())
            # Live in the first session, too old for the next pre-roll.
            capture.push(now - 4.0, samples=np.ones(HOP))
            self.assertTrue(_wait_for(lambda: len(detector.fed) == 1))
            rt.end_session()
            capture.push(now - 0.5, position=500 * HOP, samples=np.ones(HOP))
            self.assertTrue(rt.begin_session())
            self.assertTrue(_wait_for(lambda: len(detector.fed) >= 2))
            time.sleep(0.05)
            rt.end_session()
        self.assertEqual(detector.fed, [(now - 4.0, False), (now - 0.5, False)])


class TestRuntimeRoundNotes(unittest.TestCase):
    def test_round_notes_uses_explicit_bar(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.detector.notes = [Note(10.0, "A", 0.9), Note(12.5, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=3.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A", "W"])

        _, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual([n.key for n in notes], ["A"])

    def test_round_notes_extrapolates_missing_whoosh(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.detector.notes = [Note(10.4, "A", 0.9), Note(18.4, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A"])

        # Round 3's whoosh was masked; extrapolate 2 rounds from the anchor.
        whoosh, notes = rt.round_notes(18.0, round_index=3, bar=2.0)
        self.assertAlmostEqual(whoosh, 18.0, delta=1e-6)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_notes_for_whoosh_snaps_and_deduplicates_by_slot(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        whoosh = 10.0
        downbeat = whoosh + 2.0 / 4.0
        step = 2.0 / 16.0
        rt.detector.notes = [
            Note(downbeat + 2 * step + 0.040, "W", 0.80),
            Note(downbeat + 2 * step - 0.030, "A", 0.90),
            Note(downbeat + 4 * step, "D", 0.70),
        ]

        notes = rt.notes_for_whoosh(whoosh, bar=2.0)

        self.assertEqual([n.key for n in notes], ["A", "D"])
        self.assertAlmostEqual(notes[0].t, downbeat + 2 * step, delta=1e-9)
        self.assertAlmostEqual(notes[1].t, downbeat + 4 * step, delta=1e-9)

    def test_beat_clock_reanchors_to_whoosh_spacing(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.8)
        rt.beat_period = 0.72  # slightly wrong count-in estimate
        rt.beat_zero = 0.0
        rt._beats_per_bar = 4
        rt.detector.whooshes = [10.0, 15.6]
        rt.detector.bar = 2.8
        rt.detector.notes = [
            Note(10.5, "D", 0.9),
            Note(15.6 + 2 * 0.7, "A", 0.9),
        ]

        notes = rt.notes_for_whoosh(15.6, bar=2.8)

        weight = rar.RhythmAudioRuntime._tempo_weight(2.0)
        expected_beat = 0.72 + weight * (0.7 - 0.72)
        self.assertAlmostEqual(rt.beat_period, expected_beat, delta=1e-9)
        self.assertEqual(rt.beat_zero, 15.6)
        self.assertEqual([n.key for n in notes], ["A"])
        step = expected_beat / 4.0
        index = round(1.4 / step)
        self.assertAlmostEqual(notes[0].t, 15.6 + index * step, delta=1e-9)

    def test_tempo_weight_curve_starts_0_3_and_falls_to_0_01(self) -> None:
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(0.0), 0.3, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(17.0), 0.26375, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(34.0), 0.01, delta=1e-9)
        self.assertAlmostEqual(rar.RhythmAudioRuntime._tempo_weight(100.0), 0.01, delta=1e-9)
        weights = [rar.RhythmAudioRuntime._tempo_weight(float(b)) for b in range(0, 35, 2)]
        self.assertTrue(all(a >= b for a, b in zip(weights, weights[1:])))

    def test_weighted_tempo_blends_each_new_whoosh_once(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        rt.beat_period = 0.72
        rt._beats_per_bar = 4

        rt._update_tempo([10.0])
        self.assertAlmostEqual(rt.beat_period, 0.72, delta=1e-9)

        rt._update_tempo([10.0, 15.6])
        weight2 = rar.RhythmAudioRuntime._tempo_weight(2.0)
        beat1 = 0.72 + weight2 * (0.7 - 0.72)
        self.assertAlmostEqual(rt.beat_period, beat1, delta=1e-9)

        # Re-processing the same whooshes must not change the tempo again.
        rt._update_tempo([10.0, 15.6])
        self.assertAlmostEqual(rt.beat_period, beat1, delta=1e-9)

        rt._update_tempo([10.0, 15.6, 21.28])
        weight4 = rar.RhythmAudioRuntime._tempo_weight(4.0)
        beat2 = beat1 + weight4 * (5.68 / 8.0 - beat1)
        self.assertAlmostEqual(rt.beat_period, beat2, delta=1e-9)

    def test_weighted_tempo_infers_missed_whoosh_intervals(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        rt.beat_period = 0.70
        rt._beats_per_bar = 4

        rt._update_tempo([10.0, 21.3])  # two 2-bar intervals (one cue missed)

        weight = rar.RhythmAudioRuntime._tempo_weight(4.0)
        expected = 0.70 + weight * (11.3 / (2 * 2 * 4) - 0.70)
        self.assertAlmostEqual(rt.beat_period, expected, delta=1e-9)
        self.assertEqual(rt._tempo_intervals, 2)

    def test_phase_reanchors_to_whoosh_and_corrects_tempo(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.49  # count-in bar 1.96s, slightly fast
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        rt.detector.whooshes.append(14.0)
        rt.detector.notes.append(Note(14.5, "D", 0.9))
        self.assertEqual(rt.banner_phase(14.8), "LISTEN")
        weight = rar.RhythmAudioRuntime._tempo_weight(2.0)
        self.assertAlmostEqual(rt.beat_period, 0.49 + weight * (0.5 - 0.49), delta=1e-9)
        self.assertAlmostEqual(rt._phase_origin, 14.0, delta=1e-9)
        # Without the re-anchor the old 1.96s bar would already be in PLAY here.
        self.assertEqual(rt.banner_phase(15.9), "LISTEN")
        self.assertEqual(rt.banner_phase(16.1), "PLAY")

    def test_phase_ignores_whoosh_outside_anchor_tolerance(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        rt.detector.whooshes.append(12.5)  # 1.5 s from predicted 14.0 LISTEN
        rt.detector.notes.append(Note(12.7, "D", 0.9))
        self.assertEqual(rt.banner_phase(13.0), "PLAY")
        self.assertAlmostEqual(rt._phase_origin, 10.0, delta=1e-9)

    def test_notes_for_session_uses_whoosh_bar_and_nearest_anchor(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.181)
        rt.beat_period = 0.704
        rt._clock_offset = 0.0
        rt.detector.whooshes = [10.0, 15.64, 21.28]
        rt.detector.notes = [
            Note(10.5, "A", 0.9),
            Note(15.7, "W", 0.9),
            Note(21.3, "D", 0.9),
        ]
        captured: dict[str, float] = {}
        original = rt.notes_for_window

        def spy(start: float, bar: float):
            captured["start"] = start
            captured["bar"] = bar
            return original(start, bar)

        rt.notes_for_window = spy  # type: ignore[method-assign]
        notes = rt.notes_for_session(15.6, 2.80)

        self.assertAlmostEqual(captured["bar"], rt.beat_period * 4.0, delta=1e-9)
        self.assertGreater(rt.beat_period, 0.704)
        self.assertLess(rt.beat_period, 0.706)
        self.assertEqual(rt.beat_zero, 15.64)
        self.assertEqual(rt._beats_per_bar, 4)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_notes_for_session_waits_for_clock_offset(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.notes_for_session(10.0, 2.0), [])

    def test_banner_phase_drives_phases_without_screen_capture(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.bar = 2.0
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        # No valid whoosh for the rest of the song, but the beat clock keeps running.
        self.assertEqual(rt.banner_phase(14.2), "LISTEN")
        self.assertIsNone(rt.banner_phase(16.7))

    def test_banner_phase_waits_for_the_first_valid_whoosh(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        self.assertIsNone(rt.banner_phase(10.0))
        rt.detector.whooshes = [10.0]  # no note in its LISTEN bar yet: not valid
        self.assertIsNone(rt.banner_phase(10.2))
        self.assertIsNone(rt.clock_offset)
        rt.detector.notes = [Note(10.5, "A", 0.9)]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertEqual(rt.clock_offset, 0.0)
        self.assertEqual(rt._phase_origin, 10.0)
        self.assertIsNone(rt.banner_delay)  # no banner frame time was given

    def test_phase_starts_at_the_whoosh_not_the_banner_frame(self) -> None:
        # The resident loop saw the banner 130 ms after the whoosh. Timing the phase
        # from that frame would make every press of the session 130 ms late.
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.13
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.6), "LISTEN")
        self.assertEqual(rt.clock_offset, 0.0)
        self.assertAlmostEqual(rt.banner_delay, 0.13, delta=1e-9)
        self.assertEqual(rt.banner_phase(11.99), "LISTEN")
        self.assertEqual(rt.banner_phase(12.01), "PLAY")

    def test_session_chart_window_starts_at_the_listen_start(self) -> None:
        # The session notices each LISTEN bar a little late (round 1 at the banner
        # frame, later rounds at a phase poll); a note on the first beat must stay in
        # the chart all the same.
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.13
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]  # the round-2 whoosh at 14.0 is missed
        rt.detector.notes = [
            Note(10.01, "W", 0.9),
            Note(11.5, "A", 0.9),
            Note(14.01, "D", 0.9),
        ]
        self.assertEqual(rt.banner_phase(10.6), "LISTEN")

        first = rt.notes_for_session(10.13, 2.0)
        self.assertEqual([n.key for n in first], ["W", "A"])
        self.assertAlmostEqual(first[0].t, 10.0, delta=1e-9)

        second = rt.notes_for_session(14.012, 2.0)
        self.assertEqual([n.key for n in second], ["D"])
        self.assertAlmostEqual(second[0].t, 14.0, delta=1e-9)

    def test_banner_phase_survives_missed_whooshes(self) -> None:
        rt = rar.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]  # later cues are buried by the music
        rt.detector.bar = 2.0
        rt.detector.notes = [Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_phase(10.0), "LISTEN")
        self.assertEqual(rt.banner_phase(12.0), "PLAY")
        rt.detector.notes.append(Note(14.6, "D", 0.9))
        self.assertEqual(rt.banner_phase(14.2), "LISTEN")
        self.assertEqual(rt.banner_phase(16.0), "PLAY")


if __name__ == "__main__":
    unittest.main()
