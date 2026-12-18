"""Offline tests for the audio-side rhythm detector (``maapetit.agent.rhythm_audio``)."""
from __future__ import annotations

import unittest

import numpy as np

from maapetit.agent import rhythm_audio as ra
from maapetit.agent.rhythm_dsp import ncc

TEMPLATE_DIR = ra.DEFAULT_TEMPLATE_DIR


def _template(name: str) -> np.ndarray:
    return np.load(TEMPLATE_DIR / f"{name}.npy")


class TestTemplates(unittest.TestCase):
    def test_templates_exist_and_are_normalized(self) -> None:
        for key in ra.KEYS:
            path = TEMPLATE_DIR / f"{key.lower()}.npy"
            self.assertTrue(path.exists(), path)
            data = np.load(path)
            self.assertEqual(data.ndim, 1)
            self.assertEqual(len(data), ra.TEMPLATE_LEN)
            self.assertAlmostEqual(float(np.linalg.norm(data)), 1.0, places=5)
        for name in ("whoosh", "countdown_beep"):
            self.assertEqual(len(_template(name)), int(0.35 * ra.SR))

    def test_detector_loads_templates(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        for key in ra.KEYS:
            self.assertIn(key, det.t48)
            self.assertEqual(len(det.t48[key]), ra.TEMPLATE_LEN)
            self.assertEqual(len(det.t22[key]), ra.HPSS_TEMPLATE_LEN)
        self.assertEqual(len(det.whoosh), int(0.35 * ra.SR))

    def test_reset_restores_bar(self) -> None:
        det = ra.RhythmAudioDetector(bar=2.0, hpss=False)
        det.bar = 2.8  # simulate a previous song's learned tempo
        det.reset()
        self.assertEqual(det.bar, 2.0)


class TestDsp(unittest.TestCase):
    def test_resample_length(self) -> None:
        y = ra.resample_48k_to_22k(np.zeros(ra.SR, dtype=np.float64))
        self.assertEqual(len(y), ra.SR_HPSS)

    def test_hpss_keeps_clicks_and_suppresses_sustain(self) -> None:
        sr = ra.SR_HPSS
        n = sr  # 1 s
        t = np.arange(n) / sr
        sustain = 0.3 * np.sin(2 * np.pi * 440.0 * t)
        clicks = np.zeros(n)
        click_mask = np.zeros(n, dtype=bool)
        for center in (0.2, 0.5, 0.8):
            i = int(center * sr)
            clicks[i:i + 64] = 0.8 * np.hanning(64)
            click_mask[i:i + 64] = True
        mix = sustain + clicks
        perc = ra.hpss_percussive(mix)
        # the percussive output keeps most of the click energy ...
        click_ratio = float(np.sum(perc[click_mask] ** 2) / max(np.sum(mix[click_mask] ** 2), 1e-12))
        # ... and drops most of the steady sine
        steady = ~click_mask
        steady_ratio = float(np.sum(perc[steady] ** 2) / max(np.sum(mix[steady] ** 2), 1e-12))
        self.assertGreater(click_ratio, 0.4)
        self.assertLess(steady_ratio, 0.5)

    def test_ncc_peaks_at_template_position(self) -> None:
        tpl = _template("a")
        sig = np.zeros(ra.SR * 2)
        pos = ra.SR // 2
        sig[pos:pos + len(tpl)] += tpl
        curve = ncc(sig, tpl)
        peak = int(np.argmax(curve))
        self.assertLessEqual(abs(peak - pos), 2)
        self.assertGreater(float(curve[peak]), 0.95)


def _synthetic_stream(placements: list[tuple[str, float, float]], seconds: float) -> np.ndarray:
    """Noise with templates added at (name, start time, amplitude)."""
    n = int(seconds * ra.SR)
    sig = 0.002 * np.random.default_rng(5).normal(size=n)
    for name, start, amp in placements:
        tpl = _template(name)
        i = int(round(start * ra.SR))
        sig[i:i + len(tpl)] += amp * tpl
    return sig


def _feed_all(det: ra.RhythmAudioDetector, sig: np.ndarray, t0: float) -> list[ra.Note]:
    out: list[ra.Note] = []
    for b in range(len(sig) // ra.HOP):
        out.extend(det.feed(sig[b * ra.HOP:(b + 1) * ra.HOP], t0 + b * ra.HOP / ra.SR))
    return out


class TestStreaming(unittest.TestCase):
    def test_feed_finds_whoosh_and_keys(self) -> None:
        placements = [("whoosh", 1.0, 0.6), ("a", 1.6, 0.8), ("w", 2.2, 0.8), ("d", 2.8, 0.8)]
        det = ra.RhythmAudioDetector(hpss=False)
        t0 = 100.0
        emitted = _feed_all(det, _synthetic_stream(placements, 4.5), t0)

        # The band-pass shifts the correlation peaks by a few samples.
        self.assertEqual(len(det.whooshes), 1)
        self.assertAlmostEqual(det.whooshes[0], t0 + 1.0 + ra.WHOOSH_PRE, delta=0.001)
        self.assertEqual(det.listen_start, det.whooshes[0])
        self.assertEqual([n.key for n in det.notes], ["A", "W", "D"])
        self.assertEqual(emitted, det.notes)
        for note, (name, start, _amp) in zip(det.notes, placements[1:]):
            expected = t0 + start + ra.PRE + ra.KEY_TIME_OFFSET[name.upper()]
            self.assertAlmostEqual(note.t, expected, delta=0.001)
            self.assertEqual(note.source, "raw")
            self.assertGreaterEqual(note.score, ra.RAW_ACCEPT[note.key])

    def test_feed_is_deterministic_and_reset_clears_state(self) -> None:
        placements = [("whoosh", 0.8, 0.5), ("d", 1.3, 0.7), ("a", 1.9, 0.6)]
        sig = _synthetic_stream(placements, 3.0)
        det = ra.RhythmAudioDetector(hpss=False)
        first = _feed_all(det, sig, 50.0)
        whooshes = list(det.whooshes)
        det.reset()
        self.assertEqual((det.notes, det.whooshes, det.listen_start), ([], [], None))
        second = _feed_all(det, sig, 50.0)
        self.assertEqual(second, first)
        self.assertEqual(det.whooshes, whooshes)

    def test_feed_rejects_partial_blocks(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        with self.assertRaises(ValueError):
            det.feed(np.zeros(ra.HOP - 1), 0.0)


class TestRounds(unittest.TestCase):
    def test_slot_and_round_strings(self) -> None:
        bar = 2.0
        whoosh = 1.0
        downbeat = whoosh + bar / 4.0
        notes = [
            ra.Note(downbeat, "A", 0.9),
            ra.Note(downbeat + 4 * (bar / 16.0), "W", 0.8),
            ra.Note(downbeat + 8 * (bar / 16.0), "D", 0.7),
        ]
        rounds, used = ra.build_rounds(notes, [whoosh], bar=bar)
        self.assertEqual(used, bar)
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0].listen_slots, "A...W...D.......")
        self.assertEqual(rounds[0].play_slots, "................")

    def test_play_copy_is_assigned_to_play_bar(self) -> None:
        bar = 2.0
        whoosh = 1.0
        downbeat = whoosh + bar / 4.0
        notes = [
            ra.Note(downbeat, "A", 0.9),
            ra.Note(downbeat + bar, "A", 0.9),
        ]
        rounds, _ = ra.build_rounds(notes, [whoosh], bar=bar)
        self.assertEqual(rounds[0].listen_slots, "A...............")
        self.assertEqual(rounds[0].play_slots, "A...............")

    def test_songs_reset_round_numbers(self) -> None:
        bar = 2.0
        whooshes = [1.0, 3.36, 20.0, 22.36]
        notes = [ra.Note(t, "A", 0.9) for t in whooshes]
        rounds, _ = ra.build_rounds(notes, whooshes, bar=bar)
        self.assertEqual(
            [(r.song, r.index) for r in rounds],
            [(1, 1), (1, 2), (2, 1), (2, 2)],
        )

    def test_countdown_starts_a_new_song(self) -> None:
        bar = 2.0
        whooshes = [1.0, 3.36, 5.72]
        notes = [ra.Note(t, "A", 0.9) for t in whooshes]
        rounds, _ = ra.build_rounds(notes, whooshes, bar=bar, countdowns=[5.2])
        self.assertEqual(
            [(r.song, r.index) for r in rounds],
            [(1, 1), (1, 2), (2, 1)],
        )

    def test_key_time_offset_is_applied(self) -> None:
        self.assertAlmostEqual(ra.KEY_TIME_OFFSET["A"], -0.1363)
        self.assertEqual(ra.KEY_TIME_OFFSET["W"], 0.0)
        self.assertEqual(ra.KEY_TIME_OFFSET["D"], 0.0)

    def test_snap_note_to_grid_moves_jitter_and_leaves_outside_notes(self) -> None:
        bar = 2.85
        whoosh = 1.0
        step = bar / 16.0
        downbeat = whoosh + bar / 4.0
        raw = ra.Note(downbeat + 4 * step + 0.045, "W", 0.9)
        snapped = ra.snap_note_to_grid(raw, whoosh, bar)
        self.assertAlmostEqual(snapped.t, downbeat + 4 * step, delta=1e-9)
        self.assertEqual(snapped.key, "W")

        outside = ra.Note(whoosh - 0.5, "A", 0.9)
        self.assertEqual(ra.snap_note_to_grid(outside, whoosh, bar).t, outside.t)

    def test_beat_from_countdown_covers_slow_and_fast_tempos(self) -> None:
        tpl = _template("countdown_beep")
        audio = np.zeros(int(4.0 * ra.SR))
        for t in (1.0, 1.55, 2.10):
            i = int(t * ra.SR)
            audio[i:i + len(tpl)] += tpl
        beat = ra.beat_from_countdown(audio, TEMPLATE_DIR)
        assert beat is not None
        zero, period = beat
        self.assertAlmostEqual(zero, 1.0 + ra.WHOOSH_PRE, delta=0.15)
        self.assertAlmostEqual(period, 0.55, delta=0.03)

    def test_beat_snap_and_dynamic_slots_for_shorter_bars(self) -> None:
        note = ra.Note(1.0 + 3 * 0.5 / 4.0 + 0.04, "W", 0.9)
        snapped = ra.snap_note_to_beat(note, 1.0, 0.5)
        self.assertAlmostEqual(snapped.t, 1.0 + 3 * 0.5 / 4.0, delta=1e-9)

        bar = 2.0
        whoosh = 1.0
        notes = [ra.Note(2.0, "A", 0.9), ra.Note(2.25, "D", 0.8), ra.Note(2.5, "W", 0.7)]
        rounds, _ = ra.build_rounds(
            notes, [whoosh], bar=bar, beat_period=1.0, beat_zero=2.0
        )
        self.assertEqual(rounds[0].slots, 8)
        self.assertEqual(rounds[0].beat, 1.0)
        self.assertEqual(len(rounds[0].listen_slots), 8)
        self.assertEqual(rounds[0].listen_slots, "ADW.....")


class TestSyntheticEndToEnd(unittest.TestCase):
    def test_analyze_finds_a_note_in_a_synthetic_bar(self) -> None:
        bar = 2.0
        whoosh_t = 1.0
        # the A template reference is one 16th later than the sound; place the
        # template so the corrected note time lands on the downbeat.
        t_ref = whoosh_t + bar / 4.0 - ra.KEY_TIME_OFFSET["A"]
        n = int((whoosh_t + bar * 2 + 1.0) * ra.SR)
        sig = np.zeros(n, dtype=np.float64)
        whoosh = _template("whoosh")
        # place the whoosh so its reference (start + WHOOSH_PRE) is at whoosh_t
        w0 = int((whoosh_t - ra.WHOOSH_PRE) * ra.SR)
        sig[w0:w0 + len(whoosh)] += 0.6 * whoosh
        tpl = _template("a")
        # place the A template so its reference (start + PRE) is at t_ref
        a0 = int((t_ref - ra.PRE) * ra.SR)
        sig[a0:a0 + len(tpl)] += 0.8 * tpl
        sig += 0.001 * np.random.default_rng(0).normal(size=n)

        analysis = ra.analyze(sig, sr=ra.SR, template_dir=TEMPLATE_DIR, bar=bar)
        keys = [note.key for note in analysis.notes]
        self.assertIn("A", keys)
        self.assertEqual(len(analysis.rounds), 1)
        self.assertEqual(analysis.rounds[0].listen_slots[0], "A")

    def test_key_curves_peak_at_the_sound_and_can_be_reused(self) -> None:
        sig = _synthetic_stream([("w", 1.0, 0.8)], 3.0)
        curves = ra.key_curves(sig)
        self.assertEqual(set(curves), set(ra.KEYS))
        w = curves["W"]
        # curve sample i scores a template starting at i, reported at start + PRE
        self.assertAlmostEqual(int(np.argmax(w)) / ra.SR_HPSS + ra.PRE, 1.0 + ra.PRE, delta=0.002)
        self.assertGreater(float(w.max()), 0.8)
        self.assertEqual(ra.analyze(sig, curves=curves).notes, ra.analyze(sig).notes)


if __name__ == "__main__":
    unittest.main()
