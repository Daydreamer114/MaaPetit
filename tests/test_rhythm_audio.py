"""Offline tests for the audio-side rhythm detector (`agent/rhythm_audio.py`)."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import rhythm_audio as ra  # noqa: E402

TEMPLATE_DIR = ra.DEFAULT_TEMPLATE_DIR


class TestTemplates(unittest.TestCase):
    def test_templates_exist_and_are_normalized(self) -> None:
        for key in ra.KEYS:
            path = TEMPLATE_DIR / f"{key.lower()}.npy"
            self.assertTrue(path.exists(), path)
            data = np.load(path)
            self.assertEqual(data.ndim, 1)
            self.assertEqual(len(data), ra.TEMPLATE_LEN)
            self.assertAlmostEqual(float(np.linalg.norm(data)), 1.0, places=5)
        whoosh = np.load(TEMPLATE_DIR / "whoosh.npy")
        self.assertEqual(len(whoosh), int(0.35 * ra.SR))

    def test_detector_loads_templates(self) -> None:
        det = ra.RhythmAudioDetector(hpss=False)
        for key in ra.KEYS:
            self.assertIn(key, det.t48)
            self.assertEqual(len(det.t48[key]), ra.TEMPLATE_LEN)
        self.assertEqual(len(det.whoosh), int(0.35 * ra.SR))

    def test_reset_restores_bar(self) -> None:
        det = ra.RhythmAudioDetector(bar=2.0, hpss=False)
        det.bar = 2.8  # simulate a previous song's learned tempo
        det.reset()
        self.assertEqual(det.bar, 2.0)


class TestDsp(unittest.TestCase):
    def test_resample_length(self) -> None:
        x = np.zeros(ra.SR, dtype=np.float64)
        y = ra.resample_48k_to_22k(x)
        self.assertEqual(len(y), ra.SR_HPSS)

    def test_hpss_keeps_clicks_and_suppresses_sustain(self) -> None:
        sr = ra.SR_HPSS
        n = sr  # 1 s
        t = np.arange(n) / sr
        sustain = 0.3 * np.sin(2 * np.pi * 440.0 * t)
        clicks = np.zeros(n)
        for center in (0.2, 0.5, 0.8):
            i = int(center * sr)
            clicks[i:i + 64] = 0.8 * np.hanning(64)
        mix = sustain + clicks
        perc = ra.hpss_percussive(mix, sr=sr)
        # percussive output should keep most of the click energy ...
        click_mask = np.zeros(n, dtype=bool)
        for center in (0.2, 0.5, 0.8):
            i = int(center * sr)
            click_mask[i:i + 64] = True
        click_ratio = float(np.sum(perc[click_mask] ** 2) / max(np.sum(mix[click_mask] ** 2), 1e-12))
        # ... and most of the steady sine should be gone
        steady = ~click_mask
        steady_ratio = float(np.sum(perc[steady] ** 2) / max(np.sum(mix[steady] ** 2), 1e-12))
        self.assertGreater(click_ratio, 0.4)
        self.assertLess(steady_ratio, 0.5)

    def test_ncc_peaks_at_template_position(self) -> None:
        tpl = np.load(TEMPLATE_DIR / "a.npy")
        sig = np.zeros(ra.SR * 2)
        pos = ra.SR // 2
        sig[pos:pos + len(tpl)] += tpl
        ncc = ra._ncc(sig, tpl)
        peak = int(np.argmax(ncc))
        self.assertLessEqual(abs(peak - pos), 2)
        self.assertGreater(float(ncc[peak]), 0.95)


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
        tpl = np.load(TEMPLATE_DIR / "countdown_beep.npy")
        audio = np.zeros(int(4.0 * ra.SR))
        for t in (1.0, 1.55, 2.10):
            i = int(t * ra.SR)
            audio[i:i + len(tpl)] += tpl
        beat = ra.beat_from_countdown(audio, TEMPLATE_DIR)
        self.assertIsNotNone(beat)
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
        whoosh = np.load(TEMPLATE_DIR / "whoosh.npy")
        # place the whoosh so its reference (start + WHOOSH_PRE) is at whoosh_t
        w0 = int((whoosh_t - ra.WHOOSH_PRE) * ra.SR)
        sig[w0:w0 + len(whoosh)] += 0.6 * whoosh
        tpl = np.load(TEMPLATE_DIR / "a.npy")
        # place the A template so its reference (start + PRE) is at t_ref
        a0 = int((t_ref - ra.PRE) * ra.SR)
        sig[a0:a0 + len(tpl)] += 0.8 * tpl
        sig += 0.001 * np.random.default_rng(0).normal(size=n)

        analysis = ra.analyze(sig, sr=ra.SR, template_dir=TEMPLATE_DIR, bar=bar)
        keys = [note.key for note in analysis.notes]
        self.assertIn("A", keys)
        self.assertEqual(len(analysis.rounds), 1)
        self.assertEqual(analysis.rounds[0].listen_slots[0], "A")


if __name__ == "__main__":
    unittest.main()
