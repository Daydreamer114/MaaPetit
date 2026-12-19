"""Structure of the shipped rhythm chart library (``resource/audio/rhythm/charts.json``)."""
from __future__ import annotations

import json
import unittest
from collections import defaultdict
from pathlib import Path

from tests.rhythm_audio_debug import charts as chart_io

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "resource" / "audio" / "rhythm" / "charts.json"
LEVELS = ["easy", "normal", "hard"]


def canonical(pattern: str) -> str:
    """Name classes in order of first use, as the library stores them."""
    names: dict[str, str] = {}
    for c in pattern:
        if c not in names:
            names[c] = "XYZ"[len(names)] if len(names) < 3 else "?"
    return "".join(names[c] for c in pattern)


class ShippedChartsTest(unittest.TestCase):
    data: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(CHARTS.read_text(encoding="utf-8"))

    def test_eight_songs_each_easy_normal_hard_in_order(self) -> None:
        charts = self.data["charts"]
        self.assertEqual(self.data["version"], 1)
        self.assertEqual(len(charts), 24)
        for i in range(0, len(charts), 3):
            group = charts[i:i + 3]
            self.assertEqual([c["level"] for c in group], LEVELS)
            self.assertEqual(len({c["song"] for c in group}), 1)
        self.assertEqual(len({c["song"] for c in charts}), 8)

    def test_levels_of_a_song_share_bar_and_round_count(self) -> None:
        songs: dict[str, list[dict]] = defaultdict(list)
        for chart in self.data["charts"]:
            songs[chart["song"]].append(chart)
        for song, group in songs.items():
            bars = [c["bar"] for c in group]
            self.assertLess(max(bars) - min(bars), 0.002, song)
            self.assertEqual(len({len(c["rounds"]) for c in group}), 1, song)

    def test_rounds_are_well_formed(self) -> None:
        for number, chart in enumerate(self.data["charts"], 1):
            self.assertTrue(1.0 < chart["bar"] < 5.0, number)
            count_in = chart.get("count_in", [])
            self.assertLessEqual(len(count_in), 3, number)
            self.assertEqual(count_in, sorted(count_in), number)
            # before the first whoosh; on the slow songs the last beep lands on it (~0)
            self.assertTrue(all(-4.0 < beat < 0.1 for beat in count_in), number)
            for r, rnd in enumerate(chart["rounds"], 1):
                with self.subTest(chart=number, round=r):
                    slots, pattern = rnd["slots"], rnd["pattern"]
                    self.assertTrue(slots)
                    self.assertEqual(len(slots), len(pattern))
                    self.assertEqual(slots, sorted(set(slots)))
                    for slot in slots:
                        self.assertTrue(0 <= slot <= 11.5 and float(2 * slot).is_integer(), slot)
                    self.assertEqual(pattern, canonical(pattern))
                    self.assertTrue(set(pattern) <= set("XYZ"))
                    self.assertTrue(set(rnd.get("unsure", [])) <= set(slots))

    def test_debug_ui_reads_it(self) -> None:
        library = chart_io.load_library(CHARTS)
        self.assertEqual(len(library.charts), 24)
        self.assertEqual(library.charts[2].title, "03 星空漫游指北·困难")
        self.assertEqual(sum(len(rnd.notes) for c in library.charts for rnd in c.rounds),
                         sum(len(rnd["slots"]) for c in self.data["charts"] for rnd in c["rounds"]))


if __name__ == "__main__":
    unittest.main()
