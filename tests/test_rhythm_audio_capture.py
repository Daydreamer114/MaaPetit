"""Offline tests for the WASAPI capture helpers (no audio device needed)."""
from __future__ import annotations

import ctypes
import unittest

import numpy as np

from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import rhythm_audio_capture as cap  # noqa: E402


class TestWasapiFormat(unittest.TestCase):
    def test_extensible_float48k_stereo(self) -> None:
        ext = cap.WAVEFORMATEXTENSIBLE()
        ext.Format.wFormatTag = cap._WAVE_FORMAT_EXTENSIBLE
        ext.Format.nChannels = 2
        ext.Format.nSamplesPerSec = 48000
        ext.Format.nAvgBytesPerSec = 384000
        ext.Format.nBlockAlign = 8
        ext.Format.wBitsPerSample = 32
        ext.Format.cbSize = 22
        ext.wValidBitsPerSample = 32
        ext.dwChannelMask = 3
        ext.SubFormat = cap.GUID(cap._IID_IAudioCaptureClient)
        ext.SubFormat.Data1 = cap._KSDATAFORMAT_SUBTYPE_IEEE_FLOAT

        fmt = cap.WasapiLoopback()._parse_format(ctypes.c_void_p(ctypes.addressof(ext)))
        self.assertEqual((fmt.rate, fmt.channels, fmt.bits), (48000, 2, 32))
        self.assertTrue(fmt.is_float)

    def test_pcm16(self) -> None:
        ext = cap.WAVEFORMATEXTENSIBLE()
        ext.Format.wFormatTag = cap._WAVE_FORMAT_PCM
        ext.Format.nChannels = 1
        ext.Format.nSamplesPerSec = 44100
        ext.Format.nBlockAlign = 2
        ext.Format.wBitsPerSample = 16
        fmt = cap.WasapiLoopback()._parse_format(ctypes.c_void_p(ctypes.addressof(ext)))
        self.assertEqual((fmt.rate, fmt.channels, fmt.bits), (44100, 1, 16))
        self.assertFalse(fmt.is_float)


class TestConversion(unittest.TestCase):
    def test_float32_stereo_to_mono(self) -> None:
        fmt = cap.CaptureFormat(rate=48000, channels=2, bits=32, is_float=True, block_align=8)
        data = np.array([[0.5, -0.5], [1.0, 0.0]], dtype=np.float32)
        mono = cap.WasapiLoopback._to_mono(data.tobytes(), 2, fmt)
        np.testing.assert_allclose(mono, [0.0, 0.5], atol=1e-7)

    def test_int16_to_float(self) -> None:
        fmt = cap.CaptureFormat(rate=48000, channels=1, bits=16, is_float=False, block_align=2)
        data = np.array([0, 16384, -32768], dtype=np.int16)
        mono = cap.WasapiLoopback._to_mono(data.tobytes(), 3, fmt)
        np.testing.assert_allclose(mono, [0.0, 0.5, -1.0], atol=1e-7)

    def test_streaming_resample_44100_keeps_1khz(self) -> None:
        loop = cap.WasapiLoopback()
        loop._configure_resampler(cap.CaptureFormat(rate=44100, channels=2, bits=32,
                                                    is_float=True, block_align=8))
        rate = 44100
        x = np.sin(2 * np.pi * 1000.0 * np.arange(rate) / rate)
        parts = [loop._resample(x[i:i + 441], rate) for i in range(0, len(x) - 440, 441)]
        y = np.concatenate(parts)
        self.assertAlmostEqual(len(y), 48000, delta=2)
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        peak = np.fft.rfftfreq(len(y), 1 / 48000)[int(np.argmax(spec))]
        self.assertAlmostEqual(peak, 1000.0, delta=5.0)


class TestRuntimeRoundNotes(unittest.TestCase):
    def test_round_notes_uses_explicit_bar(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.0)
        rt.detector.notes = [cap.Note(10.0, "A", 0.9), cap.Note(12.5, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=3.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A", "W"])

        _, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual([n.key for n in notes], ["A"])

    def test_round_notes_extrapolates_missing_whoosh(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.0)
        rt.detector.notes = [cap.Note(10.4, "A", 0.9), cap.Note(18.4, "W", 0.9)]
        rt.detector.whooshes = [10.0]

        whoosh, notes = rt.round_notes(10.0, round_index=1, bar=2.0)
        self.assertEqual(whoosh, 10.0)
        self.assertEqual([n.key for n in notes], ["A"])

        # Round 3's whoosh was masked; extrapolate 2 rounds from the anchor.
        whoosh, notes = rt.round_notes(18.0, round_index=3, bar=2.0)
        self.assertAlmostEqual(whoosh, 18.0, delta=1e-6)
        self.assertEqual([n.key for n in notes], ["W"])

    def test_notes_for_whoosh_snaps_and_deduplicates_by_slot(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.0)
        whoosh = 10.0
        downbeat = whoosh + 2.0 / 4.0
        step = 2.0 / 16.0
        rt.detector.notes = [
            cap.Note(downbeat + 2 * step + 0.040, "W", 0.80),
            cap.Note(downbeat + 2 * step - 0.030, "A", 0.90),
            cap.Note(downbeat + 4 * step, "D", 0.70),
        ]

        notes = rt.notes_for_whoosh(whoosh, bar=2.0)

        self.assertEqual([n.key for n in notes], ["A", "D"])
        self.assertAlmostEqual(notes[0].t, downbeat + 2 * step, delta=1e-9)
        self.assertAlmostEqual(notes[1].t, downbeat + 4 * step, delta=1e-9)

    def test_beat_clock_reanchors_to_whoosh_spacing(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.8)
        rt.beat_period = 0.72  # slightly wrong count-in estimate
        rt.beat_zero = 0.0
        rt.detector.whooshes = [10.0, 12.8]
        rt.detector.bar = 2.8
        rt.detector.notes = [
            cap.Note(10.5, "D", 0.9),
            cap.Note(12.8 + 2 * 0.7, "A", 0.9),
        ]

        notes = rt.notes_for_whoosh(12.8, bar=2.8)

        self.assertAlmostEqual(rt.beat_period, 0.7, delta=1e-9)
        self.assertEqual(rt.beat_zero, 12.8)
        self.assertEqual([n.key for n in notes], ["A"])
        self.assertAlmostEqual(notes[0].t, 12.8 + 2 * 0.7, delta=1e-9)

    def test_banner_frame_drives_phases_without_screen_capture(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]
        rt.detector.bar = 2.0
        rt.detector.notes = [cap.Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_frame(10.0), {"phase": "LISTEN"})
        self.assertEqual(rt.banner_frame(12.0), {"phase": "PLAY"})
        # No valid whoosh for the rest of the song, but the beat clock keeps running.
        self.assertEqual(rt.banner_frame(14.2), {"phase": "LISTEN"})
        self.assertIsNone(rt.banner_frame(16.7))

    def test_banner_frame_survives_missed_whooshes(self) -> None:
        rt = cap.RhythmAudioRuntime(bar=2.0)
        rt.initial_ts = 10.0
        rt.beat_period = 0.5
        rt.detector.whooshes = [10.0]  # later cues are buried by the music
        rt.detector.bar = 2.0
        rt.detector.notes = [cap.Note(10.5, "A", 0.9)]

        self.assertEqual(rt.banner_frame(10.0), {"phase": "LISTEN"})
        self.assertEqual(rt.banner_frame(12.0), {"phase": "PLAY"})
        rt.detector.notes.append(cap.Note(14.6, "D", 0.9))
        self.assertEqual(rt.banner_frame(14.2), {"phase": "LISTEN"})
        self.assertEqual(rt.banner_frame(16.0), {"phase": "PLAY"})


if __name__ == "__main__":
    unittest.main()
