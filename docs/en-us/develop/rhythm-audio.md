# Rhythm Challenge Audio Recognition

MaaPetit's auto rhythm challenge uses the game's audio to read the host's demonstration instead of relying only on screen poses. The audio path builds the LISTEN-bar chart; with audio enabled, pose recognition and per-round vision-chart fallback are disabled. Only one entry banner is read from the screen; the session itself captures no frames, and LISTEN/PLAY are driven by the whoosh and beat clock. Turning the audio switch off restores the original vision-only behavior.

## Scope

- A session starts when Resident Assist sees the rhythm challenge banner at the Ale Stage in Galactic Bazaar.
- With audio recognition enabled, each LISTEN bar's A/W/D chart comes from template matching against the host's demonstration sounds.
- If capture is unavailable or the audio whoosh does not cover the current bar, the round has no chart and does not fall back to vision pose parsing. Late notes keep being appended during PLAY. If capture initialization fails, the whole task falls back to vision.
- PLAY only replays the chart; it does not use audio for judging.

## Modules

| File | Responsibility |
| --- | --- |
| `agent/rhythm_audio_capture.py` | WASAPI default render endpoint loopback, resampling, ring buffer, pre-roll, detector thread |
| `agent/rhythm_audio.py` | Template loading, streaming detector, offline analysis, bar and round assembly |
| `agent/rhythm_vision.py` | `run_rhythm_session` phase machine, key scheduler, audio chart integration, vision fallback |
| `agent/daily/exploration.py` | Reads `MaaPetit_Assist_Rhythm_Audio`, starts and stops capture, logs fallbacks |
| `resource/audio/rhythm/` | `a.npy`, `w.npy`, `d.npy`, `whoosh.npy`, `countdown_beep.npy` |
| `tests/rhythm_audio_debug/` | Recording-based debug UI for checking the chart on the real timeline |
| `client/src/` | MXU audio switch and task option wiring |

## Runtime Pipeline

```text
WASAPI default render endpoint (shared-mode loopback)
  -> 48 kHz mono float32, streaming resample when the device rate differs
  -> 20 ms blocks into a 6 s ring buffer (capture thread)
  -> begin_session() replays the last 2.6 s (pre-roll)
  -> detector thread: 300-6000 Hz band-pass -> A/W/D template NCC -> HPSS review for weak notes
  -> the 3-2-1 beeps provide beat_period and beat_zero (the beat clock)
  -> whoosh template marks the LISTEN bar start
  -> the outer loop reads one entry banner; the session captures no frames, and the beat clock drives LISTEN/PLAY (whooshes are only the initial anchor)
  -> at each PLAY transition, use the newest whoosh anchor (or extrapolate from the last anchor plus the measured bar), filter listen notes with the measured bar, and snap them to the beat grid (4 slots per beat)
  -> reuse the existing t_play + offset + replay_bias scheduler and key thread
```

The capture thread only converts formats and appends blocks; a separate detector thread consumes them so HPSS review never blocks WASAPI reads. Notes are written to the detector list as soon as they are detected, and `run_rhythm_session` keeps reading during PLAY. The last LISTEN note can therefore resolve after PLAY starts without being lost.

## Templates and Detection

The host's demonstration sounds are fixed samples. `resource/audio/rhythm/` stores 48 kHz mono templates:

- `a.npy`, `w.npy`, `d.npy`: 0.40 s windows of the A/W/D demonstration sounds.
- `whoosh.npy`: 0.35 s bar-start cue.
- `countdown_beep.npy`: 0.35 s 3-2-1 count-in beep, used mainly by offline analysis and the debug UI for song segmentation.

Detection runs normalized cross-correlation on a 300-6000 Hz band-pass signal. Strong hits are accepted directly; weak hits are re-scored on a 2 s rolling harmonic/percussive separation to avoid being buried by the music bed.

| Threshold | Value | Purpose |
| --- | --- | --- |
| `RAW_ACCEPT` | A 0.55 / W 0.45 / D 0.55 | Accept the raw NCC directly |
| `RAW_FLOOR` | 0.40 | Below this, skip HPSS review |
| `HPSS_THR` | A 0.55 / W 0.50 / D 0.55 | Accept after HPSS review |
| `WHOOSH_THR` | 0.50 | Bar-start cue threshold |
| `COUNTDOWN_THR` | 0.60 | Count-in beep threshold, offline only |

The A template reference sits one sixteenth later than the real sound, so `KEY_TIME_OFFSET["A"] = -0.1363`; W and D need no offset.

![A/W/D template waveforms and spectra](../../images/rhythm-audio/audio-templates.png)

*0.40 s A/W/D templates filtered to 300-6000 Hz.*

![Per-sample NCC curves](../../images/rhythm-audio/ncc-curves.png)

*Per-sample NCC over one bar; dashed lines are video pose labels.*

![Note and background score distribution](../../images/rhythm-audio/score-distribution.png)

*Score distribution for note times versus background; background p99.9 is about 0.36.*

![Weak-note HPSS review](../../images/rhythm-audio/hpss-vs-raw.png)

*A weak W scores 0.44 on the band-pass signal and 0.86 after HPSS.*

![Interference rejection](../../images/rhythm-audio/interference-rejection.png)

*Other characters use a different timbre and score only 0.12 to 0.17.*

## Chart and Replay Timing

- A whoosh marks the LISTEN bar start; the PLAY bar starts at `whoosh + bar`. The bar only splits rounds; it no longer defines the grid.
- The three 3-2-1 beeps are evenly spaced: their interval is the initial `beat_period`, and the first beep is `beat_zero`. The grid runs on beats with `BEAT_SUBDIVISIONS = 4` slots per beat.
- A free-running count-in period drifts (the same song measured 699-709 ms across runs, accumulating about 200 ms within a few bars). After two whooshes, the detector recomputes `beat_period = bar / beats` and re-anchors `beat_zero` to the newest whoosh; the count-in only supplies the beat count and initial phase.
- Each round's slot count is `beats = round(bar / beat_period)`: 4/4 and 4/2 both have 4 beats and 16 slots; 2/4 has 8; 3/4 has 12. The 4/2 song simply has shorter bars; its beat structure is unchanged.
- The default `bar` is 2.181 s. After two whooshes, the detector updates it from the median interval.
- At each PLAY transition, audio mode reads listen notes from the current `t_listen` and history bar window instead of a single-round whoosh; only the vision path uses the newest whoosh anchor.
- Only whooshes that carry detected listen notes are used to establish the initial anchor for the synthetic LISTEN/PLAY phase; a whoosh-shaped false positive in the music cannot create an empty round. After that anchor the phase runs on the beat clock, so **consecutive missed whooshes do not interrupt the session** (the chart is still windowed by the current `t_listen`).
- The session end is driven by audio activity: `banner_frame()` returns None after three consecutive bars without any detected note (celebration or lobby), and the existing 4.2 s no-banner timeout ends the session. Frames where `banner_frame()` returns None also count toward that timeout, so the loop cannot idle silently.
- A single outlier bar interval (a missed transition turning one bar into 2-3 bars) is rejected: audio mode uses `beat_period * 4`, vision/no-count-in uses the recent bar median, and `t_listen` is corrected before reading the chart; the outlier never enters `bar_durations`.
- `reset()` restores the detector's `bar`; the vision path still extrapolates from the last anchor plus the bar when a whoosh is missed, so the first round or a song change cannot lose the whole round.
- Filtered notes snap to the beat grid (`beat_zero + k * beat_period / 4`), and clicks use the grid time. A mid-song start without a count-in falls back to the old `bar / 4` grid. Snapping removes detection jitter without a global hard time shift.
- A note's offset is `note.t - whoosh`, independent of the absolute capture clock because the whoosh and the notes share one sample counter.
- Audio and vision key-down times are aligned through `AUDIO_REPLAY_BIAS`. Vision uses `-0.055 s`; audio uses `-0.0175 s`, which is the vision bias plus the roughly 37.5 ms pose-classifier lag.
- Notes detected during PLAY are inserted by offset and never behind the already-clicked cursor.

## Switch and Fallbacks

The Resident Assist modal shows an Audio Recognition sub-switch under the Auto Rhythm Challenge card:

- Enabled by default; the hint reads "Uses vision after disabling; accuracy may decrease."
- When the parent switch is off, the sub-switch is grayed out and cannot be changed.
- The sub-switch does not count toward the "at least one assist feature" check, so enabling only audio cannot start an empty task.
- When off, WASAPI capture is not started and the task uses the original vision path.

On the task side, the `AssistRhythmAudio` option in `tasks/Exploration.json` writes `Yes` or `No` into `MaaPetit_Assist_Rhythm_Audio`'s `custom_action_param.value`; the agent reads it with `_feature_enabled`, defaulting to `True`.

Fallback order:

1. Capture initialization fails or the default render endpoint is unavailable: log it and use vision for the whole task.
2. A round has no usable whoosh, or the whoosh is more than 1.5 s from the visual `t_listen`: the round has no chart and does not fall back to vision pose parsing; late notes are still appended during PLAY.
3. Audio detects some notes: use the audio chart for that round and keep appending late notes during PLAY.

## Key Parameters

| Parameter | Value | Location | Purpose |
| --- | --- | --- | --- |
| `SR` | 48000 | `rhythm_audio.py` | Detection sample rate |
| `BAND` | 300-6000 Hz | `rhythm_audio.py` | Detection band-pass |
| `HOP` | 960 samples (20 ms) | `rhythm_audio.py` | Streaming block size |
| `DEFAULT_BAR` | 2.181 s | `rhythm_audio.py` | First-round bar, updated from whoosh spacing |
| `BEAT_SUBDIVISIONS` | 4 | `rhythm_audio.py` | Slots per beat; 4/4 and 4/2 use 16 per bar |
| `COUNTDOWN_MIN_GAP` / `COUNTDOWN_MAX_GAP` | 0.30 / 1.00 s | `rhythm_audio.py` | 3-2-1 beep interval range across tempos |
| `GRID_PHASE_SEC` | 0.0 s | `rhythm_audio.py` | Bar-grid phase fallback when no count-in exists |
| `WHOOSH_MIN_GAP` | 3.0 s | `rhythm_audio.py` | Minimum gap between whooshes |
| `PREROLL_SEC` | 2.6 s | `rhythm_audio_capture.py` | Buffer tail replayed at session start |
| `RING_SEC` | 6.0 s | `rhythm_audio_capture.py` | Capture ring length |
| `PHASE_END_SILENCE_BARS` | 3.0 | `rhythm_audio_capture.py` | Bars without a detected note before the session is considered over |
| `_BUFFER_HNS` | 200 ms | `rhythm_audio_capture.py` | WASAPI shared-mode engine buffer |
| `DEFAULT_REPLAY_BIAS` | -0.055 s | `rhythm_vision.py` | Vision key lead |
| `AUDIO_REPLAY_BIAS` | -0.0175 s | `rhythm_vision.py` | Audio key lead |

When the device rate is not 48 kHz, the capture thread low-passes first if the rate is above 48 kHz, then resamples linearly. Detection uses about 8 percent of one core; idle capture uses about 1 percent, and the cost is only noticeable during a rhythm session.

## Debug UI

`tests/rhythm_audio_debug/` replays a recording on the real timeline and draws the detector's notes on the L row, so the chart can be checked against the host's poses.

Run from the repository root; no arguments are required:

```bash
python -m tests.rhythm_audio_debug
```

No file dialog opens on startup. The video area itself is a large "click to choose a recording" button and disappears after a video loads. The "Open video" toolbar button switches recordings later.

| Option | Default | Purpose |
| --- | --- | --- |
| `--video` | none | Load this recording at startup |
| `--audio` | auto-extracted | Reuse an extracted 48 kHz mono WAV |
| `--ffmpeg` | auto-detected | Explicit ffmpeg; lookup order is PATH, the portable copy under `3rd/`, then `imageio-ffmpeg` |
| `--bar` | auto | Force the bar duration |
| `--start` | 0.5 s before round 1 | Seek position after loading |
| `--check` | off | Analyze and print the L chart only; requires `--video` |

The first load creates `<video_stem>_rhythm_debug/` next to the recording with a 48 kHz mono WAV and a 960x540@30 proxy. Frames are sought by timestamp, so long playback does not drift ahead of the timeline.

![Debug UI screenshot](../../images/rhythm-audio/debug-ui.png)

*Hard-difficulty S2 R02; the L row shows the sixteenth grid and detected notes.*

Only the L row is drawn: PLAY-phase audio is noisy in multiplayer or with interference and is not used for judging. `grid phase` shifts the sixteenth grid, and `view rounds` controls how many rounds are visible; 0 shows all.

## Tests and Verification

```bash
python -m unittest discover -s tests -p "test_rhythm_*.py"
```

There are 45 tests:

- `test_rhythm_audio.py`: 15 tests for templates, resampling, HPSS, NCC, round strings, song splitting, bar reset, the 3-2-1 beat clock, and dynamic slot counts.
- `test_rhythm_audio_capture.py`: 11 tests for format parsing, PCM/float conversion, 44.1 kHz streaming resampling, measured-bar filtering, whoosh-missing extrapolation, slot deduplication, beat re-anchoring, the capture-free banner phase, and phase continuity across missed whooshes.
- `test_rhythm_vision.py`: 19 tests for vision parsing, scheduling, audio chart replacement, late-note appending, audio-only mode, outlier-bar rejection, and ending when synthetic frames stop.

Offline verification used a 59 s hard-difficulty recording: all 13 of 13 rounds and 47 notes matched the hand-checked chart. The streaming path was checked by playing `whoosh.npy` and `a.npy` through the system output and detecting one whoosh and one A with a raw score of 0.67.

## Limitations and Troubleshooting

- Capture uses the Windows default render endpoint. If the game outputs to a non-default device, audio may be silent or come from another device; if capture initialization fails, the whole task falls back to vision.
- `AUDIO_REPLAY_BIAS` aligns the two paths initially; tune it after several in-game runs if judging shows a consistent offset.
- The A offset of -136.3 ms was calibrated on the current sound set and one hard song. Rebuild templates and re-check it after a game sound update.
- Templates follow the current game version. See `resource/audio/rhythm/README.md` for rebuilding.
- The 3-2-1 must be inside the capture ring; a mid-song start without a count-in falls back to the old `bar / 4` grid with lower accuracy.
- The 4/2 song only has shorter bars; `beats = round(bar / beat_period)` naturally yields fewer beats per bar, so no signature table is needed.
- 6/8 is not supported yet: its beat is a dotted quarter with 3 slots per beat, which needs `BEAT_SUBDIVISIONS = 3` and a different phase.
- Entering the challenge still needs one vision banner; the session then captures no frames, LISTEN/PLAY and the end are driven by the whoosh/beat clock, and the main loop resumes the other assists afterwards.
- In audio mode the chart comes entirely from audio and the banner is only the entry cue. Turning the audio switch off uses the original vision path.
- If the log reports unavailable capture or a vision fallback, check the default output device, whether the game is muted, and whether the MXU audio switch is on.

## Source Index

- `agent/rhythm_audio.py`: `RhythmAudioDetector`, `analyze`, `build_rounds`.
- `agent/rhythm_audio_capture.py`: `WasapiLoopback`, `RhythmAudioRuntime`.
- `agent/rhythm_vision.py`: `run_rhythm_session`, `parse_listen_notes`.
- `agent/daily/exploration.py`: `_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)`.
- `tasks/Exploration.json`: `AssistRhythmAudio` option.
- `tests/rhythm_audio_debug/README.md`: detailed debug UI guide.
