# Rhythm Challenge Audio Recognition

Auto-Rhythm Challenge reads the host's demonstration from the game audio by default. With audio on, the chart comes from audio only: pose recognition does not run, and no round falls back to a vision chart. One banner is read from the screen to enter the challenge; after that the session captures no frames, and LISTEN/PLAY are driven by the whoosh cue and the beat clock. Turning the Audio recognition switch off restores the original vision recognition.

## Scope

- A session starts when Resident Assist sees the rhythm challenge banner at the Alai Stage in the Galactic Bazaar.
- With audio recognition on, each LISTEN bar's A/W/D chart comes from template matching against the host's demonstration sounds.
- A round with no detected notes has no chart and does not fall back to pose parsing; late notes keep being added during PLAY. If the audio session cannot start, that session uses vision.
- PLAY only replays the chart; its audio is not used.

## Modules

| File | Responsibility |
| --- | --- |
| `src/maapetit/agent/rhythm_dsp.py` | Signal processing for the detector, in NumPy without scipy: Butterworth filters, overlap-save streaming filters, block frequency-domain correlation, polyphase resampling, HPSS, peak finding and WAV reading |
| `src/maapetit/agent/rhythm_audio.py` | Template loading, streaming detector, offline analysis, bar and round assembly |
| `src/maapetit/agent/game_audio.py` | The shared game audio capture `GameAudioCapture` (see [Game Audio Capture](game-audio.md)): process or system loopback, 20 ms mono blocks at 48 kHz and the last 6 s of history |
| `src/maapetit/agent/rhythm_audio_runtime.py` | Reads the game audio, pre-roll, detector thread, beat clock and LISTEN/PLAY phase |
| `src/maapetit/agent/rhythm_vision.py` | `run_rhythm_session` phase machine and key scheduler, the `RhythmAudioSource` interface and audio chart integration |
| `src/maapetit/agent/daily/exploration.py` | Reads `MaaPetit_Assist_Rhythm_Audio`, starts and stops capture for the process that owns the game window, logs fallbacks |
| `resource/audio/rhythm/` | `a.npy`, `w.npy`, `d.npy`, `whoosh.npy`, `countdown_beep.npy`, and the 24 pre-encoded charts in `charts.json` |
| `tests/rhythm_audio_debug/` | Recording-based debug UI: aligns the pre-encoded chart library to a recording, checks each round's key choice and edits the charts |
| `client/src/components/ResidentAssistModal.tsx` | The Audio recognition switch in the Auto-Rhythm Challenge card |

## Runtime Pipeline

```text
GameAudioCapture: process loopback of the game (system loopback of the default playback device where that is not supported)
  -> 20 ms mono blocks at 48 kHz, the last 6 s kept (capture thread)
  -> begin_session() opens a cursor that replays the last 2.6 s (pre-roll), then follows new blocks
  -> detector thread: 300-6000 Hz band-pass -> A/W/D and whoosh template NCC -> HPSS review for weak notes
  -> the 3-2-1 count-in beeps give the initial beat_period and beat_zero (beat clock)
  -> the whoosh marks the LISTEN bar start; each new valid whoosh blends into the tempo with a decaying weight (0.3 to 0.01)
  -> banner_phase() gives LISTEN/PLAY from the beat clock, starting at the first valid whoosh; each valid whoosh re-anchors the phase within 0.3 s
  -> at each PLAY start, read the LISTEN notes from the beat clock's LISTEN start with the whoosh-derived bar and snap them to the beat grid (4 slots per beat)
  -> schedule clicks against the whoosh-fitted canonical bar, correcting the jitter of the synthetic phase interval
  -> reuse the existing t_play + offset + replay_bias scheduling and key presses
```

The capture thread only converts formats and cuts blocks; the detector thread reads them through its own cursor, so HPSS review never blocks the capture. Audio the capture lost (a `gap`, or blocks overwritten before the cursor read them) is fed to the detector as silence according to `position`, up to the 2 s the detector looks back (the HPSS review window), so detections right after it keep the right times; the 3-2-1 is searched on the same gap-filled timeline. Notes are written to the detector list as soon as they are detected, and `run_rhythm_session` keeps reading during PLAY, so the last LISTEN note is not lost even when it resolves after PLAY starts.

## Templates and Detection

The host's demonstration sounds are fixed samples. `resource/audio/rhythm/` stores 48 kHz mono templates:

- `a.npy`, `w.npy`, `d.npy`: 0.40 s windows of the A/W/D demonstration sounds.
- `whoosh.npy`: the 0.35 s bar-start cue.
- `countdown_beep.npy`: the 0.35 s 3-2-1 count-in beep, used for the beat clock and for song segmentation in offline analysis.

Detection runs normalized cross-correlation (NCC) on a 300-6000 Hz band-pass signal. Strong hits are accepted directly; weak hits are re-scored after harmonic/percussive separation (HPSS) over a 2 s window, so the music bed does not bury them.

| Threshold | Value | Purpose |
| --- | --- | --- |
| `RAW_ACCEPT` | A 0.55 / W 0.45 / D 0.55 | Accept the band-pass NCC directly |
| `RAW_FLOOR` | 0.40 | Below this, skip HPSS review |
| `HPSS_THR` | A 0.55 / W 0.50 / D 0.55 | Accept after HPSS review |
| `WHOOSH_THR` | 0.50 | Bar-start cue threshold |
| `COUNTDOWN_THR` | 0.60 | Count-in beep threshold |

The A template reference sits one sixteenth later than the real sound, so `KEY_TIME_OFFSET["A"] = -0.1363`; W and D need no offset.

![A/W/D templates in time and frequency](../../images/rhythm-audio/audio-templates.png)

*A/W/D templates with a 0.40 s window and a 300-6000 Hz band.*

![Sample-by-sample NCC curves](../../images/rhythm-audio/ncc-curves.png)

*Per-sample NCC for one bar; dotted lines are video pose labels.*

![Note and background score distributions](../../images/rhythm-audio/score-distribution.png)

*Scores at note times and in the background; background p99.9 is about 0.36.*

![HPSS review for a weak note](../../images/rhythm-audio/hpss-vs-raw.png)

*A weak W scores 0.44 on the band-pass signal and 0.86 after HPSS.*

![Rejection of other players' presses](../../images/rhythm-audio/interference-rejection.png)

*Other players' presses use a different sound set and score 0.12 to 0.17.*

## Signal Processing and Performance

All signal processing for the detector is implemented with NumPy in `rhythm_dsp.py`; the project does not depend on scipy. Each function matches a scipy function, and `tests/test_rhythm_dsp.py` compares them against reference data generated by scipy, within 1e-12 of the input scale:

| `rhythm_dsp.py` | scipy counterpart | Approach |
| --- | --- | --- |
| `butter_zpk`, `butter_impulse_response` | `signal.butter`, `signal.sosfilt` | The impulse response is computed from the zeros and poles and truncated once it decays below 1e-13; filtering becomes FIR convolution |
| `FirStream`, `fir_filter` | `signal.sosfilt` (with `zi`) | Overlap-save FFT convolution; streaming and whole-signal results match |
| `BlockCorrelator`, `correlate_valid` | `signal.fftconvolve` | Uniformly partitioned frequency-domain convolution (UPOLS); the four templates share one block FFT |
| `Resampler` | `signal.resample_poly` | Polyphase FIR resampling with partial streaming output |
| `hpss_percussive`, `hpss_percussive_range` | `signal.stft`, `ndimage.median_filter`, `signal.istft` | Medians use a fixed comparator network over blocks of frames, and only the frames a review needs are computed |
| `find_peaks` | `signal.find_peaks` | Supports `height` and `distance` |
| `read_wav` | `io.wavfile.read` | PCM and IEEE float WAV, with PCM scaled to [-1, 1] |

The reference data `tests/fixtures/rhythm_dsp/reference.npz` is generated by `make_reference.py` in the same folder. scipy is only pulled in temporarily to regenerate it and is not a project dependency:

```bash
uv run --no-project --with numpy==1.26.4 --with scipy==1.13.1 python tests/fixtures/rhythm_dsp/make_reference.py
```

Each 20 ms block of streaming detection does one band-pass, one correlation against all four templates and one energy normalization. The NCC at each template position is computed once and kept, so peak decisions do not depend on block boundaries and a whoosh is reported at the true peak of the scanned window. Replaying a 198 s game recording block by block, a block takes under 0.5 ms on average and under 1 ms at p99 on both an i7-13650HX laptop and a Ryzen 9 9950X3D. One HPSS review takes about 10–25 ms, runs only for weak candidates, and runs on the detector thread without blocking the capture thread. On the 9950X3D, loopback capture uses about 2% of one core outside the challenge, and capture plus detection about 4–5% during it; the timing error of key waits is the same as with audio off.

## Chart and Replay Timing

- The whoosh marks the LISTEN bar start, and the PLAY bar starts at `whoosh + bar`; bars only split rounds and do not decide the slots.
- The three 3-2-1 beeps are evenly spaced. Their gap is the initial `beat_period` and the first beep is `beat_zero`; the grid is laid out per beat with `BEAT_SUBDIVISIONS = 4` slots.
- The count-in gives only two gaps, so running freely from it drifts (two runs of the same song gave 699–709 ms, while the recording's true value is about 705.5–706.6 ms). The beat period is therefore refined with each new valid whoosh:
  - The whoosh sounds once every 2 bars. Each new valid whoosh gives a beat-period observation from its gap to the previous valid whoosh; after a miss, the current period estimates how many 2-bar gaps were skipped and the gap is divided accordingly.
  - The observation is blended in with weight `w`: `beat_period += w * (obs - beat_period)`.
  - The weight curve is `w = 0.01 + 0.29 * (1 - s^3)` with `s = min(1, bars / 34)`: 0.3 at the start, about 0.264 at bar 17, about 0.10 at bar 30, and 0.01 from bar 34 (about round 17) on.
  - Each whoosh is used once. The 3-2-1 only provides the beat count and the initial phase.
- The synthetic phase starts at the first valid whoosh itself. The banner frame at the session entry only enters the challenge: Resident Assist polls every 0.1 s, and with the capture and detection the banner is usually recognized 50–150 ms after the whoosh, differently in every session. Timing the phase from the banner frame would add that delay to every press of the session (about 130 ms in one live session), so it only goes to the log.
- Each valid whoosh re-anchors the synthetic phase to the LISTEN start it predicts. It is accepted only within `PHASE_ANCHOR_TOL = 0.3 s` of the beat clock's prediction, which rejects whoosh-like false hits. Between anchors, missed whooshes leave the phase running on the refined beat period.
- The slots per round come from `beats = round(bar / beat_period)`: 4/4 and 4/2 both have 4 beats and 16 slots, 2/4 has 8 slots and 3/4 has 12. The 4/2 song only has shorter bars; its beat structure is the same.
- The default `bar` is 2.181 s; after two whooshes the detector updates it from the median gap.
- At each PLAY start, the LISTEN notes are read. The window starts at the beat clock's LISTEN start nearest `t_listen`: `t_listen` is when the session noticed the change (the banner frame in round 1, a phase poll later), always a little after the true start, and without the snap a note on the first beat would fall out of the window. The window length is the whoosh-derived bar, since the synthetic phase interval jitters; `_refresh_beat()` anchors `beat_zero` to the valid whoosh nearest the window start, so a missed current whoosh falls back to the previous grid line and a newer whoosh is never used by mistake.
- Clicks are scheduled against the whoosh-fitted canonical bar. `t_play - t_listen` is the synthetic phase interval, which changes when the phase re-anchors mid-bar or the polling jitters (2.75–2.88 s measured, 2.82 s true). Using it as the PLAY bar length would shift every note of the bar together. The session uses `bar_period` (the bar from the beat clock) instead and adds `bar_period - bar_dur` to each chart offset; late notes during PLAY get the same correction.
- Filtered notes snap to the beat grid (`beat_zero + k * beat_period / 4`) and clicks use the grid times; only a mid-song entry without a 3-2-1 falls back to the `bar / 4` grid. Snapping removes detection jitter and does not shift timing globally.
- Only whooshes with LISTEN notes anchor or re-anchor the synthetic phase, so whoosh-like false hits in the music never create rounds. Once anchored, the phase follows the refined beat clock, and consecutive missed whooshes do not end the session.
- The session ends on audio activity: after 3 bars without any detected note (celebration or the lobby), `banner_phase()` returns `None`, and the session exits after 4.2 s without a phase.
- A single failed bar interval (2–3 bars after a missed transition) is replaced: by `beat_period × 4` in audio mode, or by the median of recent bars in vision mode. `t_listen` is corrected before the chart is read, and the outlier never enters `bar_durations`.
- For a round with no notes at PLAY start, `round_notes()` looks for the nearest whoosh; when the whoosh is missed, it extrapolates from the last anchor plus the bar.
- The session clock (frame times, phases and key scheduling) is `time.perf_counter()`, the same clock as the audio blocks' `t`, so `clock_offset` is always 0. On Windows, Python 3.12's `time.monotonic()` only advances every 15.6 ms, which makes key press times jitter by as much.
- Chart offsets are taken from `t_listen` and scheduled from `t_play` with the `bar_period - bar_dur` correction, so the two polling times cancel out: a key is pressed at `note.t + bar_period + AUDIO_REPLAY_BIAS`, one canonical bar after the demonstration sound plus the bias, whatever the banner delay and the phase polling. Note times come from the audio blocks' `t`, whose differences within continuous audio are sample-accurate.
- For a session entered on a LISTEN banner, the detail log records how long after the first whoosh the banner was recognized; once per round it records the mean and latest offset of the actual key-downs from their planned times, with the time to deliver the key, to check that keys land as planned.
- Replay biases set where keys land: `DEFAULT_REPLAY_BIAS = -0.055 s` for vision and `AUDIO_REPLAY_BIAS = -0.13 s` for audio. The game's sound reaches the process loopback about 0.1 s after the matching frame: in a live recording the banner leads the whoosh, the host's move leads its sound, and the key icon at the bottom of the screen lights up before the player's PERFECT sound, each by about 0.1 s. The old -0.0175 s (the vision bias plus the pose classifier's lag of about 37.5 ms) assumed the captured sound is on the beat, so keys registered about 113 ms after the host's beat: the PERFECT sound came 103–120 ms after the host's sound, and the key icon lit about 112 ms after the host started moving, two measurements that agree. The new value covers that output latency plus key input.
- Notes detected during PLAY are inserted by offset into the pending list, never before the cursor of notes already clicked.

## Switch and Fallbacks

The Auto-Rhythm Challenge card on the Resident Assist page has an Audio recognition switch:

- It is on by default. It is the global option `AssistRhythmAudio` in `tasks/Exploration.json`, like the pickup action mode, and can also be changed in the Auto-Rhythm Challenge group on the Settings page.
- It does not count toward the "at least one assist feature" check, so turning on only this switch never starts an empty task.
- When it is off, audio capture does not start and the rhythm challenge uses the original vision recognition.

On the task side, `AssistRhythmAudio` writes `Yes` / `No` into `custom_action_param.value` of `MaaPetit_Assist_Rhythm_Audio`. That node defaults to `true` in `resource/pipeline/exploration.json`, and the agent reads it with `_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)`.

Fallback order:

1. Capture initialization fails or the audio source cannot be opened: the failure is logged, and every rhythm challenge in this Resident Assist run uses vision.
2. The audio session fails to start when a challenge begins: that session uses vision, and the next one tries audio again. When the capture fails midway (the device was removed, for example), the detector thread stops, that session ends on its silence timeout, and every later session uses vision with the reason in the log.
3. A round has no detected notes: that round has no chart and does not switch to vision; late notes are still awaited during PLAY.

## Key Parameters

| Parameter | Value | Location | Notes |
| --- | --- | --- | --- |
| `SR` | 48000 | `rhythm_audio.py` | Detection sample rate |
| `BAND` | 300-6000 Hz | `rhythm_audio.py` | Detection band-pass |
| `HOP` | 960 samples (20 ms) | `rhythm_audio.py` | Streaming block size |
| `DEFAULT_BAR` | 2.181 s | `rhythm_audio.py` | First-round bar, then updated from whoosh gaps |
| `BEAT_SUBDIVISIONS` | 4 | `rhythm_audio.py` | Slots per beat; 16 per bar for 4/4 and 4/2 |
| `COUNTDOWN_MIN_GAP` / `COUNTDOWN_MAX_GAP` | 0.30 / 1.00 s | `rhythm_audio.py` | 3-2-1 beep gap range across tempos |
| `GRID_PHASE_SEC` | 0.0 s | `rhythm_audio.py` | Phase calibration of the bar grid without a 3-2-1 |
| `WHOOSH_MIN_GAP` | 3.0 s | `rhythm_audio.py` | Minimum gap between two whooshes |
| `HPSS_WIN` / `VERIFY_DELAY` | 2.0 / 0.30 s | `rhythm_audio.py` | HPSS review window and wait |
| `PREROLL_SEC` | 2.6 s | `rhythm_audio_runtime.py` | History replayed at session start |
| `COUNTDOWN_WINDOW_SEC` | 6.0 s | `rhythm_audio_runtime.py` | History searched for the 3-2-1 at session start; the capture keeps 6 s by default |
| `PHASE_END_SILENCE_BARS` | 3.0 | `rhythm_audio_runtime.py` | Bars without notes before the session ends |
| `WHOOSH_TEMPO_MIN_GAP` / `WHOOSH_TEMPO_MAX_GAP` | 3.0 / 6.5 s | `rhythm_audio_runtime.py` | Base range of valid whoosh gaps; the upper bound scales with the inferred number of 2-bar gaps after a miss |
| `PHASE_ANCHOR_TOL` | 0.3 s | `rhythm_audio_runtime.py` | Allowed prediction error when a valid whoosh re-anchors the phase |
| `TEMPO_WEIGHT_START` / `TEMPO_WEIGHT_MIN` | 0.3 / 0.01 | `rhythm_audio_runtime.py` | Initial and minimum weight of a new whoosh observation |
| `TEMPO_WEIGHT_DECAY_BARS` | 34.0 | `rhythm_audio_runtime.py` | Bars over which the weight decays from 0.3 to 0.01 (about 17 rounds) |
| `DEFAULT_REPLAY_BIAS` | -0.055 s | `rhythm_vision.py` | Key lead for the vision path |
| `AUDIO_REPLAY_BIAS` | -0.13 s | `rhythm_vision.py` | Key lead for the audio path (game audio output latency plus key input, measured) |

## Debug UI

`tests/rhythm_audio_debug/` checks the pre-encoded chart library against a recording: it aligns the charts in `charts.json` to the recording, shows for each round which key every note gets and what the detector heard, and lets you edit the charts on the timeline. Each chart fixes the rhythm and, for every round, which notes share a key (notes with the same letter in `pattern` take the same key); the keys themselves change at random every round, so each round only has to decide which of A/W/D each of X/Y/Z is.

Run it from the repository root; without arguments the video area is a "click to choose a recording" button:

```bash
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --charts "path/to/charts.json"
```

Without ffmpeg on the machine, use `uv run --with imageio-ffmpeg` to bring in `imageio-ffmpeg` for that run.

| Argument | Default | Notes |
| --- | --- | --- |
| `--video` | None | Load this recording at startup; a recording without an audio track uses a same-name `.m4a` or other audio file next to it |
| `--audio` | Auto | Use this audio: WAV as is, other formats through ffmpeg |
| `--charts` | Auto | Chart library; looks for `resource/audio/rhythm/charts.json`, then `.build/rhythm-charts/charts.json` in the repository or up to three folders above it |
| `--ffmpeg` | Auto | Explicit ffmpeg; the lookup order is PATH, `imageio-ffmpeg`, then the portable build under `3rd/` |
| `--bar` | Auto | Force the detector's bar duration |
| `--start` | 0.5 s before round 1 | Seek here after loading |
| `--check` | Off | Print the chart match, per-round keys and the review list without a window; requires `--video` |
| `--snapshot` | None | Load, save the window as a PNG and exit, with the game frame blurred |

The first load creates `<video name>_rhythm_debug/` next to the video, with a 48 kHz mono WAV and a 960-wide 30 fps preview proxy.

![Debug UI screenshot](../../images/rhythm-audio/debug-ui.png)

*A game recording at R08 of the hard chart of 星空漫游指北 (same-key pattern XYZZ), with the note at slot 6 selected; the game frame is blurred.*

Identification and key choice take four steps:

1. The detector computes the A/W/D template match curves (`key_curves`) and the whoosh curve over the whole audio, then picks notes, with the same templates and parameters as at run time.
2. Each chart's notes, LISTEN windows and round starts are cross-correlated with the detections on a 5 ms grid; the best-scoring charts that do not overlap win, if they hit at least max(6, half the expected notes) with an F1 of at least 0.5. The chart box can also force one chart.
3. A least-squares fit on the matched notes and whoosh peaks gives the start and the bar duration; points with residuals above 25 ms are left out.
4. Each note scores every key by the curve's maximum within ±0.35 of a sixteenth around its grid time; every one-to-one assignment of X/Y/Z to A/W/D is tried and the highest total wins. The margin is the gap between the best and the second-best assignment.

The timeline has three rows:

- Chart: notes in the key chosen for the round (A red, W green, D blue). Filled means detected with that key, a yellow corner means the detector heard another key, pale means not detected but that key scores at least 0.40, and hollow means no evidence. An orange dashed frame with "?", "½" and "•" mark notes to check, half slots and unsaved edits; the dashed boxes in PLAY are where the player presses.
- Detected: the notes the detector picked; a yellow foot marks one that is not on the chart.
- Evidence: the A/W/D match curves and the grey whoosh curve.

The review list on the right shows, in time order, the places that need a human check; N and P step through it:

| Kind | Meaning |
| --- | --- |
| 待核对 (to check) | A note marked `unsure` in the chart |
| 半拍 (half) | A note on a half slot (a thirty-second) |
| 听不到 (inaudible) | Not detected, and all three keys score below 0.30 |
| 方向 (key) | The detector heard a different key from the one the same-key pattern chose |
| 多出 (extra) | A detection scoring at least 0.50 in a LISTEN window is not on the chart |
| 分配 (assignment) | The round's margin is below 0.15 |

Playback follows the sound card's play position. It can play from 0.5× to 2× (the pitch follows the speed) and loop the current round, and it can mix in hit sounds, one pitch per key, at the chart notes and where the player presses. With edit mode on (E), notes can be added, regrouped, marked to check and deleted, and the round's keys are recomputed at once. Ctrl+S saves; the first save keeps the original as `charts.json.bak`, and every save replaces the whole file atomically. The library format, the full interface and the shortcuts are in `tests/rhythm_audio_debug/README.md`.

## Tests and Validation

```bash
uv run --frozen pytest tests/test_rhythm_dsp.py tests/test_rhythm_audio.py tests/test_rhythm_audio_runtime.py tests/test_rhythm_vision.py
```

- `test_rhythm_dsp.py`: compares `rhythm_dsp.py` with the scipy reference data, including streaming against whole-signal results, the HPSS median network against `np.median`, and several WAV formats.
- `test_rhythm_audio.py`: templates, HPSS, NCC, the peak position and reuse of the whole-signal match curves (`key_curves`), determinism and reset of streaming detection, round strings, song segmentation, the 3-2-1 beat clock and dynamic slot counts.
- `test_rhythm_audio_runtime.py`: on a fake capture, the cursor's pre-roll and live reading, the detector thread ending with the session or a failed capture, silence for lost audio, the 3-2-1 timeline, chart windows and the nearest-whoosh anchor, chart windows snapped to the LISTEN start, re-anchoring within 0.3 s, weighted whoosh tempo, and the frame-free phase clock starting at the first valid whoosh.
- `test_rhythm_vision.py`: vision parsing and scheduling, the audio chart and late notes, audio-only mode, failed-bar replacement, exit when the phase clock stops, canonical-bar scheduling, the banner-delay and per-round press-timing logs, and a whole session on vision when audio is unavailable.

Offline validation on a hard-mode game recording (13 rounds) matched the hand-made chart slot by slot: 13 of 13 rounds and 47 notes.

The pre-encoded charts come from reference recordings of the 8 songs at 3 levels each. On those 24 recordings the debug UI identifies 24 of 24 charts without using the file names, and its per-round keys match the keys noted when the charts were extracted (1153 notes). On another game recording with an easy and a hard run, the keys of all 26 rounds match the hand-made chart.

## Limitations and Troubleshooting

- Only the game process is recorded where possible. Without process loopback (builds before 20348) or a game process, the whole default playback device is recorded: the game must then play on the default device, and other programs are recorded too. A muted game yields no notes.
- `AUDIO_REPLAY_BIAS` was measured on one machine in one easy-song session. Process loopback stamps run 9–19 ms behind system loopback, differently for each stream, and key input latency depends on the frame rate, so another machine may be off by about ±10 ms. Calibrating each session from the round trip of a key press to the player's PERFECT sound would remove that; it is not done yet.
- The A offset of -136.3 ms was calibrated on the current sound set and one hard song; if the game changes its sounds, regenerate the templates and re-check that offset.
- The templates come from the current game version. If an update changes the sounds, rebuild them as described in `resource/audio/rhythm/README.md`.
- The 3-2-1 must fall inside the capture history (6 s); a mid-song entry without it falls back to the `bar / 4` grid with lower precision.
- The 4/2 song only has shorter bars; `beats = round(bar / beat_period)` yields fewer beats without a time-signature table.
- 6/8 is not supported yet: its beat is a dotted quarter with 3 slots, which needs `BEAT_SUBDIVISIONS = 3` and a different beat phase.
- Entering a challenge still needs one vision banner; after that no frames are captured, LISTEN/PLAY and the end come from the whoosh and the beat clock, and the main loop resumes the other assists afterwards.
- If the log says audio capture is unavailable or that vision is used, read the reason in the log, then check whether the game is muted and whether the Audio recognition switch is on; when the default playback device is recorded, also check that the game plays on it.

## Source Index

- `src/maapetit/agent/rhythm_dsp.py`: `BlockCorrelator`, `FirStream`, `Resampler`, `hpss_percussive_range`.
- `src/maapetit/agent/rhythm_audio.py`: `RhythmAudioDetector`, `analyze`, `key_curves`, `notes_from_curves`, `build_rounds`.
- `src/maapetit/agent/rhythm_audio_runtime.py`: `RhythmAudioRuntime`.
- `src/maapetit/agent/rhythm_vision.py`: `run_rhythm_session`, `RhythmAudioSource`, `sanitize_bar_duration`, `parse_listen_notes`.
- `src/maapetit/agent/daily/exploration.py`: `_open_rhythm_audio`, `_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)`.
- `tasks/Exploration.json`: the `AssistRhythmAudio` option and the `rhythm_assist` settings group.
- `tests/rhythm_audio_debug/charts.py`: chart library I/O, chart identification and alignment, per-round key choice, review rules.
- `tests/rhythm_audio_debug/README.md`: full debug UI notes.
