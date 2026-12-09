# Rhythm audio templates

Fixed host demo sounds used by `agent/rhythm_audio.py`:

| file | length | content |
|---|---|---|
| `a.npy`, `w.npy`, `d.npy` | 0.40 s @48 kHz | host's A / W / D demonstration sound |
| `whoosh.npy` | 0.35 s @48 kHz | bar-start cue (`开始` / listen-bar start) |
| `countdown_beep.npy` | 0.35 s @48 kHz | 3-2-1 count-in beep; three evenly spaced hits mark a song start |

All are float64 mono, zero-mean and unit-norm; the detector band-passes 300–6000 Hz at
load time. The A template's reference sits about one 16th (136.3 ms) later than the
actual sound, hence `KEY_TIME_OFFSET["A"] = -0.1363` in the module.

## Provenance / rebuild

These four files were extracted from a clean HARD-mode recording (`feat/rhythm-audio`
branch). The A/W/D templates are the aligned average of the host's PLAY-phase sounds,
using the video pose onsets as reference; `whoosh` is the "开始" cue at the listen-bar
start.

If the game changes its SFX or a new song uses a different host voice, rebuild with the
lab tooling (`3rd/rhythm-audio-lab/scripts/13b_templates_play.py`) or by recording a
clean run and running the same alignment. Keep the reference convention (video pose
onset) unchanged, otherwise the A offset calibration needs to be re-derived against a
hand-verified chart.
