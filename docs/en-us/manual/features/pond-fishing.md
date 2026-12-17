# Pond Auto-Fishing

Patrols automatically along a white-line soil road around home ponds or inland lakes while running a lightweight local AI model to segment pond water and detect fish shadows. Whenever a reachable shadow appears, the character steps to the shoreline air-wall, aims with closed-loop reticle lock, casts and reels in, then returns to the white line to keep patrolling. It runs reliably across day, dusk, and night as long as the white-line track is laid along the bank and kept clear of obstructions.

> [!IMPORTANT]
> Lay a **one-tile-wide, unbroken white-line road** (Tilled Soil Road + "Green Field" print) right against the pond bank. Because the game's terrain (pond) grid and road grid are naturally offset by **0.5 tiles**, paving right next to the bank leaves a **0.5-tile** grass strip (there is no integer 1-tile or 2-tile spacing). Keep **nothing obstructing the track beside the pond**. You can connect the ends into a **closed loop** for endless AFK patrol, or lay an **open shore line** that automatically turns 180° back and forth at each end.

## Legend

![Legend: white-line road, pond water, sunken pond, fish shadow, start, dead end, low shrub, and wrong-position marker](../../../images/pond-fishing/legend-en.png)

## Pond & Shoreline Structure (0.5-Tile Grid Offset)

![Recommended: paved right against the bank (natural 0.5-tile offset)](../../../images/pond-fishing/shore-flush-en.png)

![Not recommended: stepping back 1 road tile creates a 1.5-tile gap](../../../images/pond-fishing/shore-gap1-en.png)

- In game, the **terrain (dug pond)** grid and the **road-paving** grid are offset by **0.5 tiles**, so there is no integer 0-, 1-, or 2-tile spacing—simply pave the white-line road right against the pond edge to leave the natural **0.5-tile** grass lip.
- Whenever a fish shadow appears during patrol, the character automatically steps across that 0.5-tile grass strip up to the shoreline air-wall before casting, then returns to the line; ponds on the left, right, or both sides are all supported.
- If the first aim is out of range, the character returns to the white line and continues along the route. It retries once after getting closer and confirming the fish, then skips it if still out of range.

## What You Need

| Purpose | Place in game | Notes |
| --- | --- | --- |
| **White-line road** | Build → Road "Tilled Soil Road", plus Build → Print "Green Field" | Pave a 1-tile-wide Tilled Soil Road first, then print Green Field on every tile so the white line runs unbroken down the middle. |
| **Pond / Inland lake** | Home dug pond or inland lake shore | Both flat ponds and **1-tile sunken ponds** are supported. Keep single-bank ponds about 3–5 tiles wide; for wider ponds, loop the road around the pond. |
| **On the character** | Fishing rod, portable food | The rod is equipped through the `Tab` tool wheel automatically; keep food in the quick bar so it is eaten via `Z` at 0 stamina. |

## Best-Practice Example

![Best-practice example: ring of segmented ponds, inner closed white-line loop with Z-bend corners, grass land bridges, low shrubs by the track, and trees shifted 2 tiles inward](../../../images/pond-fishing/example-en.png)

1. **Start**: stand on the white line and turn the camera so the line runs up the screen (any straight stretch works on a closed loop).
2. **Z-bend corners**: the inner track uses stepped Z-bends at the four angled corners to form a closed loop; 2D path tracking follows them smoothly without needing rigid 90° corners.
3. **Sunken / waterfall ponds**: 1-tile sunken outer ponds are supported directly; if grass along the top lip hides the aiming ring, the task automatically nudges the reticle upward until it appears clearly.
4. **Grass land bridges**: 1-tile grass strips separating adjacent ponds are detected as barriers by the AI water mask, preventing false casts across grass into a neighboring pond.
5. **Low shrubs beside the track**: keep low shrubs (or open grass) right next to the track so they never block the top-down view of the white line.
6. **Trees shifted 2 tiles inward**: move trees that originally sat next to the track two tiles inward so their crowns never occlude the white line.

### Reference Blueprint & How to Adapt It

The top-left ring of segmented ponds in the reference island plan below is a proven layout for Pond Auto-Fishing (you can import the full blueprint card into [PetitMaker](https://petitmaker.com.cn/) via its embedded glyph to inspect it tile by tile):

![Top-left ring-pond region of the reference blueprint](../../../images/pond-fishing/blueprint-pond-crop.png)

![Full reference blueprint card with embedded PETITGLYPH import code](../../../images/pond-fishing/blueprint-card.png)

To adapt this layout for smooth automated runs, make one quick adjustment:

1. Pave a one-tile-wide white-line loop (Tilled Soil Road + "Green Field" print) right against the inner edge of the top-left ring of segmented ponds, using stepped Z-bends across the four angled corners.
2. **Swap the trees sitting beside the track with the shrubs two tiles inward** so tree crowns never occlude the white line in top-down view.
3. In practice, any pondside track runs reliably as long as **nothing beside the pond blocks the track** (such as overhanging tree crowns or bright white furniture).

## Terrain & Automatic Adaptations

![1-tile sunken pond, grass land bridge divider, and standard pond](../../../images/pond-fishing/sunken-bridge-en.png)

- **Shoreline Air-Wall Approach**: steps toward the water until touching the bank air-wall before casting so distant shadows stay in range, then returns to the white line after reeling in.
- **1-Tile Sunken Ponds (A)**: supported out of the box. When casting upward over a sunken pond's edge where the bank grass occludes the reticle, the task sweeps upward automatically until the landing circle is exposed.
- **Grass Land-Bridge Separation (B)**: verifies that the water path from the bank to the fish shadow is continuous, preventing casts across land dividers between separate ponds.
- **Real Bobber Escape & Recast (C)**: if a fish swims away right as the cast lands, the task tracks the real floating bobber in water, reels in within a few seconds, and recasts once in place—while preserving a generous bite window when a school of small fish gathers around the bobber. Once ripples appear around the bobber, the task ignores apparent fish departures for this cast and waits for a bite or the configured timeout. Flick casts adapt the aim deadline for ordinary targets to recent successful aims in this session, reverting to the default after a timeout. Before an early retraction, duplicate frames are ignored and a fresh frame is checked for a bite or faint nearby shadow. Only the initial landing splash is filtered. A new ring after a clear sample protects the cast immediately. If rings overlap, a fish close to the bobber can also trigger protection. Bite icon detection starts immediately. Flick casts also check for pale blue arcs between fish detections and ignore bobber candidates too far from the landing point.

## Turns, Closed Loops & Turnaround Lines

![Closed loop around a pond (recommended for endless AFK)](../../../images/pond-fishing/loop-en.png)

![Open turnaround line with Z-bend and 180-degree turnaround](../../../images/pond-fishing/turnaround-en.png)

![Z-bend following a stepped shoreline](../../../images/pond-fishing/turn-z-en.png)

> [!TIP]
> Unlike **Auto Tree Chopping** (which forbids closed loops), **Pond Auto-Fishing fully supports closed loops around a pond**. Loop the track around your pond whenever space allows; if you prefer an open bank line, keep **Route Dead-End Behavior** at the default "Turn 180° and patrol back and forth".

- **Right-angle turns & Z-bends**: handled smoothly by 2D continuous path tracking—no need to straighten irregular pond shorelines.
- **No forks**: whether closed loop or open line, never branch into T-junctions or crossroads.

## Common Mistakes

### Fork

![Fork: another road branches off the middle](../../../images/pond-fishing/mistake-fork-en.png)

The road branches and the task cannot decide which way to turn. Keep it a single line or one clean loop.

### Broken or Missing Line

![Broken line: one tile is missing the Green Field print](../../../images/pond-fishing/mistake-line-gap-en.png)

If one tile is missing the Green Field print, the task treats that tile as a dead end and turns around or stops early.

### Two-Tile-Wide Road

![Two-tile-wide road: an extra parallel strip of soil road](../../../images/pond-fishing/mistake-road-wide-en.png)

The road must be one tile wide. Extra parallel soil tiles confuse center-line tracking and shoreline return.

### Road Too Far From Pond

![Road too far from pond: stepping back 1 road tile leaves a 1.5-tile grass gap](../../../images/pond-fishing/mistake-too-far-en.png)

Because the terrain and road grids are already offset by 0.5 tiles, stepping back even one road tile leaves a 1.5-tile gap that narrows water visibility and exceeds the shoreline approach reach.

### Route Crossing a Bridge

![Route crossing a wooden bridge over water](../../../images/pond-fishing/mistake-bridge-en.png)

Wooden bridges cannot hold a continuous white line and break patrol; keep the road on solid land along the bank.

### White Furniture Beside the Road

![White furniture beside the road: a lounger mistaken for the white line](../../../images/pond-fishing/mistake-white-furniture-en.png)

White furniture such as loungers or white fences can be mistaken for the white line at night. Keep road edges clear.

### Tree Crown Blocking the Line

![Tree crown blocking the white line](../../../images/pond-fishing/mistake-tree-crown-en.png)

Trees right beside the track hide the white line in top-down view; move them two tiles inward and put low shrubs near the track instead.

### Pond Too Wide (Single Bank)

![Pond too wide to reach far-side fish from one bank](../../../images/pond-fishing/mistake-pond-wide-en.png)

When fishing from only one bank, fish more than ~5 tiles out may exceed cast range; lay a closed loop around wide ponds.

> [!WARNING]
> Golden rule: keep the pond bank and white-line track **free of anything that blocks the track**—especially tree crowns directly beside the road and bright white furniture. If an existing blueprint places trees next to the track, swapping them with shrubs two tiles inward solves it cleanly.

## Starting the Task

1. Click `+` on the top bar and select the **Pond Auto-Fishing** preset. To use an existing tab instead, choose **Add Task → Fishing, Cooking & Chopping**, then add and check **Pond Auto-Fishing**.
2. Make sure you have a fishing rod in your inventory and portable food in the quick bar.
3. In game, stand on the white line (at the start of an open line, or any straight stretch of a closed loop), turn the camera so the line runs roughly up the screen, and keep the stretch ahead clear of tree crowns.
4. Click **Start Tasks** (or press `F10`). Do not touch the mouse or keyboard afterwards.

While running, the task equips the rod, tilts into top-down view, patrols along the white line, approaches the shore whenever a fish appears, casts and reels in, and records catches under the dedicated **Pond Fishing** statistics category.

The task stops when reaching the target catch count or custom stop limit, when the no-catch timer expires, when an open line reaches its end in "Stop at dead end" mode, when the backpack is full, stamina food runs out, multiplayer vitality is exhausted, or when you click **Stop Tasks** (or press `F11`).

## Options

| Option | Default | Description |
| --- | --- | --- |
| **Target Catch Count** | `Unlimited patrol (Recommended)` | Patrols continuously until the backpack is full, food runs out, or another stop condition triggers; can also be set to 20, 50, or 100 fish. |
| **Custom Stop Condition** | `Off` | When enabled, lets you specify a custom target catch count and/or max duration (minutes); whichever is reached first stops cleanly. |
| **Interval notifications** | `Off` | When enabled, lets you configure an interval (default `30` minutes) to send periodic pond fishing progress updates through your configured external notification channels only while Pond Auto-Fishing is running; stops automatically when the task ends, fails, or is stopped manually. |
| **Stop When No Fish Are Caught** | `5 minutes` | Stops automatically if no fish is caught for the given number of minutes; set `0` to disable. |
| **Fish Shadow Priority** | `All fish shadows (Default)` | Choose between catching all fish, prioritizing golden-rim shadows, or catching golden-rim shadows only. |
| **Cast Strategy** | `Center Recheck` | Defaults to Center Recheck for steady smaller steps; can be switched to Flick Cast to move quickly toward a confirmed distant fish and wait for the reticle to settle before correcting, or the experimental Independent Calibrated Aim (Preview). To use the independent entry, manually add and run Cast Calibration (Pond) under Experimental Tasks and do not move the mouse during calibration; choose a river/pond edge without red paving or red-brick patterns, since a red background can hide the red reticle and make recognition fail. An existing complete two-axis cache is skipped; to recalibrate, first run Clear Cast-Aim Calibration Cache. The clear task must be ordered before calibration/fishing or run alone. All strategies verify the landing point before release. |
| **White-Line Patrol Model** | `4-Class Multi-Lighting v7 (Default, 480×288)` | Choose the local AI model for white-line and water segmentation: defaults to the 4-class multi-lighting v7 model (enhanced for winter snow, warm sunset, pale sandy soil, night corners, and false-positive rejection), or switch back to 4-class v6 (`480×288`) or lightweight 3-class classic v4 (`320×192` with classic white-line fusion) for lower CPU overhead or patrol comparison. |
| **Route Dead-End Behavior** | `Turn 180° and patrol back and forth (Recommended)` | Controls what happens at the end of an open line (180° turnaround or stop cleanly). Closed loops naturally follow corners forever and ignore this setting. |
| **Auto-Sprint on Patrol** | `On` | When enabled, automatically presses `Shift` to sprint on straight white-line stretches and slows down for corners, dead ends, or fish shadows; turn off to walk normally throughout the patrol. |
| **Walk Model (Experimental)** | `Off` | When on, measures the cruise speed on straights and how far each start-to-stop actually goes while patrolling, keeps learning the walk and sprint model, and estimates the character's tile position along the white line; it only observes and does not change patrolling, corners or casting. See [Walk Model (Experimental)](#walk-model-experimental). |
| **In-game Daylight (Sunrise / Sunset)** | `07:00` / `16:00` | Enter the sunrise/sunset from Weather Clock → Daylight (server time UTC+8). Keep default if unchanged; see [Setting the Daylight Hours](#setting-the-daylight-hours). |
| **Auto-Eat Food at 0 Stamina** | `On (Recommended)` | Presses `Z` to eat quick-bar food at 0 stamina; stops safely when no food remains. |
| **Log Caught Fish Names** | `On (Recommended)` | Recognizes caught species names and rarity and writes them to the dedicated Pond Fishing report. |
| **Auto-save Radiant Catch Screenshots** | `Off` | Saves one PNG per detected Radiant catch (independent of species-name logging), with a customizable folder and bottom-right UID masking (on by default). |
| **Auto-Claim Loomi Footprints** | `Off` | Periodically claims ready Loomi Footprints rewards during the run. |

### Setting the Daylight Hours

Pond Auto-Fishing relies primarily on local AI semantic segmentation for water and white-line detection, giving strong tolerance across lighting changes, while still using server-time (UTC+8) daylight color profiles as a dusk/night fallback.

- The game's default daylight is **sunrise 07:00, sunset 16:00**. If you customized Weather Clock → Daylight, enter your sunrise and sunset pair (e.g., `06:00` / `18:00`).
- Daylight changes in game take effect **after 06:00 the next day**; keep your old pair on the day you change it.
- Invalid values (day or night shorter than 6 hours, or malformed times) log a warning and fall back to `07:00` / `16:00`.

### Walk Model (Experimental)

**Walk Model (Experimental)** is off by default. When on, the pond patrol measures how far the character actually went from how the ground moved between frames, and learns the walk and sprint model from it:

- Cruise speed: a stretch walked with only W held, in one gait, from once the character has settled until the key is released, the direction changes or the gait does, usually most of a straight (after starting, or after switching between walking and sprinting, it waits a moment first); the distance over the time is that stretch's speed. The latest 20 stretches of each gait are kept, and the median of their speeds is the cruise speed.
- Starting and stopping: every start from standing to the next stop is one run, compared with the current model's prediction to keep refining the start delay, acceleration and glide after release; once stretches have set the cruise speed, runs no longer change it. Patrolling along the line, short steps up to a corner, the walk to the shore, the walk back to the line and the stop before a cast all feed the learning; an occasional run blocked by the shore air-wall or measured badly is left out so it cannot skew the model.

Floor tiles repeat every tile, so ground that moved exactly one tile looks the same as ground that did not move. The measurement only looks near the shift the model expects and compares the places a whole tile apart: where the ground has marks of its own, the picture decides; where it cannot tell, the expected tile counts. When the expectation itself is too unsure, the frame pair only tells the part short of a whole tile: every pair of a steady stretch moves at the same speed, so the whole tiles are filled in only when a single speed explains all pairs of the stretch at once; two frames close enough to move less than half a tile show the shift outright and pin that speed down. A stretch without a single speed waits to be solved together with the next one of its gait, and is not counted if it still has none at the end, so a walk of more than a tile is never recorded as a small step. Once the calibrated cruise speed is usable, the patrol takes the whole tiles from it directly. When frames after a release show the character gliding further than the model expects, the run is closed only once the frames show it standing still.

It only observes and does not change patrolling, corners or casting. It is a tool for testers tuning the model, so the run log panel shows nothing extra. Its data goes only to the log file (`debug/messages/` in the data directory); get it with **Settings → Debug → Export Logs**. While running, it records:

- One line per steady stretch: walking or sprinting, the time, the distance, how many ground shifts were measured (how many of them had their whole tiles filled in from the speed found, and whether that speed was found together with other straights), the speed, and how many stretches of that gait the profile holds and their median speed; a stretch whose keys or gait reading do not match is dropped, with a note, and a stretch put on hold for want of a single speed, or left out because it still has none at the end, gets a line too, with the speed that explains it best, the next best and how far apart they fit (12 or more makes it single).
- In **Walk Calibration (Pond)**, one line per pair of consecutive frames: how far apart they were and how long each capture took, whether each was a patrol frame or an extra near frame, whether W was held and in which gait (and whether within a steady stretch), the expected forward shift and how unsure it was (and whether that is sure enough to take the whole tiles on repeating tiles), and the shift found and its match quality (how many of the textured ground patches matched, and their median score). When the whole tiles are left open or the pair is not measured, it says why: too little ground texture; poor matches (the patches that missed scored too low, saw the pattern repeat within a tile, or landed off usable ground); matched patches that disagree; whole tiles uncertain (repeating tiles and too unsure an expectation); too low a match quality; a ground swing that does not fit the camera; or a camera turn too large or a pitch change. Two frames that look almost exactly the same are flagged as a capture that may not have refreshed.
- One line per start-to-stop run:
  - the source (patrol along the line, corner correction, shore approach, walk back to the line, stop before a cast);
  - walking or sprinting;
  - how long and how many times the key was held, marked as a short press when released before reaching cruise speed;
  - how far the character turned before setting off (from 10°), or that its facing was unknown;
  - how many ground shifts were measured;
  - the start time;
  - the measured and predicted displacement and the error, or why it is not scored (for example blocked, direction changed midway, fishing or another outside action, or the facing before the start unknown);
  - whether it was learned from.
- One line per release stop (for the early braking that comes later): the predicted glide, the measured glide and the error, or why it could not be measured.
- One line per model update.

When the task ends, it adds a summary:

- Frames processed, ground shifts measured and not measured (noting how many on repeating tiles took the expected tile, took the whole tiles from a steady stretch's speed, had them filled in once a stretch's speed was found, or were moved by a whole tile by the picture, and how many in steady stretches never had their whole tiles settled), start-to-stop runs (of which straights holding W over 1.5 seconds), runs learned and outliers left out.
- The steady stretches measured this time: per gait, how many, how long, their median speed and spread (the median deviation of the speeds from their median, as a share of the median); a second line when the profile holds earlier stretches too.
- Cruise speed, start delay, acceleration and glide distance for walking and sprinting.
- Confidence (0 to 1; below 0.5 counts as not usable), the higher of:
  - Steady stretches: 0.4 per stretch, in full at 3, so two stretches whose speeds agree give 0.8, usable; a spread up to 3% costs nothing, more lowers it, down to 0 at 15%. With only two stretches, speeds more than about 15% of their mean apart bring it below 0.5.
  - Starts and stops: from the median relative error of the latest 15 straight start-to-stop runs (turning no more than 20° on setting off).
- Start-to-stop displacement errors (measured minus predicted) by source, and release stop errors.
- The position estimate: tiles walked along the line, current tile and heading, uncertainty along the line, corners passed and returns to a known corner.
- The view: game resolution, tile size on screen and the measured tile spacing ratio.
- Frame pair diagnostics: how many near pairs and patrol pairs, their spacing, how many were measured, left open by whole tiles or not measured, and the median match quality of those measured; the reasons pairs were not measured, by count, how often two frames looked almost exactly the same, and the median and longest capture time.

The result is saved as a walk calibration profile, one per game resolution, under `config/pond_walk/` in the data directory, and learning continues from it next time; the profile also keeps the latest 20 steady stretches of each gait. The profile records the view it was learned in (resolution, camera pitched fully top-down, tile size on screen); if the camera pitch, aspect ratio or tile size differs, the old profile is not reused and a new one is built for the new view: the tile size takes some walking to measure, so pond fishing that finds it different builds the new profile when the run ends, while **Walk Calibration (Pond)** goes on from its own data alone right away. Profiles from the older calibration (whose ground shifts could be off by a whole tile) are not reused; **View Profiles** points them out, and calibration has to be run again.

To calibrate on its own first, add **Walk Calibration (Pond)** under **Add Task → Experimental Tasks** and pick its **Action**:

| Action | Description |
| --- | --- |
| `Calibrate` | Run it standing on the pond white line with the fishing rod out. It walks the line the way the pond patrol does (without fishing) and only calibrates the cruise speed of normal walking: first walking only, up to a corner or the end of the line for one straight and, after turning there, on along the next, for 2 steady stretches of walking; then, as the patrol does, it presses Shift while walking on the straights, for 2 of sprinting. Each straight gives one stretch, of no set length; if the confidence is still below 0.5 after 2 (their speeds differ too much), it walks more straights until it is usable. Until a straight's speed is pinned down, it takes one extra frame right before each patrol frame (two while sprinting), 0.08 seconds from one capture finishing to the next (the capture's own time included; an extra frame is processed only once the next one is in, so processing does not widen the gap): in so short a time the ground moves less than half a tile, so the shift shows outright even on repeating tiles and pins down the speed; after that it walks at the patrol's own pace. If a gait is still not calibrated after 6 straights (fewer than 2 stretches, or speeds that keep differing too much), it stops waiting: when walking, the task ends early; when sprinting, it skips the rest of the sprinting part (common where the straights are too short to get running). Starting and stopping are not tried out on their own: they are learned later while walking, in this task and in pond fishing. Pressing Shift while standing does not start a sprint in the game, so it only presses it while walking, and skips the sprinting part if 5 presses in a row do not start one. It takes at most about 5 minutes; do not use the keyboard or mouse meanwhile. It then saves the profile and writes each steady stretch and start-to-stop run and the same summary as above to the log file; the run log only shows the start, why it stopped early, and where the data is. |
| `View Profiles` | Writes the saved profiles (steady stretches, model parameters, confidence, error statistics and view) to the log file; the run log only says how many were written. |
| `Reset Profiles` | Deletes all walk calibration profiles so learning starts again from the defaults. |

## Troubleshooting

| Symptom | What to Do |
| --- | --- |
| Log says no white line was found under the character | Stand on the white line and rotate the camera so the line runs up the screen before starting; make sure no tree crown hides the line ahead. |
| Turns around or stops halfway | Check whether a tile is missing the Green Field print, was paved two tiles wide, or is hidden by tree crowns or furniture. |
| Sees fish shadows but does not cast or falls short | Make sure the white line is paved right against the pond edge (the natural 0.5-tile offset, without stepping back extra tiles) and loop around wide ponds. |
| Issues near bridges or grass dividers | Do not run the white line over wooden bridges; grass land bridges between adjacent ponds are separated automatically. |
| Occasional white-line loss at dusk or night | Verify **In-game Daylight** matches your Weather Clock setting and remove bright white furniture beside the track. |
| Missed fish, bank snags, or wrong turns | Enable **Developer Mode** under **Settings → Debug**, reproduce once, and send the bundle from **Settings → Debug → Export Logs**. |

## Pre-Flight Checklist

- [ ] Every road tile is Tilled Soil Road, one tile wide, unbroken, with no forks (either a closed loop or an open turnaround line).
- [ ] Every road tile is printed with Green Field so the white line connects cleanly through corners and Z-bends.
- [ ] The white line is paved right against the pond bank (natural 0.5-tile grass offset, no extra pullback), never crosses wooden bridges, and wide ponds use a closed loop.
- [ ] Nothing beside the pond blocks the track (trees beside the road shifted inward or swapped with low shrubs; no white furniture).
- [ ] A fishing rod is in the inventory and portable food is in the quick bar.
- [ ] Before starting, stand on the white line with the camera facing roughly along the line (line running up the screen).
