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
| **Camera Turn Calibration (Experimental)** | `Off` | When on, the patrol turns at the camera speed measured by the Camera Turn Calibration task from the first corner on, and refines the calibration from its own standing turns at the end of each run. Run the calibration task once first; see [Camera Turn Calibration (Experimental)](#camera-turn-calibration-experimental). When off, nothing changes. |
| **Patrol Pathing Experiments** | `Off` | Experimental: early braking, corner pre-turns and sprint hold can each be switched on; they rely on the walk calibration and [Camera Turn Calibration (Experimental)](#camera-turn-calibration-experimental), and without a calibration they need the task fails at the start, saying where to add it; see [Patrol Pathing Experiments](#patrol-pathing-experiments). With all three off it is the same as switching this off. |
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

### Camera Turn Calibration (Experimental)

To turn in place at a corner, the patrol needs to know how many mouse counts turn the camera by one degree. By default every run measures this afresh: the first few corners are turned in small steps, and only once it is measured does the patrol turn most of a corner in one move. With Camera Turn Calibration (Experimental) on, the patrol turns at a calibrated value from the first corner on.

1. Under Experimental Tasks, add Camera Turn Calibration and run it once on its own. Before running, stand the character in the middle of a straight stretch of the pond white line, at least two tiles from a corner and clear of tree crowns. At the top-down view the camera turns in place one full turn, then back and forth through 90°, 180° and 360° at the measured value as a check, and finally back to where it started, about 20 seconds in all; do not move the mouse meanwhile.
2. The log reports the counts per degree, the confidence, and how far turns of ±90°, ±180° and ±360° at the calibrated value end from the white line's direction. The result is saved per game resolution under `config/camera_yaw/`.
3. Turn on Camera Turn Calibration (Experimental) in the Pond Auto-Fishing options. At every start the log shows the calibration for the current resolution: its counts per degree, confidence, check-turn deviation, how many times it has been refined and when it was made. When it cannot be used (no calibration for this resolution yet, changed system pointer settings, too low a confidence) the log says why, and that run uses the speed the patrol measures itself (with the corner pre-turns of Patrol Pathing Experiments on, the run does not start instead; see [Patrol Pathing Experiments](#patrol-pathing-experiments)).

- At the end of each run, the patrol's standing turns made on the white line refine the calibration robustly: by at most 1% per run and never more than 3% from the calibrated value, with stray readings dropped. Nothing changes while a cast is being aimed.
- If a run's turns clearly disagree with the calibration (for example after changing the in-game camera sensitivity), the log says so, that run uses the speed the patrol measures itself, and the calibration is not updated.
- Run Camera Turn Calibration again after changing the game resolution, the in-game camera sensitivity or the system pointer speed; the new result replaces the old one. Clear Camera Turn Calibration deletes the calibration for every resolution.
- Cast aiming does not use this calibration: aiming moves the reticle on screen and does not turn the camera. Independent Calibrated Aim (Preview) keeps using the results of the Cast Calibration tasks.

### Patrol Pathing Experiments

Patrol Pathing Experiments is off by default; once on, the three strategies below can each be switched on. They predict where the character is about to be from the speed, slide after letting go and frame delay measured by the walk calibration; corner pre-turns also convert turn angles with [Camera Turn Calibration (Experimental)](#camera-turn-calibration-experimental). Prepare the calibrations first:

1. All three need the walk calibration: in Add Task, under Experimental Tasks, add Walk Calibration (Pond) and run it once holding the fishing rod on the pond's white line (Action: Calibrate), then turn on Walk Model (Experimental) in the Pond Auto-Fishing options.
2. Corner pre-turns also need Camera Turn Calibration: add Camera Turn Calibration from the same group and run it once (see [Camera Turn Calibration (Experimental)](#camera-turn-calibration-experimental)), then turn on Camera Turn Calibration (Experimental).

When a strategy that is on lacks a calibration it needs (none made yet, or its option off), Pond Auto-Fishing fails right at the start and the log says what is missing and which task to add where, rather than quietly patrolling the usual way. While a calibration is there but not confident enough yet, the strategies that need it stay inactive and the patrol keeps its usual behavior (the parts of sprint hold that do not need the walk calibration still work; see the table); the patrol keeps learning as it walks, and they switch on by themselves once it is confident.

| Sub-option | What it does | Falls back |
| --- | --- | --- |
| **Early Braking** | Releases `W` early as a fish shadow is about to come into cast range or a square corner draws near, so the slide ends inside the range or at the corner, with at most one small extra step afterwards. | On a delayed frame (for example one taken again after a popup) or while the walk model is not confident yet, stops when a fish is in range and stops before a corner to tap on, as before. |
| **Corner Pre-Turn** | Turns part of the way toward the inside before the corner (by default 45° for a square corner and 25° for a 45° bend, set in Pre-Turn Angles), cuts across, then turns again to line up with the next stretch of line, holding `W` throughout. How it corners at sprint is set by Cornering, see below. | Turns in place at the corner as before when the bend angle is unclear, the character is off the line, or it just came back from fishing or a popup; a kind of bend that failed 2 of its last 4 pre-turns goes back to turning in place for the rest of the run; when the camera keeps turning more than 10% off Camera Turn Calibration (say, after changing the in-game camera sensitivity), pre-turns and that calibration are dropped for the rest of the run, and the log asks you to run Camera Turn Calibration again; when a pre-turn ends off the line, it walks back the way it came (undoing both turns) and takes that bend at a walk. |
| **Sprint Hold** | No longer drops out of sprint as soon as a fish shadow shows up: switches to walking only when a fish is about to come into cast range too soon to stop from a sprint; fish too far from the path or across land do not affect sprinting. A reason to leave sprint that shows on one frame only (a misread fish shadow, the line's angle just past the sprinting range, the line dropping out briefly on a long straight) is checked on one more frame of sprinting first, and leaves sprint only if it shows again. | While the walk model is not confident yet, fish too far from the path or across land still do not affect sprinting and any other fish switches to walking as before; of the reasons that show on one frame only, just the line's angle is checked on one more frame, and only with the line running on far ahead, while a misread fish or the line dropping out leaves sprint at once. Leaves at once when the walk model says one more frame would not leave room to slow down; when checking a frame later led to trouble (the line not found again, a fish in cast range while still sprinting) in 2 of the last 4 times, leaves at once for the rest of the run. |

Each early brake compares the predicted and actual stopping point to keep correcting the input latency; corner pre-turns learn the timing and correction of the second turn separately for square, 45-degree and other bends, walking and sprinting: coming out to the outside of the next stretch means the second turn came late, so it comes earlier on the cut next time, and later after coming out to the inside; the first turn only comes earlier after a sprint corner ran off the line; sprint hold counts early exits with no fish to cast at and late exits that overshoot, and adjusts its margin. Outlier samples are not used directly; only several in a row count as a changed setup and restart the learning. After Camera Turn Calibration is run again and its counts per degree change by more than 5%, the pre-turn timing and corrections are learned again too. What is learned is kept per game view size under `config/pond_anticipation/`, and the log sums up each run at the end.

**Cornering** sets how bends are taken at sprint:

- **Walk Through Corners** (default): at sprint speed the corner comes into view too late for a full pre-turn more often than not; the patrol then drops to walking for the bend (without stopping).
- **Corners Are Where It's Won**: stays on `Shift` into the bend and cuts it tight even without room for a full pre-turn. If it comes out short of the next stretch, it turns the rest on the run with `W` held; if it runs off the line, it walks back the way it came, takes that bend at a walk, and makes later sprint corners turn earlier. After 2 run-offs in the last 4 sprint corners of a run, it goes back to walking through corners. At concave corners the invisible wall at the pond's edge usually makes the character slide along it; convex corners are where it can run off the line.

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
