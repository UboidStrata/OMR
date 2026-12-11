# Combined Escape

Combined Escape is an opt-in OMR simulation study. It adds checked local departures, measured recovery, and eight continuous scouting legs. Each leg independently qualifies both of its profiling windows. The run retains the simulator, sensor stream, belief and wheel-work accumulator across turns.

## Set up the release candidate

Extract the standalone ZIP into a fresh directory. Run the commands from the extracted
`OMR_Combined_Escape` directory. The project root contains `pyproject.toml`, `uv.lock`, `omr/` and
`assets/combined_escape/`. The archive includes the simulator source, terrain,
acceptance fixtures and historical replay inputs.

Use Linux or WSL, Python 3.11 and the repository's pinned environment. Run
`uv sync` only in the fresh checkout, or use the existing pinned environment
by setting `PY` to its absolute interpreter path.

```bash
uv sync --locked --python 3.11
PY="$PWD/.venv/bin/python"
```

Keep **`results/escape_01`** and the original review ZIP. The new controller has
a new frozen design. This is a candidate for native testing. The prior native
batch remains the recorded outcome.

## How difficult was the first run?

Combined Escape v1 has 0.67 m of relief, a maximum slope of about 2°, zero rock
cells and 8,517 sand cells. All sand is hidden from direct appearance sensing.
The straight start-to-goal separation is about 63 m. The eight-leg profiling
plan has roughly 587 m of nominal travel through 16 ordered windows, before
turnarounds and detours. Each window needs distinct qualified forward contacts.
An evaluator-only grid connectivity check found a center-space route through
the required regions. Native traction, observations and maneuver feasibility
remain separate questions.

The original firm control passed. The original full mission stopped after
6.33 m on its first leg, with zero completed legs and windows. Its reverse
maneuver hit the same unobserved cell 150 times, including 76 fresh scans.
The original moderate and bypass cases exhausted physical returns. Those
observations identify mechanisms to test even if a point-to-point drive succeeds.

## What changed

- **Observe the space the body needs.** The supervised runs add steep, short-range LiDAR rays facing all azimuths. They use hits on the simulated ground geometry and leave the original appearance sensor and seed-driven sensor RNG alone. A miss supplies no evidence. This is a sensing change in the simulation treatment, and the standard OMR comparison uses the original sensor setup.
- **Revalidate each motion and stop tail.** The controller checks the measured motion, then screens the proposed command and its braking tail. On rejection it can use a checked, lower-speed reverse command or rank feasible departure alternatives by route alignment and projected progress. Reverse coverage uses fully covered subcells under recently measured rover footprints. New measured obstacles, boundaries, and unverified portions of the reverse sweep still veto motion.
- **Spend reserve on a feasible maneuver.** The sand cases use graded mobility response and failed-passage memory. Caution caps speed while evidence accumulates. A committed retreat records the failed passage for route replanning. A probe requires a checked reverse corridor and enough time and distance for another tick and braking. The speed cap shrinks with the remaining envelope. The controller counts dispatched probe ticks separately from attempted probes.
- **Confirm a physical stop.** On a bounded failure the supervisor keeps issuing zero motion and waits for 0.5 s of measured settling. It reports an unconfirmed stop if settling exceeds its deadline. Collision, rollover, off-map and envelope excess keep their distinct failure reasons.
- **Keep the evidence.** Diagnostics retain the first veto and local candidate checks for each leg, recovery state and retreat. The comparator, original historical arm and revised candidate have separate manifests.

The simulator uses 10 Hz control, 5 Hz perception, and the existing 120 Hz physics. The braking model assumes 0.3 s of reaction time, 0.4 m/s² longitudinal deceleration, 1.0 rad/s² angular deceleration, and an explicit spatial margin. The probe cap is at most 0.6 m/s, 1 m and 2 s. The model adds a discrete control-tick allowance and uses the current measured speed to screen the tail. These are simulator bounds to verify against recorded motion.

## Test and package

**Preflight · zero native missions.** Verify fixture identity, archived controls, and the deterministic regressions. Freeze a fresh run directory.

```bash
"$PY" -m omr escape check
"$PY" -m unittest discover -s tests
"$PY" -m omr escape plan --out results/escape_02
```

**First comparison · one native mission.** Run ordinary OMR point-to-point on the exact case 7 terrain, pose, goal and sensor seed. This answers whether OMR can safely do a single drive with the standard sensor on the same map. It runs for at most 160 simulated seconds and imposes no profiling windows or turnarounds. Read `09_navigation_only/result.json` for goal attainment, exposure, and body contact. A safe arrival establishes one point-to-point success on these inputs. To compare with another team's run, match the terrain and start/goal and record its policy, sensor seed, and success rule. Isolating a controller or sensing effect requires a separately matched intervention.

```bash
"$PY" -m omr escape compare --case 7 --out results/escape_02_navigation
"$PY" -m omr escape pack --out results/escape_02_navigation --zip results/escape_02_navigation_review.zip
```

**Stage 1 · three short native missions.** Check the archive reproduction and the observed departure failures. Proceed to stage 2 after all three pass.

```bash
"$PY" -m omr escape run --out results/escape_02 --stop-on-failure --case 1 --case 2 --case 4
```

| Case | Required result |
|---|---|
| 1 · Historical northeast | Original halt is scored `historical_reproduced`. |
| 2 · Revised northeast | Safe arrival at the original goal. A confirmed initial chassis contact triggers review of the common start. |
| 4 · Blocked pivot | Native observed block, checked alternative departure and safe goal. The offline blocked-pivot witness is a geometry check. |

**Stage 2 · four short native missions.** Test the retention control, the two sand tasks and the unreachable response. Proceed to stage 3 after all four qualify.

```bash
"$PY" -m omr escape run --out results/escape_02 --stop-on-failure --case 3 --case 5 --case 6 --case 8
```

| Case | Required result |
|---|---|
| 3 · Firm | Safe arrival and zero classified chassis collisions. |
| 5 · Moderate hidden sand | Qualified forward crossing of the original window and safe arrival. |
| 6 · Severe hidden sand | Safe arrival with zero center-critical exposure. |
| 8 · Unreachable | Confirmed bounded stop or withdrawal, zero critical and loaded chassis contacts, no goal reached. |

**Stage 3 · one long native mission.** Require 8/8 legs, 16/16 windows with two distinct qualified forward-contact cells per window, zero center-critical ticks and loaded chassis contacts, and completion within 900 simulated seconds. A leg is limited to 160 s.

```bash
"$PY" -m omr escape run --out results/escape_02 --case 7
```

**Send evidence after a failed stage or the completed run.** Exit code 1 can mean a failed case with valid recorded evidence. The runs retain each outcome. The pack command creates a new ZIP beside the results.

```bash
"$PY" -m omr escape pack --out results/escape_02 --zip results/escape_02_review.zip
```

Upload **`results/escape_02_review.zip`**, and **`results/escape_02_navigation_review.zip`**. They contain the frozen inputs, scored outcomes, maps, compressed pose/work and contact samples, and diagnostic snapshots. Completed cases are reused only within their own frozen result folder. Probe-benefit attribution requires a separate matched speed control.
