# Combined Escape

## Plan

1. Verify the frozen terrain and exact northeast replay inputs. Run deterministic tests for the swept footprint, braking, gate state, contact scoring and trace passivity.
2. Run the northeast pair and the blocked-pivot case. Use the first veto, attempted alternatives and actual body contacts to establish why the rover stopped or got through.
3. Run the shorter terrain controls, then the eight-leg mission. Package the original results and first-failure evidence before changing any settings.

This is an opt-in simulation study. The rover uses the existing OMR policy, strategic return and mobility recovery in one continuous episode. The departure supervisor screens the measured coast-to-stop and requested motion against the observed footprint, then tries bounded alternatives when the route cannot be executed. It classifies missing observation, blocked geometry, and map boundary separately. A predicted footprint veto and a loaded PyBullet chassis contact are different measurements.

## Install the overlay

Extract the ZIP **into the root of the December 8 `OMR_Clean` release**, where `omr/`, `configs/` and `pyproject.toml` already exist. Merge the folders and replace the listed integration files. The archive roots match the repository roots. It contains the approved terrain and northeast input data. It uses the repository's existing locked environment. If creating that environment for the first time, use `uv sync --locked --python 3.11`.

From the clean repo root, use `.venv/bin/python` for all commands below in Linux or WSL.

## Test in this order

**0 native missions. Verify the inputs and state rules before enabling physics.**

```bash
.venv/bin/python -m omr escape check
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m omr escape plan --out results/escape_01
```

The frozen eight-case design lives in **`results/escape_01/design.json`**. The preflight reports static reachability on the fixture and a kinematic blocked-pivot witness. The test suite includes a scripted stepping fixture that verifies the same outputs and command stream across the four trace settings. It does not exercise PyBullet traction or stopping on this terrain.

**3 native missions. Establish the historical baseline and find the first execution failure, if any.**

```bash
.venv/bin/python -m omr escape run --out results/escape_01 --case 1 --case 2 --case 4
```

| Case | Evidence to check |
|---|---|
| 1 · Northeast baseline | Whether the current clean code reproduces the archived first veto at 0.1 s and halt at 4.2 s with the same world, initial heading, sensor seed and 500 prior contacts. A divergence needs review before a historical causal claim. |
| 2 · Northeast candidate | A real checked escape and a safe arrival at the original goal. `initial_body_contact_review` means the settled pose already has loaded non-wheel contact. Keep the pair for review. |
| 4 · Blocked pivot | A rejected observed blocked maneuver followed by an accepted checked departure and a safe goal. The predeclared variant uses `u_turn`, seed 1917003, pose `(-5.75, 2.75, -0.35)` in m and rad. The offline witness is a blocked 1.26-rad pivot and a clear 0.24 m/s arc with a braking tail. |

**4 native missions. Check retention, moderate progress, severe avoidance and bounded stopping.**

```bash
.venv/bin/python -m omr escape run --out results/escape_01 --case 3 --case 5 --case 6 --case 8
```

Case 3 is the firm retention control. Case 5 requires qualified forward passage through the capped sand window. Case 6 requires a safe goal with no critical exposure when the direct route intersects severe hidden sand. Case 8 requires a stable, bounded stop or withdrawal with zero critical exposure or body collisions. It scores zero mission wins. A safe run where no probe engages is evidence for the mission outcome only. Probe attribution needs a separate matched comparator.

**1 native mission. Run the long acceptance case after the shorter checks.**

```bash
.venv/bin/python -m omr escape run --out results/escape_01 --case 7
```

Require **8 driven legs, 16 ordered gate passes, two distinct qualified forward-contact cells per gate**, no critical ticks or chassis collisions, and completion within 900 simulated seconds. Each leg is capped at 160 s. Check the map and the time/work plots against traveled distance. Six windows are firm. The result reports unique qualified sand cells separately.

A command returning exit code 1 can have useful recorded results. Completed cases are reused on subsequent commands against the same frozen design. `run --all` selects all eight explicitly. The two trace options default on. For a separate trace experiment, freeze a new directory with `plan --no-data-trace` or `plan --no-diagnostic-trace`. The eight-leg acceptance requires both.

## Send the results back

Run this even if a case fails or the batch is incomplete.

```bash
.venv/bin/python -m omr escape pack --out results/escape_01 --zip results/escape_01_review.zip
```

Upload **`results/escape_01_review.zip`**. It includes the frozen design, offline checks, summary, outcomes, plots, compressed pose/work and contact samples, diagnostics, and bounded failure snapshots when available. The ZIP command writes a new file and preserves the result directory. Use a fresh archive filename when sending a later update.

## Safety evidence and current limits

The candidate screens stopping with 0.3 s of latency, assumed longitudinal and angular deceleration of 0.4 m/s² and 1.0 rad/s², and a 0.20 m margin plus lateral allowance. These are simulator design assumptions. The run records observed stopping excursions. Probing is capped at 0.6 m/s and begins braking before the 1 m / 2 s limit using the same model and a revalidated firm return. The finite candidate set conservatively stops if observed space and checked alternatives run out.

Positive work is mechanical shaft work in J. Pre-contact profiles and post-step pose/work rows have distinct timestamps. The legacy center-point evaluator remains available alongside the opt-in body-contact score. Simulation success cannot establish that real terrain, sensors, actuators or braking meet these bounds.

The release was exercised with offline unit and fixture checks. The pinned Python 3.11 and PyBullet environment was unavailable on the packaging host. Native acceptance remains to be measured in your prepared environment.
