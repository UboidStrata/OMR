# Using OMR

Run from the repository root after the [quickstart](../README.md#quickstart).
The examples use the repository's `.venv/bin/python`.

## Select what changes in an experiment

The default is the existing repaired OMR policy. A profile is a JSON override for the same engine.

| Profile | Mechanism |
| --- | --- |
| `reference` | Repaired OMR reference configuration |
| `hybrid_pursuit` | Native Pure Pursuit with a bounded, checked regulated fallback after a chord veto |
| `selective_continuation` | Graded response to slip, permitting measured progress with caution |
| `adaptive_recovery` | Return-anchor time estimates, firm reverse checkpoints, and bounded execution |
| `forecast_observer` | Records predictions while leaving actuation and decisions to the reference |
| `current_mobility` and `predictive_mobility` | Matched current-only and transition-aware forecasts with the same intervention options |
| `matched_probe_cap` and `active_probe` | Same probe admission and speed cap, with forecast-dependent early exit in the active arm |

Run a profile with `run --profile NAME`. `--cfg-file PATH` loads a JSON override directly, and `--cfg` applies final overrides. Use separate prefixes for independent runs.

```bash
PY=.venv/bin/python
"$PY" -m omr run --profile forecast_observer --seed 101 --save-traces \
  --out results/forecast-observer
```

## Matched comparisons

A design freezes world identity, separate sensor seeds, policies, profiles, physics, horizon, and source provenance. Design costs zero missions. To check observer passivity and compare current-only and transition-aware interventions on one saved terrain, the following design schedules **four missions**.

```bash
"$PY" -m omr compare design --group mobility_prediction --missions 0 \
  --contact-mode wheels --out results/prediction-pair
"$PY" -m omr compare run --design results/prediction-pair/design.json --workers 1 \
  --save-traces
"$PY" -m omr compare report --design results/prediction-pair/design.json
```

A larger bank costs cases times profiles times strategies. Use `--group mobility_recovery` for the selective-continuation and adaptive-recovery comparison, or `--group mobility_probe` for probe controls. The experiment reports record safe completions, failures, and matched outcomes. Independent qualification requires a separate, frozen holdout.

## Terrain scouting

For alternating north and south sand crossings on one heterogeneous map, use
`python -m omr escape heterogeneous-sweep --out results/heterogeneous_sweep_03`.
See [the sweep guide](COMBINED_ESCAPE.md#heterogeneous-sand-sweep).

For a single out-and-back with position, simulated time and wheel-work plots,
use `python -m omr escape out-and-back --out results/out_and_back_firm_01` in the
project environment. See [Combined Escape](COMBINED_ESCAPE.md#simple-out-and-back)
for the hidden-sand option and outputs.

For one continuous eight-leg episode and the associated recovery acceptance cases, see [Combined Escape](COMBINED_ESCAPE.md). The existing profiling command schedules separate traverses.

A finite plan uses the same scout passes before comparing delivery with and without retained qualified contact evidence. With one world, two scout passes, and one delivery repeat, the default pair costs **four missions**. Create the plan first, inspect its routes, and then run the plan.

```bash
"$PY" -m omr profile plan --scout-passes 2 --delivery-repeats 1 \
  --out results/contact-memory
"$PY" -m omr profile run --plan results/contact-memory/design.json --workers 1
"$PY" -m omr profile report --plan results/contact-memory/design.json
```

## Supporting tools

- `benchmark` compares saved-suite outcomes to the compact reference record. Use `--reference none` to report only the new run.
- `report` generates standalone HTML from saved outcomes. `observe` provides the AVLite integration and `video` reproduces an exact case.
- `configure` and `checkpoint` expose parameter search and qualification stages. Use `--help` before scheduling a bank.
- Learning uses its own environment under `learning/`. Install its CPU or CUDA dependencies using that directory's `pyproject.toml` and lock before running `learn` and `evaluate-learning` from the repository root.
