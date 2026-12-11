# Architecture

The simulator advances wheel dynamics at 120 Hz. Control and proprioception run at 10 Hz, and range and synthetic terrain-appearance sensing run at 5 Hz. Ground-truth terrain drives simulation and evaluation. Navigation consumes observations and its belief map.

1. **Belief** — Range and appearance update geometry and terrain estimates. Qualified forward motion adds local slip evidence.
2. **Route supervision** — The planner searches the grid using time and terrain risk. The CUSUM monitor tests the committed route's slip, attitude and map-cost predictions. Revision starts from the current pose. Strategic return evaluates a reverse leg to a driven waypoint and a feasible onward route.
3. **Tracking and recovery** — The controller checks outgoing motion against geometry and progress. The mobility guard can independently retreat to recover traction. Physical retreat can occur without a strategic return.
4. **Persistent evidence** — Terrain-bank roaming stores observations across relocations. The Level 1–4 protocol allows local inference. The Level 5 protocol admits directly observed evidence only and records whether a final mission used a supported frozen route or online fallback.
5. **Mobility prediction** — Controlled trials distinguish stable slow driving from deteriorating progress. The transition study labels future loss of mobility, scores a 0.6 s predictor and reports onset recall, false alarms and calibration. Predictive navigation and probing are separate opt-in studies.

## Where to make changes

| Location | Responsibility |
| --- | --- |
| `omr/` | Main simulation, belief, monitoring, planning and action selection. Also contains four-pass profiling and common trace/reporting tools. |
| `configs/`, `assets/` | Tunable settings, shared Husky model and small regression inputs. |
| `studies/terrain/` | The 60 maps, mission generator, graded continuation, roaming and matched OMR/Nav2 and mobility experiments. |
| `studies/terrain/runtime/` | Benchmark decision and wheel-physics implementations used in isolated workers so the published study settings remain reproducible. |
| `tests/` | Main runtime contracts and regression tests. |

The terrain-bank profiles run together on the benchmark runtime. It shares the Husky assets with the main runtime. Keeping this boundary allows the latest four-pass and recovery work to keep its current behavior while the benchmark profiles preserve their controller, physics and decision semantics. Case identities and resolved settings are recorded for audit and resume.

The friction-and-drag sand model is suitable for comparative simulation studies. Hardware deployment requires separate calibration and validation.
