# Experiment evidence

The evidence edition adds `evidence/` to the same repository. Each directory contains the result tables or recordings for one study. The samples are completed experiment records. Running the source produces new results separately.

| Evidence directory | What it supports |
| --- | --- |
| `01-terrain-bank/` | 60 distinct maps, 12 per level. Includes geometry checks, areas, exact crossing mission definitions and the 60-map outcomes. The escape-aware profile qualified on 45 of 60 missions. |
| `02-navigation-profiles/` | Paired Graded Continue and comparison profiles. Graded Continue qualified on 41/48 versus 39/48 for the escape-aware profile, with 223 versus 364 critical ticks. It qualified on 12/12 in the original Level 4 bank. |
| `03-matched-nav2/` | The matched Level 3–4 bank, 24 missions per method. OMR-B and Graded Continue each qualified on 20/24 versus 16/24 for speed-matched Nav2. On Level 3 it was 11/12, 8/12 and 4/12. On Level 4 it was 9/12, 12/12 and 12/12. |
| `04-roaming-levels1-4/` | Exploration protocol and selected held-out Level 4 cases. The run summary reports 864 explorations and 192 held-out episodes. The attached paired outcomes cover L4_03 and L4_12. |
| `05-roaming-level5/` | Per-mission outcomes, immutable case definitions, coverage curves, route decisions and frozen memory. Mean direct coverage grew from 25.48% to 67.29%. Ten of 12 held-out missions qualified using memory-seeded online fallback. Endpoint support prevented all 12 frozen-route searches. |
| `06-four-pass-profiling/` | Recorded continuous sweep with synchronized pose, time and work, contact samples, metrics and the plotted trajectory. The rover covered 251.70 m in 191.2 s, measured traction in 379 cells and recorded zero critical ticks. |
| `07-mobility-prediction/` | Controlled traction and transition-prediction evaluation tables. The transition predictor achieved 95.49% loss recall on 210 fresh trials at the declared forecast horizon. |
| `09-core-evaluations/` | Primary seen/withheld benchmark, controlled contact-memory delivery costs and physical-recovery diagnostics reported in the paper. Includes published summaries and figures. |
| `08-replay-fixtures/` | Supplemental files for targeted regression and reproduction studies. |

## Interpreting the comparisons

The matched Nav2 test and the original Level 4 bank have different endpoints and methods. Keep their denominators separate. The L4_03 frozen route took 37.5 s versus 50.6 s with ordinary navigation (25.9% less time). On L4_12 the frozen route qualified in 48.0 s while ordinary navigation failed. Both frozen routes finished without reverse commands. These are selected matched cases.

Level 5 measures held-out navigation with retained observations and online fallback. It needs a same-endpoint cleared-memory arm to isolate the effect of memory. The separate mobility predictor measures forecast discrimination, including stable slow situations. Its recall does not establish a navigation gain.

Published headline figures can be derived from the included study tables and charts. Full Level 1–4 episode files and raw prediction-training trials were not part of the supplied results.
