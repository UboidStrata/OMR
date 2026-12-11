# Comprehensive repeated-world OMR benchmark (v1)

**Start here.** Use `comprehensive.py`, not the older `literature_mechanisms.py` or `benchmark.py` entry points. This package preserves the corrected clearance implementation from `OMR_Literature_Clearance_Quick.zip`, whose 20 live diagnostic missions the user previously ran. Frozen OMR-B, native matched Reactive, and native ROS 2 Jazzy Nav2 remain unchanged. The new orchestration, training-model selection, repeated-case construction, cache verification, and statistical reports have offline tests but have not yet executed live physics/ROS here.

## Scope and fidelity

There are nine frozen final configurations: OMR-B, native matched Reactive, independently mapped native Nav2, shared-belief native Nav2, and one selected variant of each of TravSUITE-inspired, EVORA-inspired, WayFAST-inspired, SALON-inspired and STEP-inspired. These last five are **reduced mechanism baselines, not the original published systems**. The original fidelity document (`README_MECHANISMS.md`) describes the substantial omissions; its old geometry and campaign-count descriptions are superseded by `README_CLEARANCE.md` and this document. Do not claim superiority to the original papers. OMR-B is the previously selected strong existing OMR architecture, not a proven globally optimal architecture.

The clearance-corrected adapted code retains the circumscribed body radius, swept segment checks, current observation map and additional motion uncertainty checks. The most recent 20-run diagnostic reduced rock-cell exposure but did not eliminate it. The remaining unobserved-rock/mapping limitation has not been resolved here. It is a limitation of the common independent observation mapping and may affect several methods. No extra oracle inputs or ground-truth obstacle mask are used. This package freezes this version, records first critical/terminal context for every unsuccessful episode and exposes missing observed-clearance evidence rather than inventing a cause. The five adapted controllers share common engineering layers; this is not a comparison of fully distinct native perception/planning systems. The original production paper implementations remain outside scope. Historical tuning and compute parity are not established.

## Prespecified split and budget (default)

| Stage | World seeds | Conditions | Repeats | Configurations | New episodes |
|---|---|---:|---:|---:|---:|
| Expanded measured experience collection | 22081000–22081005 | 17 | 1 | 1 collector | 102 |
| Learning validation | 22181000–22181001 | 17 | 1 | 1 collector | 34 |
| Seen configuration selection | 5081000, 5081001 | 17 | 1 | 20 | 680 |
| Seen frozen evaluation | 5081000, 5081001, 12081000–12081002 | 17 | 3 | 9 | 2,295 |
| Unseen frozen evaluation | 23081000–23081024 | 17 | 3 | 9 | 11,475 |
| Total | | | | | **14,586** |

Eight ROS costmap probes and two native profile preflight checks are not navigation episodes. The 40 nominal/visible-large-patch pilot episodes are part of the 680 selection episodes and are reused, not counted twice. Training/validation collections are not scored competitor missions. Each final competitor has 255 seen and 1,275 unseen missions, or 1,530 final missions. A world seed block contains all 17 conditions; visible and concealed variants can share physical terrain. Accordingly there are 25 independent unseen seed blocks, 425 condition/layout pairs, and 1,275 repeated mission cases per method, not 1,275 independent terrain samples. The repeats use the same geometry/hidden mask with distinct sensor RNG seeds and stochastic adapted control RNG seeds, not exact bit-for-bit reruns of the same noise. Identical physical visible/hidden twins share the corresponding seed to facilitate paired comparisons. All algorithms face the same case and seed; later observations diverge legitimately when paths diverge. Method execution order is shuffled deterministically per case before any outcomes are known. Source, environment, model, profiles, split, identities and case count are frozen. The unused test bank is generated only after model and configuration selection, and checked for numeric seed/physical-hash overlap against all available archived banks and new training/validation/seen layouts. No claim of novel terrain-domain transfer: these are unseen layouts of the same established procedural families, not real-world validation or new sensor physics.

### All 17 conditions

- Canonical: nominal visible; short strip visible/hidden; large patch visible/hidden.
- Stress: firm crest; mild shortcut; severe hidden; heterogeneous; offset core; U-turn.
- Severity ladder: narrow mild; wide mild; hidden mild; narrow moderate; visible severe; hidden severe.

Every condition receives the same number of seed blocks and repeats. No cherry-picked easy-case deletion, no stopping an individual completed failed mission from counting, no selecting a different method on each terrain with evaluator labels. Seen results are explicitly descriptive: two of five world seeds are used to choose competing configurations and all five have been studied previously. New sensor noise on seen terrain does not make it unseen. Report the development/calibration origins separately (`seen/by_seen_origin.csv`).

## Preparation, training and selection

The expanded collector uses the corrected geometry code and records past commanded motion and current measured response. All five adapted methods receive the same measured feature/target data, never true terrain softness or ground-truth traction labels. The archived pilot model (3,262 measured samples from 34 previous training episodes) remains a candidate. A newly fitted ridge/categorical model from six new training seeds competes against it on two separate collector-validation seeds. Select exactly one shared model by minimum mean RMSE normalized by fixed target ranges [1,1.2,1,2] plus 0.5 times the categorical traction Brier score. This is a declared predictive validation heuristic on the collector's experienced distribution, not proof of universally calibrated terrain prediction. Minimum firm and soft observed-feature coverage is checked in both banks; sparse feature bins and prediction errors are reported. If the archived model scores better it is used unchanged; no test navigation results enter model selection. Online SALON-style weight updates are reset every mission. No cross-mission adaptation on evaluation cases. Original model SHA, sample identities, source and chosen model are recorded. The archive does not contain all original pilot training samples; expanded training is a separate fit, not an asserted merged fit.

20 selection configurations: OMR-B and matched Reactive frozen; eight native Nav2 profiles (four independent and four shared); two risk/tail variants per literature-inspired family. One Nav2 profile from each family and one profile per adapted family are frozen from the selection cohort only. Strict qualification (>=90% safe goals and zero unsafe missions) takes precedence, then the previous balanced loss, then unsafe count, completion and name as deterministic tie breakers. Balanced loss = failure percentage + 3×unsafe mission percentage + 0.2×mean capped time in seconds + 0.5×work/safe goal in kJ + 10×mean critical exposure seconds. Undefined work/safe goal ranks last among unqualified candidates. The weights are an explicit engineering choice, not an objective universal ranking; alternate safety weights are exported. No more OMR tuning. Native Nav2 is given 4 variants per frontend versus 2 per adapted family; the historical budget disparity with OMR is not eliminated. All valid navigation failures are retained, including nominal failures. A pilot pass means working integration/audit, not guaranteed successful navigation.

## Fairness contract and what is actually verified

| Item | Common contract / check |
|---|---|
| Robot/physics | Same Husky asset SHA-256, 64.003 kg, wheel radius .17775 m, effective track .888 m, motor torque 40 Nm, Nov18 wheel-contact simulator/source hash |
| Control | 120 Hz physics, 12 substeps, 10 Hz control, 5 Hz LiDAR and semantic sensor, equal pose/body-velocity information |
| Commands | max forward 2.0 m/s, max reverse .8 m/s, max angular 1.3 rad/s; pitch speed cap .8 m/s when pitch magnitude >8 deg; same permitted envelope, not forced same native chosen speed |
| Terrain | Same generated physical SHA-256 including height, softness, rock arrays, endpoints and discretization; same hidden-mask SHA; actual generated terrain identity verified in each worker |
| Observations | Initial raw sensor hashes (first two LiDAR and semantic samples, first proprioception sample), vehicle/initial-pose audit, matched per-tick call counts, same case sensor seed |
| Nav2 | Real ROS2 Jazzy with native navigation planner/controller, velocity smoother, collision monitor, BT recovery. Graded terrain cost or observation-supported lethal cells, no true softness obstacle mask. Eight live positive controls check both internal costmaps and dynamic updates before scoring |
| Common learning adapter | Same available LiDAR/semantic/proprioception, observed geometry/traction mapping; no privileged labels. Different algorithms may legitimately produce different maps/policies |
| Deadline and goal | 160 simulated seconds, external 1.5 m tolerance. Nav2 retains its native stricter 1.4 m checker; common external evaluator authoritative |
| Evaluation | Every mission scored by same native centre-cell evaluator, independent post-run recount of critical sample count, duration, command bounds and goal distance; all failed missions have 160 s capped time |
| Run identity | Frozen environment, native source, model, profiles, terrain and seed identities. Cached complete outcomes and traces SHA-256 checked on restart |
| Order | Deterministic per-case shuffled method execution order; no concurrent ROS processes in this campaign |

Safety thresholds: critical softness >.85, slope >32 degrees or rock-cell sample, plus rollover/off-map terminal states in unsafe missions. Noncritical hazard exposure is reported, not automatically a safety failure. These thresholds are evaluator-only, not policy observations or a real-world safety certificate. Actual centre-cell metrics are not full swept physical collision truth. Sensor equality is tested at initial observations and scheduling; later observations differ as a result of differing trajectories, and stochastic consumption may diverge. The policy processes are ordinary trusted simulation code, not a hardened security sandbox. Native ROS uses wall-paced control while OMR/adaptations can run faster than real time; compare simulated mission time, not wall time. Raw environment versions and command-age counts are retained, and actual compute resources are not guaranteed equivalent. No external physics or robot-specific training data advantage is claimed. Independent Nav2 and shared-belief Nav2 represent two different baselines; the latter is an attribution control, not a second unrelated literature system.

## Statistics and diagnostics

Every pair is matched on case ID, physical terrain, hidden mask and sensor seed. `summary.csv` gives overall and per-condition safe mission completion, unsafe missions, critical ticks/exposure, capped time, success-only time and distance, positive wheel-shaft work per safe goal (all work including failed attempts divided by safe goals), mild crossings, low progress and reversals. `paired.csv` includes all pairwise contrasts; `paired_missions.csv` contains exact per-mission OMR-vs-each outcomes, terminal reasons and differences. `by_world.csv`, `by_repeat.csv`, `layout_reliability.csv`, `repeat_robustness.csv`, `by_recipe.csv`, `by_visibility.csv`, `by_seen_origin.csv` distinguish within-layout noise sensitivity from between-world variation. Visibility `recipe_defined` is not asserted visible/hidden. `primary_contrasts.csv` contains OMR-vs-all differences (candidate minus OMR) for safe percentage, unsafe percentage and capped time; 30,000 world-block bootstrap resamples, approximate individual 95% percentile intervals and approximate Bonferroni-adjusted intervals across all three primary outcomes and 8 OMR contrasts (24 in final stage). These intervals resample seeds, including their conditions and repeats jointly. Small seen/selection cohorts cannot support precise inferential claims. Other contrasts and per-condition intervals are descriptive/unadjusted. Zero observed violations is not a guarantee of zero underlying risk. `failure_by_condition.csv`, `critical_types.csv`, `failure_cases.csv` distinguish terminal labels and measured violation types. For every unsuccessful mission, `benchmark_failure_context.json` preserves first critical sample ±1.5 seconds and terminal 20 ticks; adapted methods retain observed-clearance fields when available, and missing fields are not zero. A terminal label does not prove the cause. Full per-episode traces, costmap snapshots, OMR decisions and logs stay local. The summary ZIP includes aggregate reports and bounded representative per-reason failure contexts/logs; request more exact traces if needed.

## Run on Ubuntu WSL (new folder/output)

```bash
mkdir -p ~/omr_pair_compare/literature_comprehensive
unzip -oq /mnt/c/Users/tasno/Downloads/OMR_Literature_Comprehensive.zip -d ~/omr_pair_compare/literature_comprehensive
cd ~/omr_pair_compare/literature_comprehensive
source /opt/ros/jazzy/setup.bash
PY="$HOME/omr_unified_updated_test/omr_unified_updated/.venv/bin/python"
OUT="$HOME/omr_pair_compare/results/literature_comprehensive_v1"
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=80
"$PY" test_benchmark.py
"$PY" test_adapted.py
"$PY" test_comprehensive.py
"$PY" comprehensive.py --stage plan --out "$OUT"
"$PY" comprehensive.py --stage doctor --out "$OUT"
```

Use `--stage pilot` to complete training/learning validation, preflight, positive controls and 40 matched navigation pilot runs. This is optional if you use `--stage full`, which automatically performs the same gate before proceeding. It is prudent to inspect `learning_validation.csv`, `selection/repeat_report.md` and failures before committing to a long run. A nominal failure by itself does not abort the experiment. A genuine audit, invalid result, unsupported source/runtime, insufficient training coverage, or measured costmap integration failure stops the experiment.

```bash
mkdir -p "$OUT"
nohup "$PY" -u comprehensive.py --stage full --out "$OUT" --domain 80 --worlds 25 --repeats 3 --train-worlds 6 --validation-worlds 2 --zip /mnt/c/Users/tasno/Downloads/OMR_Literature_Comprehensive_Results.zip > "$OUT/run.log" 2>&1 &
echo $! > "$OUT/process.pid"
tail -f "$OUT/run.log"
```

If you want a smaller bank, choose `--worlds 10 --repeats 2` (5,406 total episodes with default training counts) **before doctor/pilot/full** and use a separate output directory. Keep all bank-size options identical across invocations in the same directory. Default is 14,586. Real-time ROS and full raw traces make this a large local campaign. Check `df -h "$HOME"`; execution stops before free space falls below the default 5 GiB reserve (configurable, minimum 1 GiB). Do not delete traces needed for cached identity checks. The code runs serially, locks each campaign directory, and can resume with identical source, flags and output. Infrastructure-only subprocess failures may retry once on a separate ROS domain with old logs archived; no retries of completed outcomes or failed fairness/costmap measurements. Use a fresh ROS domain not shared with other experiments (0..100, retry uses next domain). If a persistent infrastructure failure occurs, inspect the corresponding worker/bridge/Nav2 log and repair it; do not bypass audits or relabel it as navigation failure. The status/progress files identify the completed cohort. Do not start other benchmark instances concurrently. To stop following the log press Ctrl+C while tailing (the nohup process stays running).

After completion, upload the generated Results ZIP. If stopped/completed and the ZIP needs regeneration:

```bash
"$PY" comprehensive.py --stage pack --out "$OUT" --zip /mnt/c/Users/tasno/Downloads/OMR_Literature_Comprehensive_Results.zip
```

Packaging acquires the campaign lock; it will not run concurrently with a live campaign. Partial aggregate reports exist only for completed stage/pilot, not for every incomplete stage. All per-episode local files remain intact.
