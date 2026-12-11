# OMR / Nav2 / five literature-inspired mechanism baselines (v1)

**Read first:** These five executable policies are reduced adaptations of selected mechanisms, NOT the original authors' implementations, full faithful reproductions, or official weights. No upstream executable code or learned checkpoint is included for TravSUITE, EVORA, WayFAST, SALON or STEP. The previous `benchmark.py --stage full` remains deliberately blocked for the native-paper track. The new entry point `literature_mechanisms.py --stage full` runs the reduced mechanism track. Do not cite its results as "OMR beats [published method]". Use the exact `_inspired` labels. No live PyBullet or ROS run was performed by the packager.

## Paper-to-code scope

| Label | Implemented mechanisms | Major departures / omissions |
|---|---|---|
| `travsuite_inspired` | Local observation-map inpainting, joint learned measured mobility/roughness/speed regressors, confidence-sensitive cost map, sampling-based receding horizon control | No native voxel map, joint deep inpainting model, inverse reinforcement learning (IRL), expert behavior dataset or original network; Gaussian spatial interpolation and ridge regression are substitutes. |
| `evora_inspired` | Conditional categorical traction distributions with Dirichlet smoothing; lower-tail CVaR traction in rollout dynamics, sparse-bin/support uncertainty penalty, MPPI-like weighted sampled-control update | No original deep evidential network, formal evidential loss/calibration, native MPPI implementation, separate learned lateral/yaw distributions; uncertainty surrogate is not calibrated epistemic uncertainty. |
| `wayfast_inspired` | Self-supervised traction/yaw-gain regression from measured navigation, predicted mobility in receding horizon dynamics, sampled MPC | No RGB-D network or published receding horizon estimator; direct body/wheel speed ratio and regression substitute. |
| `salon_inspired` | Per-episode online normalized LMS updates to mobility, roughness and speed regressors; feature-support/OOD proxy; risk and speed maps; MPPI-like controller | No pretrained visual foundation model, original GP/online learning pipeline or vibration band-power roughness; attitude/lateral motion proxy is used, OOD estimate is a feature range/support heuristic. |
| `step_inspired` | Upper-tail CVaR of approximate Gaussian slope risk, geometry screening, sampled MPC; common traction predictor additionally handles soft terrain | No native stochastic elevation distribution, SQP optimizer, original recovery and quadruped gait adaptation. Sampled MPC replaces SQP. Risk distribution is a declared approximation. |

References: TravSUITE https://arxiv.org/abs/2610.32130 ; EVORA https://arxiv.org/abs/2311.06234 and https://xiaoyi-cai.github.io/evora/ ; WayFAST https://arxiv.org/abs/2203.12071 and https://github.com/matval/WayFAST ; SALON https://arxiv.org/abs/2412.07826 and https://theairlab.org/SALON/ ; STEP https://arxiv.org/abs/2303.01614 and https://www.roboticsproceedings.org/rss17/p021.html . This is an independent reduced implementation based on published mechanisms, not a port of these repositories. See `adapters/INTEGRATION.md` for the remaining native reproduction requirements.

## Experimental contract

- OMR-B and matched Reactive are unchanged frozen original profiles. Actual Nav2 Jazzy remains native, with independent and shared base belief frontends and 8 calibration variants. No OMR-specific decision or recovery mechanism is given to adapted policies.
- New adapters use the same independent observed semantic/height/contact grid as independent Nav2; grid dimensions, measured pose, goal and proprioception are the only policy inputs. The policy module imports no simulator/OMR. Hidden masks, true softness, true slope and rock/hazard arrays are accessed by the host/evaluator for traces only, never by policy or regression labels. Same process isolation as the existing native harness, not a security sandbox.
- All methods use the same archived Husky and November 18 wheel-contact simulator. Physics 120 Hz, controls 10 Hz, LiDAR/semantics 5 Hz, 160 s deadline, 1.5 m external goal radius, 2.0 m/s forward / 0.8 m/s reverse / 1.3 rad/s angular command envelope. Adapted methods choose 0.6 m/s reverse for their generic bounded recovery; Nav2 and OMR may choose their native speeds within the common envelope. Common observed pitch speed cap. Initial observations, counts, vehicle parameters, terrain and source hashes, command bounds and evaluator are audited by existing benchmark code. Different trajectories imply different later observations. The simulator ideal pose/body velocity is available to all.
- All adapted policies have global observation-based grid cost-to-go (MCP), 1 s map/replan interval, 2.4 s predictive control horizon, 97 sampled rollouts per normal control tick (MPPI-like methods may evaluate one additional weighted candidate). Shared observed obstacle clearance margin .65 m; this is an approximate center-cell footprint screen, not a complete swept-footprint safety guarantee. Each retains graded traction costs and contact feedback; hard obstacle/steep-slope screens are never deliberately disabled. Generic bounded recovery after prolonged blocked/low-progress motion checks a 1.2 m reverse corridor, up to 5 attempts. This is a common engineering recovery, not any published method's native recovery. MPPI-like weighted control is re-evaluated before dispatch. Different methods have different map/risk/dynamics objectives, with two fixed variants each. They share much of the engineering stack intentionally; this tests mechanisms, not full-system superiority.
- The first 34 episodes are measured experience collection on disjoint seeds 20081000-20081001, using a low-risk-weight generic collector to obtain actual firm/soft motion examples. No manually supplied true softness labels. Ridge regression and categorical distributions are fitted once; same measured samples are available to all five adapted methods. At least 20 soft-feature and 20 firm-feature samples required, not proof of broad coverage. Training coverage and in-sample RMSE reported. SALON-style online adaptation is causal and reset to frozen model every episode; other learned weights remain fixed. No cross-mission test adaptation. Local contact evidence continues to update all maps. No pretrained upstream weights. Historical optimization/training budget parity is not established: OMR has thousands of prior development runs. This limitation matters.
- Two variants per adapted family (`balanced`, `cautious`) vary risk weight and tail probability. Eight Nav2 variants and two frozen native policies are retained. Seen development selection uses previous balanced loss (failure% + 3*unsafe% + .2*capped seconds + .5*work/goal kJ + 10*mean critical exposure seconds), separately for each family. No OMR retuning. Frozen selection/model hashes and case identities are checked before calibration/test. Strict zero violations and >=90% safe completion reported separately. Failure navigation outcomes remain in scores, including nominal failures; infrastructure failures stop and do not count as navigation failures. Paired world-block bootstrap intervals are individual, unadjusted. More calibration effort may be needed for weak candidates; do not tune on unseen terrain.
- Seen development 34 missions, seen calibration 51. New unseen layouts from established 17 terrain families, seeds 21081000 onward, default 25 worlds. Seed/physical-hash overlap checks exclude archived terrain, training, development, calibration and prior Nav2 holdout seed range. This is within-family generalization, not field validation or new terrain-domain transfer.

## Budget

| Stage | Episodes |
|---|---:|
| Experience collection (2 worlds x 17) | 34 |
| Development selection (34 x 20 configs) | 680 |
| Seen calibration (51 x 9 frozen configs) | 459 |
| Unseen test (425 x 9 frozen configs) | 3825 |
| Total default | 4998 |

Pilot: 34 collection episodes + 40 scored pilot runs (2 conditions x 20), plus 8 real ROS costmap probes. The 40 are reused in development, not additional trials. `--worlds 10` reduces total to 2703 episodes, and `--worlds 25` is the recommended larger bank only after live pilot review. Native ROS runs are real-time, disk/time requirements may be substantial. No wall-clock runtime estimate is guaranteed.

## Install and run in Ubuntu WSL

Extract into a NEW folder. Prior v3 pilot records stay untouched; new source hashes and manifests require a new results directory. All three previous fixes (rounded dt, reverse envelope, nominal pilot gate) are included. Use a free ROS domain; default 99. No old benchmark should run concurrently.

```bash
mkdir -p ~/omr_pair_compare/literature_mechanisms
unzip -oq /mnt/c/Users/tasno/Downloads/OMR_Literature_Mechanisms.zip -d ~/omr_pair_compare/literature_mechanisms
cd ~/omr_pair_compare/literature_mechanisms
source /opt/ros/jazzy/setup.bash
PY="$HOME/omr_unified_updated_test/omr_unified_updated/.venv/bin/python"
OUT="$HOME/omr_pair_compare/results/literature_mechanisms_v1"
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
"$PY" test_benchmark.py
"$PY" test_adapted.py
"$PY" literature_mechanisms.py --stage doctor --out "$OUT"
"$PY" -u literature_mechanisms.py --stage pilot --out "$OUT" --domain 99 --zip /mnt/c/Users/tasno/Downloads/OMR_Literature_Mechanism_Pilot.zip
```

Inspect pilot before full run. Seven existing unit tests and twelve new unit tests passed in packaging environment (synthetic observation grids). Live simulator and ROS unavailable there. If pilot has infrastructure/coverage failure, preserve log and report it; do not bypass assertions. A genuine navigation failure remains valid. If the pilot shows ineffective adapted controllers, improve them on seen development only and record new source/version; do not claim a comparison to original papers.

After pilot review:

```bash
nohup "$PY" -u literature_mechanisms.py --stage full --out "$OUT" --domain 99 --worlds 25 --zip /mnt/c/Users/tasno/Downloads/OMR_Literature_Mechanism_Results.zip > "$OUT/run.log" 2>&1 &
echo $! > "$OUT/process.pid"
tail -f "$OUT/run.log"
```

Resume with identical command/output if interrupted. A source or config change requires new output; completed genuine failures are never selectively rerun. `--stage train` only collects/fits. `--stage seen` stops after frozen seen calibration. `--stage pack --zip ...` exports reports. The previous `benchmark.py` core track remains available but use the NEW `literature_mechanisms.py` for the 5 adapted methods.

Results: collection metrics/coverage/model/provenance, source/physical identities, per-method and condition summaries, paired outcomes and world-block intervals, fairness audits, failure summaries, compact adapted failure contexts and per-episode full local traces. Work is positive shaft work, not battery energy. Safety evaluator uses same centre-cell critical thresholds as prior benchmark. All failures charged 160 s capped time. No absolute real-world safety or exact paper reproduction claim.
