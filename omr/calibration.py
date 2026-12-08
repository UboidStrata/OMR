"""Small, auditable parameter-selection workflow. No optimizer dependency required.

Design -> tuning -> shortlist -> validation -> freeze -> final evaluation.
Physics imports are lazy so design, audit, reports and tests work without Bullet.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

from .parameters import PARAMETERS, catalogue, resolve

SCHEMA = 1
ROOT = Path(__file__).resolve().parents[1]
SEARCH = {
    "h": [3.0, 5.0, 8.0], "h_map": [5.0, 8.0, 12.0],
    "lam_plan": [0.0, 0.35, 0.7, 1.4], "propagation_gain": [0.0, 0.5, 1.0, 2.0],
    "patch_radius_m": [4.0, 8.0, 14.0], "corridor_length_m": [0.0, 5.0, 10.0],
}
STRATEGIES = ("omr", "omr_norevert", "periodic", "threshold", "reactive", "thr_revert")
VARIANTS = ("nominal", "short_strip", "large_patch", "mild_patch", "two_patches")


def active_search_keys(strategy, raw_cfg, search_keys=()):
    """Reject dimensions with no configured policy pathway, not merely typos."""
    shared = {"v_max", "lam_plan", "tracker_lookahead_m", "tracker_w_max", "tracker_a_brake",
              "prior_soft", "prior_strength", "soft_prior_level", "prior_slope_deg", "prior_slope_std",
              "slip_label_threshold", "contact_radius_m", "contact_weight", "decision_interval_s"}
    supervisor = {"lam", "cooldown_s", "dp_spacing_m", "dp_max_ratio", "switch_margin_s",
                  "switch_margin_fraction", "return_margin_s", "return_margin_fraction", "turn_cost_s"}
    detector = {k for k, spec in PARAMETERS.items() if spec.group == "detector"} | {"strong_z"}
    active = set(shared)
    if strategy in ("omr", "omr_norevert", "thr_revert"):
        active |= supervisor
    if strategy in ("omr", "omr_norevert"):
        active |= detector
    if strategy == "periodic": active.add("period")
    if strategy in ("threshold", "thr_revert"): active.add("tau")
    common = raw_cfg.get("patch_update", "monitor") == "common"
    alarm = (strategy in ("omr", "omr_norevert") and raw_cfg.get("alarm_propagation", True)
             and raw_cfg.get("patch_update", "monitor") != "none")
    strength = raw_cfg.get("propagation_gain", 1) != 0 or "propagation_gain" in search_keys
    if common or alarm:
        active.add("propagation_gain")
        if strength:
            active |= {"patch_radius_m", "patch_weight", "patch_decay_m", "patch_rear_allowance_m"}
    if alarm and strength:
        active |= {"corridor_length_m", "corridor_weight", "corridor_decay_m"}
    if common:
        active |= {"common_patch_min_move_m", "common_patch_slip_threshold"}
    if raw_cfg.get("mobility_guard", False):
        active |= {k for k, p in PARAMETERS.items() if p.group == "mobility"}
    if strategy == "omr_norevert" or not raw_cfg.get("allow_revert", True):
        active -= {"return_margin_s", "return_margin_fraction"}
    return active


def clean(value):
    """Strict JSON output: preserve nonfinite score meaning as strings, never NaN."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if hasattr(value, "item"):
        return clean(value.item())
    return value


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def write_trace(path,rows):
    """Workers write their own complete trace; do not pickle it to the parent."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    try:
        with tmp.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(clean(row),allow_nan=False)+"\n")
        tmp.replace(path)
    finally:
        if tmp.exists():tmp.unlink()


def source_identity(root=ROOT, *, version=1):
    # Include the reference kernels and physical assets used by an equivalence
    # check. A changed reference or URDF must invalidate cached proof reuse.
    paths = sorted(set(list((root / "omr").rglob("*.py")) +
                       list((root / "scripts").glob("*.py")) + list((root / "scripts").glob("*.sh")) +
                       list((root / "reference_performance_base").glob("*.py")) +
                       list((root / "configs").glob("*.json")) +
                       [p for p in (root / "integrations").rglob("*") if p.suffix in ('.py','.yaml','.toml','.txt')] +
                       [p for p in (root / "assets").rglob("*") if p.is_file()] +
                       [root / name for name in ("pyproject.toml","uv.lock")]))
    if version==2:
        paths=sorted(set(paths+list((root/"configs").rglob("*.json"))+[root/"omr/report_template.html"]))
    elif version!=1:raise ValueError("Unknown provenance version")
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}
    return dict(sha256=digest(hashes), files=hashes) if version==1 else dict(version=2,sha256=digest([2,hashes]),files=hashes)


def environment():
    versions = {}
    for name in ("numpy", "scipy", "scikit-image", "pybullet", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, executable=sys.executable, system=platform.platform(),
                machine=platform.machine(), processor=platform.processor(), cpu_count=os.cpu_count(), versions=versions,
                thread_environment={key:os.environ.get(key) for key in
                    ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})


def doctor():
    """Report only actionable import availability; dependency installation is optional here."""
    required=(("numpy","numpy"),("scipy","scipy"),("scikit-image","skimage"),("pybullet","pybullet"),("pillow","PIL"))
    missing=[name for name,module in required if importlib.util.find_spec(module) is None]
    return dict(ready_for_physics=not missing, missing=missing)


def _candidate(strategy, raw_cfg, label):
    cfg = resolve(raw_cfg)
    identity = digest(dict(strategy=strategy, cfg=cfg))[:12]
    return dict(id=identity, strategy=strategy, cfg=cfg, label=label)


def make_design(*, trials=9, train_worlds=2, validation_worlds=2, final_worlds=4,
                noise_repeats=1, seed=429, horizon_s=160.0, variants=None,
                strategy="omr", purpose="research", search=None, fixed_cfg=None, worlds_seed0=60000,
                strategy_overrides=None, criteria=None, include_baselines=False, method="random",
                development_gate_path=None,search_treatments=None):
    variants = list(variants or ("nominal", "short_strip", "large_patch"))
    if set(variants) - set(VARIANTS):
        raise ValueError("Unsupported terrain variants")
    if strategy not in STRATEGIES:
        raise ValueError("Unsupported strategy")
    if purpose not in ("research", "smoke", "pilot"):
        raise ValueError("purpose must be research, smoke or pilot")
    if method not in ("screen", "random"):
        raise ValueError("method must be screen or random")
    gate = None
    if development_gate_path is not None:
        gate = read_json(development_gate_path)
        if (gate.get("status") != "passed"
                or gate.get("purpose") != "development_regression" or gate.get("suite_version") != 1
                or gate.get("expected_episodes") != 23 or gate.get("recorded_episodes") != 23
                or gate.get("failures") != []
                or gate.get("gate_id") != digest({k:v for k,v in gate.items() if k != "gate_id"})[:16]):
            raise ValueError("A complete successful development regression is required for the supplied gate")
    if any(type(n) is not int or n < 1 for n in (trials, train_worlds, validation_worlds, final_worlds, noise_repeats)):
        raise ValueError("Trial, world and noise counts must be positive integers")
    if not math.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive")
    if train_worlds > 1000 or validation_worlds > 1000 or final_worlds > 1000:
        raise ValueError("Use at most 1000 world blocks per split")
    # The contract is fixed before any observation of results.
    from .configuration import load as load_configuration
    base = {**load_configuration(), **(gate.get("repaired_raw_cfg",{}) if gate is not None else {}), **dict(fixed_cfg or {})}
    if base.get("feasibility_mode", "checked") != "checked":
        raise ValueError("Calibration requires the common checked contract")
    base["feasibility_mode"] = "checked"
    resolve(base)
    implicit_search = search is None
    search = dict(SEARCH if implicit_search else search)
    # The repaired profile records explicit slip and attitude thresholds. The
    # starter grid now tunes the active slip channel, leaving attitude fixed.
    # An explicitly requested shadowed legacy h is still rejected below.
    if implicit_search and "h" in search and base.get("h_slip") is not None and base.get("h_att") is not None:
        search["h_slip"] = search.pop("h")
    if strategy not in ("omr", "omr_norevert") and implicit_search:
        search = {"period": [1.0, 2.0, 4.0]} if strategy == "periodic" else {"tau": [.1, .25, .5]} if strategy in ("threshold", "thr_revert") else {}
    if search_treatments is not None:
        from .parameter_roles import check_search
        check_search(search,search_treatments)
    inactive = set(search) - active_search_keys(strategy, base, search)
    if inactive:
        raise ValueError("Inactive search settings for the selected policy/mode: " + ", ".join(sorted(inactive)))
    for key, values in search.items():
        if key not in PARAMETERS or PARAMETERS[key].stage in ("contract", "ablation") or key in ("feasibility_mode", "max_candidate_stuck"):
            raise ValueError(f"Cannot search contract/mechanism/unknown key {key}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"Search values for {key} must be a nonempty list")
        for value in values:
            resolve({**base, key: value})
    # Defaults and every explicit candidate are retained. Random search is a
    # budgeted baseline, not a claim of global optimization.
    candidates = [_candidate(strategy, base, "default reference")]
    if math.prod(len(v) for v in search.values()) > 100000:
        raise ValueError("Use fewer discrete levels; the starter design caps the pool at 100000")
    if "h" in search and base.get("h_slip") is not None and base.get("h_att") is not None:
        raise ValueError("h is shadowed by both explicit channel thresholds; search the explicit channels instead")
    probes = {}
    if method == "screen":
        combinations = []
        for key, levels in search.items():
            for side, value in (("low", min(levels)), ("high", max(levels))):
                combinations.append({key: value})
                probe = _candidate(strategy, {**base, key: value}, "screen")
                probes.setdefault(key, {})[side] = probe["id"]
    else:
        combinations = [dict(zip(search, vals)) for vals in itertools.product(*(search[k] for k in search))]
        random.Random(seed).shuffle(combinations)
    seen = {candidates[0]["id"]}
    for raw in combinations:
        if method == "random" and raw.get("propagation_gain", base.get("propagation_gain", 1)) == 0:
            raw = {**raw, "corridor_length_m": base.get("corridor_length_m", 10.0),
                   "patch_radius_m": base.get("patch_radius_m", 14.0)}
        c = _candidate(strategy, {**base, **raw}, "budgeted search")
        if c["id"] not in seen:
            candidates.append(c); seen.add(c["id"])
        if method == "random" and len(candidates) >= trials:
            break
    if method == "random" and trials == 1:
        candidates = candidates[:1]
    # Optional named baseline arms have their own declared cfg/tuning budget.
    extra = list(strategy_overrides or [])
    if include_baselines:
        extra += [dict(strategy="periodic", cfg={"period": value}) for value in (1., 2., 4., 8.)]
        extra += [dict(strategy="threshold", cfg={"tau": value}) for value in (.1, .25, .5, 1.)]
        extra += [dict(strategy="reactive", cfg={})]
    for entry in extra:
        if entry["strategy"] not in STRATEGIES:
            raise ValueError("Unknown comparator")
        cfg = {**base, **entry.get("cfg", {})}
        if cfg.get("feasibility_mode") != "checked":
            raise ValueError("All comparison arms must share checked feasibility")
        c = _candidate(entry["strategy"], cfg, entry.get("label", "comparison arm"))
        if c["id"] not in seen:
            candidates.append(c); seen.add(c["id"])
    cases = {}
    for split, count, offset in (("tuning", train_worlds, 0), ("validation", validation_worlds, 10000), ("final", final_worlds, 20000)):
        rows = []
        for index in range(count):
            terrain_seed = worlds_seed0 + offset + index
            if 100 <= terrain_seed <= 119:
                raise ValueError("Development seeds 100–119 must not be reused for held-out selection")
            for variant in variants:
                layout = dict(seed=terrain_seed, base_kind="feshfesh", variant=variant)
                for appearance in (["visible"] if variant == "nominal" else ["hidden", "visible"]):
                    for repeat in range(noise_repeats):
                        sensor_seed = int(digest(dict(layout=layout, repeat=repeat))[:8], 16)
                        case = dict(layout=layout, layout_id=digest(layout)[:12], world_block=str(terrain_seed),
                                    appearance=appearance, sensor_seed=sensor_seed, noise_repeat=repeat,
                                    nominal=(variant == "nominal"))
                        case["id"] = digest(case)[:16]
                        rows.append(case)
        cases[split] = rows
    acceptance = dict(min_success_rate=.5, max_rollover_rate=0.0, max_off_map_rate=0.0,
                      profile_success_tolerance=.05, max_mobility_failure_rate=1.0,
                      max_violation_episode_rate=1.0, min_world_blocks=1,
                      min_condition_world_blocks=1, condition_min_success={})
    if criteria:
        if set(criteria) - set(acceptance):
            raise ValueError("Unknown selection criterion")
        acceptance.update(criteria)
    probabilities = {k:v for k,v in acceptance.items() if k not in ("condition_min_success", "min_world_blocks", "min_condition_world_blocks")}
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities.values()):
        raise ValueError("Selection criteria must be finite values between zero and one")
    for key in ("min_world_blocks", "min_condition_world_blocks"):
        if type(acceptance[key]) is not int or acceptance[key] < 1:
            raise ValueError(key + " must be a positive integer")
    floors = acceptance["condition_min_success"]
    available = {c["layout"]["variant"] + ":" + c["appearance"] for c in cases["validation"]}
    if not isinstance(floors, dict) or set(floors) - available:
        raise ValueError("condition_min_success contains a condition absent from the study")
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in floors.values()):
        raise ValueError("Condition success floors must be probabilities")
    study = dict(schema=SCHEMA, purpose=purpose, design_seed=seed, horizon_s=float(horizon_s), method=method,
                 target_strategy=strategy,
                 screen_probes=probes,
                 source=source_identity(), fixed_cfg=resolve(base), search=search, candidates=candidates, cases=cases,
                 criteria=acceptance,
                 weighting="Equal case weight; uncertainty resamples complete world blocks.",
                 profile_policy="Static configuration selected once per episode. No dynamic switching or learning.",
                 rates=dict(physics_hz=120, control_hz=10, lidar_hz=5))
    if search_treatments is not None:study["search_treatments"]=list(search_treatments)
    if gate is not None:
        study["development_gate"] = gate
        study["require_candidate_regression"] = True
    study["id"] = digest(study)[:16]
    validate_design(study)
    return study


def validate_design(study):
    if study.get("schema") != SCHEMA:
        raise ValueError("Unsupported study schema")
    expected_id = digest({k: v for k, v in study.items() if k != "id"})[:16]
    if study.get("id") != expected_id:
        raise ValueError("Study changed after design; create a new study before running")
    sets = [set(c["world_block"] for c in study["cases"][phase]) for phase in ("tuning", "validation", "final")]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("World blocks overlap between splits")
    ids = []
    for phase in study["cases"]:
        for case in study["cases"][phase]:
            ids.append(case["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case identities")
    for c in study["candidates"]:
        resolve(c["cfg"])
        if c["cfg"]["feasibility_mode"] != "checked":
            raise ValueError("Unequal feasibility contract")


def make_world(case):
    """Evaluator-held terrain recipe. Only normal sensor reports reach the policy."""
    import numpy as np
    from .terrain import make_terrain, add_soft_patch
    layout = case["layout"]
    t = make_terrain(layout["base_kind"], layout["seed"])
    X, Y = t.world_grid()
    variant = layout["variant"]
    if variant == "nominal":
        t.soft[:] = 0
    elif variant == "mild_patch":
        t.soft *= .55 / .9
    elif variant == "short_strip":
        t.soft[:] = 0
        add_soft_patch(t.soft, X, Y, 0, 0, 2.0, 8.0, 0, core=.65, edge=1.0)
    elif variant == "two_patches":
        t.soft[:] = 0
        add_soft_patch(t.soft, X, Y, -8, -2, 3, 6, 0, core=.65, edge=1.5)
        add_soft_patch(t.soft, X, Y, 8, 2, 4, 7, 0, core=.9, edge=1.5)
    elif variant != "large_patch":
        raise ValueError("Unknown variant")
    t.hidden[:] = (t.soft > 0) if case["appearance"] == "hidden" else False
    t.notes.update(calibration_layout=layout, appearance=case["appearance"])
    # Physical identity excludes appearance but includes geometry, traction,
    # rocks, endpoints and discretization; not just the numeric seed.
    return t, physical_identity(t)


def physical_identity(t):
    import numpy as np
    h = hashlib.sha256()
    for a in (t.H, t.soft, t.rock):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(json.dumps([t.N, t.res, list(t.start), list(t.goal)]).encode())
    return h.hexdigest()


def job_key(study, phase, candidate, case):
    return digest(dict(study=study["id"], phase=phase, candidate=candidate["id"], case=case["id"]))[:24]


def phase_candidates(study, phase, directory):
    if phase == "tuning":
        return study["candidates"]
    if phase == "validation":
        selected = read_json(Path(directory) / "shortlist.json")
        if selected["study_id"] != study["id"]:
            raise ValueError("Shortlist belongs to another study")
        ids = selected["candidate_ids"]
    elif phase == "final":
        selected = read_json(Path(directory) / "frozen_profiles.json")
        if selected["study_id"] != study["id"] or selected.get("status") != "frozen":
            raise ValueError("Final evaluation requires frozen profiles")
        if selected.get("freeze_id") != digest({k: v for k, v in selected.items() if k != "freeze_id"})[:16]:
            raise ValueError("Frozen selection changed after validation")
        ids = selected["evaluation_candidate_ids"]
    else:
        raise ValueError("phase must be tuning, validation or final")
    by_id = {c["id"]: c for c in study["candidates"]}
    if not ids or set(ids) - set(by_id):
        raise ValueError("Invalid candidate selection")
    return [by_id[k] for k in ids]


def expected_jobs(study, phase, directory):
    return [(c, case, job_key(study, phase, c, case))
            for c in phase_candidates(study, phase, directory) for case in study["cases"][phase]]


def read_attempts(path):
    result = []
    if not Path(path).exists():
        return result
    lines = Path(path).read_text().splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed results line {i+1}; preserve and repair the partial file before resuming") from e
    return result


def latest_attempts(rows):
    latest = {}
    for row in rows:
        latest[row["job_key"]] = row
    return latest


def _run_one(job):
    study, phase, candidate, case, key, save_traces, *options = job
    progress_interval = options[0] if options else 0
    worker_count = options[1] if len(options) > 1 else 1
    output_directory = Path(options[2]) if len(options)>2 else None
    start = time.perf_counter()
    record = dict(schema=SCHEMA, study_id=study["id"], phase=phase, candidate_id=candidate["id"],
                  strategy=candidate["strategy"], case=case, job_key=key,
                  environment=environment(), source_sha256=study["source"]["sha256"],
                  actual_source_sha256=source_identity()["sha256"], workers=worker_count)
    try:
        from .runner import run_episode
        from .instrumentation import Recorder, recording
        from .telemetry import logging
        terrain, physical_hash = make_world(case)
        recorder = Recorder()
        def progress(state):
            print(f"[{phase} {candidate['id']} {case['id']}] {state['stage']} "
                  f"sim={state['simulation_s']:.1f}/{state['horizon_s']:.0f}s "
                  f"wall={state['wall_s']:.1f}s RTF={state['real_time_factor']:.2f} "
                  f"mobility={state.get('mobility_state','initializing')}", flush=True)
        action_path=output_directory/"actionlogs"/(key+".actionlog.jsonl") if save_traces and output_directory is not None else None
        meta=dict(scenario="feshfesh",seed=case["layout"]["seed"],strategy=candidate["strategy"],cfg=candidate["cfg"],
                  source="omr",code_sha256=study["source"]["sha256"],sensor_seed=case["sensor_seed"],
                  versions=record["environment"]["versions"],nominal=case["nominal"],
                  physical_sha256=physical_hash,world_block=case["world_block"])
        with logging(action_path,meta),recording(recorder):
            result, log, _ = run_episode(kind="feshfesh", seed=case["layout"]["seed"],
                                        strategy=candidate["strategy"], cfg=candidate["cfg"],
                                        terrain_override=terrain, sensor_seed=case["sensor_seed"],
                                        diagnostics=save_traces, max_time=study["horizon_s"],
                                        progress_cb=progress if progress_interval else None,
                                        progress_interval_s=progress_interval or 1.0)
        trace = log.get("diagnostics", [])
        record.update(status="complete", physical_sha256=physical_hash, result=result,
                      timings=recorder.summary(), trace=None)
        if save_traces and output_directory is not None:
            trace_path=output_directory/"traces"/f"{key}.jsonl"
            write_trace(trace_path,trace)
            record["trace_path"]=str(trace_path.relative_to(output_directory))
        elif save_traces:record["trace"]=trace  # backwards-compatible direct helper calls
        if action_path is not None:record["action_log_path"]=str(action_path.relative_to(output_directory))
    except Exception as e:
        import traceback
        record.update(status="error", error_type=type(e).__name__, error=str(e), traceback=traceback.format_exc())
    finally:
        # Constructor failure can occur after Bullet connected but before the
        # runner's finally was entered. Each worker owns one episode at a time.
        try:
            import pybullet as bullet
            if bullet.isConnected():
                bullet.disconnect()
        except ImportError:
            pass
    record["wall_s"] = time.perf_counter() - start
    return clean(record)


@contextmanager
def run_lock(directory):
    import fcntl
    path = Path(directory) / ".run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Another process is already running this study") from e
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def run_phase(study, phase, directory, *, workers=1, dry_run=False, retry_errors=False, save_traces=False,
              progress_interval_s=5.0):
    validate_design(study)
    if workers < 1:
        raise ValueError("workers must be positive")
    if not math.isfinite(progress_interval_s) or progress_interval_s < 0:
        raise ValueError("progress_interval_s must be nonnegative")
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    jobs = expected_jobs(study, phase, directory)
    latest = latest_attempts(read_attempts(directory / f"{phase}.jsonl"))
    pending = []
    for candidate, case, key in jobs:
        row = latest.get(key)
        if row is None or (row["status"] == "error" and retry_errors):
            pending.append((study, phase, candidate, case, key, save_traces,
                            progress_interval_s if os.environ.get("OMR_WORKER_PROGRESS")=="full" else 0, workers,str(directory)))
    plan = dict(phase=phase, expected=len(jobs), pending=len(pending),
                completed=sum(latest.get(key, {}).get("status") == "complete" for _, _, key in jobs),
                existing_errors=sum(latest.get(key, {}).get("status") == "error" for _, _, key in jobs), workers=workers,
                simulation_seconds_upper_bound=len(pending)*study["horizon_s"],
                wall_time_estimate="Measure with smoke runs; simulation seconds do not determine wall duration.")
    if dry_run:
        return {**plan,"snapshot":"before_execution"}
    if not doctor()["ready_for_physics"]:
        raise RuntimeError("Missing simulation dependencies; run doctor and install the locked project environment")
    from .progress import BatchProgress
    from .native_output import banner
    banner(); os.environ["OMR_NATIVE_NOTICE"]="1"
    os.environ.setdefault("OMR_NATIVE_LOG_DIR",str(directory/"native_logs"))
    with run_lock(directory):
        # Resume state must be read under the lock to avoid duplicate work.
        latest = latest_attempts(read_attempts(directory / f"{phase}.jsonl"))
        pending = [job for job in pending if job[4] not in latest or (latest[job[4]]["status"] == "error" and retry_errors)]
        env = environment()
        env_path = directory / "run_environment.json"
        if env_path.exists() and read_json(env_path) != env:
            raise ValueError("Runtime environment changed within the study; use a fresh output directory")
        write_json(env_path, env)
        def consume(records):
            with BatchProgress(phase,len(jobs),done=len(jobs)-len(pending),workers=workers,
                               quiet=progress_interval_s==0) as progress, (directory / f"{phase}.jsonl").open("a") as stream:
                for index, row in enumerate(records, 1):
                    trace = row.pop("trace", None)
                    if trace is not None:
                        trace_path = directory / "traces" / f"{row['job_key']}.jsonl"
                        trace_path.parent.mkdir(exist_ok=True)
                        trace_path.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in trace))
                        row["trace_path"] = str(trace_path.relative_to(directory))
                    stream.write(json.dumps(row, allow_nan=False) + "\n"); stream.flush()
                    result = row.get("result", {})
                    outcome = "GOAL" if result.get("success") else "FAIL:" + str(result.get("failure")) if row["status"] == "complete" else "ERROR:" + str(row.get("error"))
                    progress.update(f"last {row['candidate_id']} seed={row['case']['layout']['seed']} {outcome}",
                                    "error" if row["status"]!="complete" else "goal" if result.get("success") else "fail")
        if workers == 1:
            consume(map(_run_one, pending))
        else:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(workers) as pool:
                consume(pool.imap_unordered(_run_one, pending))
    final=latest_attempts(read_attempts(directory/f"{phase}.jsonl"))
    return {**plan,"snapshot":"after_execution","initial_pending":plan["pending"],
            "pending":sum(key not in final for _,_,key in jobs),
            "completed":sum(final.get(key,{}).get("status")=="complete" for _,_,key in jobs),
            "existing_errors":sum(final.get(key,{}).get("status")=="error" for _,_,key in jobs)}


def checked_rows(study, phase, directory):
    jobs = expected_jobs(study, phase, directory)
    expected = {key for _, _, key in jobs}
    attempts = read_attempts(Path(directory) / f"{phase}.jsonl")
    latest = latest_attempts(attempts)
    unexpected = set(latest) - expected
    missing = expected - set(latest)
    errors = [r for k, r in latest.items() if k in expected and r["status"] != "complete"]
    if unexpected or missing or errors:
        raise ValueError(f"Incomplete or mixed phase: missing={len(missing)}, errors={len(errors)}, unexpected={len(unexpected)}")
    rows = [latest[k] for k in sorted(expected)]
    if any(r["study_id"] != study["id"] or r["source_sha256"] != study["source"]["sha256"] for r in rows):
        raise ValueError("Study/source identity mismatch in results")
    for candidate, case, key in jobs:
        row = latest[key]
        if (row["candidate_id"] != candidate["id"] or row["strategy"] != candidate["strategy"]
                or row["phase"] != phase or row["case"] != case):
            raise ValueError("Result identity disagrees with its expected job")
    # One layout must have exactly the same physical bytes across methods,
    # sensor repeats and appearance conditions.
    physical = defaultdict(set)
    for r in rows:
        physical[r["case"]["layout_id"]].add(r["physical_sha256"])
    if any(len(s) != 1 for s in physical.values()):
        raise ValueError("Physical world pairing failed")
    return rows, len(attempts)


def block_ci(values, seed=429, repetitions=1000):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(repetitions))
    return [draws[int(.025*(repetitions-1))], draws[int(.975*(repetitions-1))]]


def summarize(study, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["candidate_id"]].append(row)
    summary = []
    H = study["horizon_s"]
    for candidate_id, data in sorted(grouped.items()):
        data=sorted(data,key=lambda r:r["case"].get("id",digest(r["case"])))
        def loss(row):
            return min(H, max(0.0, row["result"]["time"])) if row["result"]["success"] else H
        nominal = [r for r in data if r["case"]["nominal"]]
        blocks = defaultdict(list)
        for r in data:
            blocks[r["case"]["world_block"]].append(float(r["result"]["success"]))
        failures = Counter(r["result"]["failure"] for r in data if not r["result"]["success"])
        n = len(data)
        switches = lambda r: max(0, r["result"].get("activity", {}).get("committed_plan_versions", r["result"]["n_replans"] + r["result"].get("n_reverts", 0)) - 1)
        summary.append(dict(candidate_id=candidate_id, strategy=data[0]["strategy"], n=n,
                            world_blocks=len(blocks), success_rate=sum(r["result"]["success"] for r in data)/n,
                            success_block_bootstrap_ci=block_ci([statistics.mean(blocks[k]) for k in sorted(blocks)]),
                            rollover_rate=failures["rollover"]/n, off_map_rate=failures["off_map"]/n,
                            failures=dict(failures), capped_mission_time_s=statistics.mean(loss(r) for r in data),
                            mean_route_changes=statistics.mean(switches(r) for r in data),
                            nominal_route_changes=statistics.mean(switches(r) for r in nominal) if nominal else None,
                            nominal_accepted_alarm_rate_per_sim_hour=(sum(r["result"].get("n_alarms", 0) for r in nominal)*3600 /
                                max(1e-9, sum(r["result"]["time"] for r in nominal))) if nominal else None,
                            hazard_time_s=statistics.mean(r["result"].get("hazard_time", 0) for r in data),
                            mean_wall_s=statistics.mean(r["wall_s"] for r in data)))
        row = summary[-1]
        row["mobility_failure_rate"] = (failures["stuck"] + failures["recovery_failed"] + failures["controller_blocked"])/n
        row["violation_episode_rate"] = sum(r["result"].get("violations",0) > 0 for r in data)/n
        row["mean_mobility_returns"] = statistics.mean(r["result"].get("n_mobility_returns",0) for r in data)
        conditions = defaultdict(list)
        for r in data:
            conditions[r["case"]["layout"]["variant"] + ":" + r["case"]["appearance"]].append(r)
        row["condition_outcomes"] = {name:dict(n=len(a), world_blocks=len({r["case"]["world_block"] for r in a}),
                    successes=sum(r["result"]["success"] for r in a),
                    success_rate=sum(r["result"]["success"] for r in a)/len(a),
                    mobility_failures=sum(r["result"]["failure"] in ("stuck","recovery_failed","controller_blocked") for r in a))
                  for name,a in sorted(conditions.items())}
        required = study["criteria"].get("condition_min_success",{})
        row["worst_required_condition_success"] = min((row["condition_outcomes"].get(k,{}).get("success_rate",0) for k in required), default=row["success_rate"])
        row["acceptance_failures"] = qualification_failures(row, study["criteria"])
        row["acceptable"] = not row["acceptance_failures"]
    return summary


def qualification_failures(row, criteria):
    reasons = []
    for key, criterion, relation in (("success_rate","min_success_rate","min"),
            ("rollover_rate","max_rollover_rate","max"),("off_map_rate","max_off_map_rate","max"),
            ("mobility_failure_rate","max_mobility_failure_rate","max"),
            ("violation_episode_rate","max_violation_episode_rate","max")):
        value = row.get(key,0)
        limit = criteria.get(criterion, 0 if relation == "min" else 1)
        if (relation == "min" and value < limit) or (relation == "max" and value > limit):
            reasons.append(f"{key}={value:.3f} violates {criterion}={limit}")
    if row.get("world_blocks",0) < criteria.get("min_world_blocks",1):
        reasons.append("Too few independent world blocks")
    for name, floor in criteria.get("condition_min_success",{}).items():
        group = row.get("condition_outcomes",{}).get(name)
        if group is None:
            reasons.append("Missing required condition " + name)
        else:
            if group["world_blocks"] < criteria.get("min_condition_world_blocks",1):
                reasons.append("Too few independent blocks for " + name)
            if group["success_rate"] < floor:
                reasons.append(f"{name} success={group['success_rate']:.3f} below {floor}")
    return reasons


def qualifies(row, criteria):
    return not qualification_failures(row, criteria)


def rank_key(row):
    return (row["rollover_rate"] + row["off_map_rate"], -row.get("worst_required_condition_success",row["success_rate"]), -row["success_rate"],
            row["capped_mission_time_s"], row["mean_route_changes"], row["candidate_id"])


def report_phase(study, phase, directory):
    rows, attempts = checked_rows(study, phase, directory)
    summary = summarize(study, rows)
    report = dict(study_id=study["id"], phase=phase, attempts=attempts, valid_episodes=len(rows),
                  effective_rows_sha256=digest(rows), summary=summary,
                  execution_sources=dict(Counter(r.get("actual_source_sha256", r["source_sha256"]) for r in rows)),
                  uncertainty="Percentile bootstrap over complete world blocks; small block counts are exploratory.",
                  caveat="Zero observed catastrophic failures is not a safety guarantee. Nominal intervention burden is not automatically a false-alarm label.")
    if phase == "tuning" and study.get("method") == "screen":
        by_candidate = defaultdict(dict)
        for row in rows:
            by_candidate[row["candidate_id"]][row["case"]["id"]] = row
        effects = []
        for key, pair in study["screen_probes"].items():
            changes = defaultdict(list)
            for case_id, high in by_candidate[pair["high"]].items():
                low = by_candidate[pair["low"]][case_id]
                changes[high["case"]["world_block"]].append(float(high["result"]["success"])-float(low["result"]["success"]))
            values = [statistics.mean(v) for v in changes.values()]
            effects.append(dict(parameter=key, low_candidate=pair["low"], high_candidate=pair["high"],
                                success_high_minus_low=statistics.mean(values), world_block_ci=block_ci(values)))
        report["local_screen_effects"] = effects
        report["screen_limit"] = "One-factor low/high contrasts around defaults; interactions and nonmonotonic interior effects are not identified. Follow with budgeted joint search."
    write_json(Path(directory) / f"{phase}_report.json", report)
    with (Path(directory) / f"{phase}_summary.csv").open("w", newline="") as f:
        keys = [k for k in summary[0] if k not in ("failures", "success_block_bootstrap_ci", "condition_outcomes", "acceptance_failures")]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(summary)
    condition_rows = [dict(candidate_id=r["candidate_id"],condition=k,**v) for r in summary for k,v in r["condition_outcomes"].items()]
    with (Path(directory) / f"{phase}_conditions.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(condition_rows[0]));w.writeheader();w.writerows(condition_rows)
    timers = defaultdict(lambda:dict(calls=0,total_ms=0.0,max_ms=0.0))
    for row in rows:
        for name, values in row.get("timings",{}).items():
            item=timers[(row["candidate_id"],row.get("workers",1),name)]
            item["calls"] += values["calls"];item["total_ms"] += values["total_ms"]
            item["max_ms"] = max(item["max_ms"],values["max_ms"])
    timing_rows=[dict(candidate_id=cid,workers=workers,function=name,**v,mean_call_ms=v["total_ms"]/v["calls"]) for (cid,workers,name),v in sorted(timers.items())]
    if timing_rows:
        with (Path(directory) / f"{phase}_timings.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(timing_rows[0]));w.writeheader();w.writerows(timing_rows)
    return report


def shortlist(study, directory, top=3):
    if top < 1:
        raise ValueError("top must be positive")
    report = report_phase(study, "tuning", directory)
    rows = sorted(report["summary"], key=rank_key)
    # Every strategy retains a validation representative; this is not equal
    # tuning effort by itself, which remains a manifest/budget choice.
    primary = [r for r in rows if r["strategy"] == study["target_strategy"]]
    impossible=[name for name,floor in study["criteria"].get("condition_min_success",{}).items()
                if floor>0 and all(r["condition_outcomes"].get(name,{}).get("success_rate",0)==0 for r in primary)]
    if impossible:
        write_json(Path(directory)/"shortlist_rejections.json",dict(reason="All target settings had zero completion in a required condition",conditions=impossible))
        raise ValueError("No tuning setting completed required conditions: "+", ".join(impossible)+". Inspect failures before validation")
    ids = [r["candidate_id"] for r in primary[:top]]
    for strategy in sorted({r["strategy"] for r in rows}):
        representative = next(r["candidate_id"] for r in rows if r["strategy"] == strategy)
        if representative not in ids:
            ids.append(representative)
    reference = next(c["id"] for c in study["candidates"] if c["label"] == "default reference")
    if reference not in ids:
        ids.append(reference)
    out = dict(study_id=study["id"], tuning_rows_sha256=report["effective_rows_sha256"], candidate_ids=ids,
               diagnostic_only=not any(qualifies(r, {**study["criteria"],"min_world_blocks":1,"min_condition_world_blocks":1}) for r in primary),
               validation_required=True)
    path = Path(directory) / "shortlist.json"
    if path.exists() and read_json(path) != out and (Path(directory) / "validation.jsonl").exists():
        raise ValueError("Validation has started; keep the shortlist fixed or create a new study")
    write_json(path, out)
    return out


def regress_candidates(study, directory, *, workers=1, quiet_progress=False, retry_errors=False):
    """Check every acceptable validation target on the declared known regressions."""
    validate_design(study)
    if workers < 1:raise ValueError("workers must be positive")
    directory=Path(directory)
    report=report_phase(study,"validation",directory)
    ids={r["candidate_id"] for r in report["summary"] if r["strategy"]==study["target_strategy"] and qualifies(r,study["criteria"])}
    if not ids:raise ValueError("No validation candidate meets the declared criteria; inspect validation_report.json before regression checks")
    if not doctor()["ready_for_physics"]:raise RuntimeError("Missing simulation dependencies")
    if read_json(directory/"run_environment.json") != environment():
        raise ValueError("Use the same environment as the validation episodes")
    from scripts.diagnose_recovery import definitions,perform,make_gate
    manifests={};jobs=[]
    for candidate in study["candidates"]:
        if candidate["id"] not in ids:continue
        checks=[]
        for case in definitions():
            job=dict(case=case,mode="repaired",strategy=candidate["strategy"],cfg=candidate["cfg"],
                     source_sha256=study["source"]["sha256"],horizon_s=160.0)
            job["id"]=digest(job)[:20];checks.append(job)
            jobs.append((job,str(directory/"regression_checks"/candidate["id"]),workers,True,retry_errors))
        manifests[candidate["id"]]=dict(schema=1,purpose="candidate_regression",source_sha256=study["source"]["sha256"],environment=environment(),jobs=checks)
    with run_lock(directory):
        rows=[]
        from .progress import BatchProgress
        with BatchProgress("regression",len(jobs),workers=workers,quiet=quiet_progress) as progress:
            def consume(iterator):
                for row in iterator:
                    rows.append(row);v=row["record"].get("result",{})
                    label="GOAL" if v.get("success") else "FAIL:"+str(v.get("failure")) if row["record"]["status"]=="complete" else "ERROR"
                    progress.update(f"last {row['job']['case']['name']} {label}",
                                    "error" if row["record"]["status"]!="complete" else "goal" if v.get("success") else "fail")
            if workers==1:consume(map(perform,jobs))
            else:
                import multiprocessing as mp
                with mp.get_context("spawn").Pool(workers) as pool:consume(pool.imap_unordered(perform,jobs))
        proofs={}
        for cid,manifest in manifests.items():
            expected={j["id"] for j in manifest["jobs"]}
            data=sorted((r for r in rows if r["job"]["id"] in expected),key=lambda x:x["job"]["id"])
            proofs[cid]=make_gate(manifest,data)
            write_json(directory/"regression_checks"/cid/"report.json",dict(manifest=manifest,episodes=data,gate=proofs[cid]))
        out=dict(study_id=study["id"],source_sha256=study["source"]["sha256"],
                 validation_rows_sha256=report["effective_rows_sha256"],candidates=proofs,
                 passed_candidates=sum(v["status"]=="passed" for v in proofs.values()))
        out["regressions_id"]=digest(out)[:16]
        write_json(directory/"candidate_regressions.json",out)
    return out


def freeze(study, directory):
    if study["purpose"] != "research":
        raise ValueError("Smoke/test studies cannot produce selected research profiles")
    report = report_phase(study, "validation", directory)
    eligible = [r for r in report["summary"] if r["strategy"] == study["target_strategy"] and qualifies(r, study["criteria"])]
    if not eligible:
        write_json(Path(directory)/"validation_rejections.json",{r["candidate_id"]:qualification_failures(r,study["criteria"]) for r in report["summary"]})
        raise ValueError("No configuration meets the predeclared acceptance criteria; see validation_rejections.json. No profile was exported")
    regression=None
    if study.get("require_candidate_regression"):
        path=Path(directory)/"candidate_regressions.json"
        if not path.exists():raise ValueError("Run calibrate.py regress before freeze; each exported configuration must pass the development regressions")
        regression=read_json(path)
        if (regression.get("study_id")!=study["id"] or regression.get("source_sha256")!=study["source"]["sha256"]
                or regression.get("validation_rows_sha256")!=report["effective_rows_sha256"]
                or regression.get("regressions_id")!=digest({k:v for k,v in regression.items() if k!="regressions_id"})[:16]
                or set(regression.get("candidates",{}))!={r["candidate_id"] for r in eligible}):
            raise ValueError("Candidate regressions do not match this source and validation result set")
        eligible=[r for r in eligible if regression["candidates"][r["candidate_id"]]["status"]=="passed"]
        for gate in regression["candidates"].values():
            if (gate.get("source_sha256")!=study["source"]["sha256"] or gate.get("purpose")!="candidate_regression"
                    or gate.get("environment")!=read_json(Path(directory)/"run_environment.json")
                    or gate.get("expected_episodes")!=10 or gate.get("recorded_episodes")!=10
                    or gate.get("gate_id")!=digest({k:v for k,v in gate.items() if k!="gate_id"})[:16]):
                raise ValueError("Candidate regression gate identity is invalid")
    rejections={}
    for r in report["summary"]:
        why=qualification_failures(r,study["criteria"])
        if regression is not None and r["candidate_id"] in regression["candidates"]:
            why += regression["candidates"][r["candidate_id"]]["failures"]
        rejections[r["candidate_id"]]=why
    write_json(Path(directory)/"validation_rejections.json",rejections)
    if not eligible:
        raise ValueError("No configuration meets the predeclared acceptance criteria; see validation_rejections.json. No profile was exported")
    best = max(r["success_rate"] for r in eligible)
    near = [r for r in eligible if r["success_rate"] >= best-study["criteria"]["profile_success_tolerance"]]
    choices = {"completion-first": min(eligible, key=lambda r: (-r["success_rate"], r["capped_mission_time_s"], r["mean_route_changes"], r["candidate_id"])),
               "fast-completion": min(near, key=lambda r: (r["capped_mission_time_s"], -r["success_rate"], r["candidate_id"]))}
    if all(r["nominal_route_changes"] is not None for r in near):
        choices["low-intervention"] = min(near, key=lambda r: (r["nominal_route_changes"], -r["success_rate"], r["capped_mission_time_s"], r["candidate_id"]))
    by_id = {c["id"]: c for c in study["candidates"]}
    profiles = {name: dict(candidate_id=row["candidate_id"], strategy=by_id[row["candidate_id"]]["strategy"],
                           cfg=by_id[row["candidate_id"]]["cfg"], validation=row) for name, row in choices.items()}
    if regression is not None:
        for profile in profiles.values():
            profile["development_regression_gate_id"]=regression["candidates"][profile["candidate_id"]]["gate_id"]
    evaluation_ids = {p["candidate_id"] for p in profiles.values()}
    evaluation_ids.add(next(c["id"] for c in study["candidates"] if c["label"] == "default reference"))
    for strategy in sorted({r["strategy"] for r in report["summary"]}):
        representatives=eligible if strategy==study["target_strategy"] else [r for r in report["summary"] if r["strategy"]==strategy]
        evaluation_ids.add(min(representatives,key=rank_key)["candidate_id"])
    out = dict(status="frozen", study_id=study["id"], source_sha256=study["source"]["sha256"],
               validation_rows_sha256=report["effective_rows_sha256"], profiles=profiles,
               evaluation_candidate_ids=sorted(evaluation_ids),
               distinct_configurations=len({p["candidate_id"] for p in profiles.values()}),
               switching="None. One static configuration per run; profile aliases may resolve to the same setting.")
    if regression is not None:out["regressions_id"]=regression["regressions_id"]
    out["freeze_id"] = digest(out)[:16]
    target = Path(directory) / "frozen_profiles.json"
    if target.exists() and read_json(target) != out:
        raise ValueError("Profiles were already frozen; use a new study instead of changing the final-test selection")
    write_json(target, out)
    for name, profile in profiles.items():
        write_json(Path(directory) / "profiles" / f"{name}.json", dict(profile_name=name, study_id=study["id"], **profile))
    return out


def paired_final(study, directory):
    report = report_phase(study, "final", directory)
    rows, _ = checked_rows(study, "final", directory)
    by_candidate = defaultdict(dict)
    for row in rows:
        by_candidate[row["candidate_id"]][row["case"]["id"]] = row
    comparisons = []
    for a, b in itertools.combinations(sorted(by_candidate), 2):
        blocks = defaultdict(list)
        for case_id, left in by_candidate[a].items():
            right = by_candidate[b][case_id]
            blocks[left["case"]["world_block"]].append(float(left["result"]["success"])-float(right["result"]["success"]))
        values = [statistics.mean(v) for v in blocks.values()]
        comparisons.append(dict(left=a, right=b, success_difference=statistics.mean(values),
                                paired_world_block_ci=block_ci(values), world_blocks=len(values)))
    report["paired_success_comparisons"] = comparisons
    write_json(Path(directory) / "final_report.json", report)
    return report


def numeric_audit(root=ROOT):
    """Literal coverage, not a claim that every number is a tunable parameter."""
    rows = []
    for path in sorted((root / "omr").glob("*.py")):
        if path.name in ("calibration.py", "parameters.py", "instrumentation.py"):
            continue
        source = path.read_text()
        tree = ast.parse(source)
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                continue
            ancestor = node
            scope = []
            while ancestor in parents:
                ancestor = parents[ancestor]
                if isinstance(ancestor, (ast.FunctionDef, ast.ClassDef)):
                    scope.append(ancestor.name)
            context = ".".join(reversed(scope)) or "module"
            line = source.splitlines()[node.lineno-1].strip()
            rows.append(dict(path=str(path.relative_to(root)), line=node.lineno, context=context,
                             value=node.value, expression=line,
                             status="display" if path.name == "viz.py" else "inactive tracker" if "MPPITracker" in scope else "inspect role before tuning"))
    return rows


def export_inventory(directory, root=ROOT):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "parameter_registry.json", catalogue())
    from .parameter_roles import inventory as role_inventory
    write_json(directory / "parameter_treatments.json", role_inventory())
    with (directory/"parameter_treatments.csv").open("w",newline="") as f:
        data=role_inventory();writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    raw = numeric_audit(root)
    write_json(directory / "numeric_literal_audit.json", raw)
    for name, data in (("parameter_registry", catalogue()), ("numeric_literal_audit", raw)):
        with (directory / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    lines=["# Parameter registry", "", "Defaults are starting settings, not validated optima.", "",
           "| Key | Default | Group | Unit | Stage | Binding |", "| --- | --- | --- | --- | --- | --- |"]
    for row in catalogue():
        lines.append("| "+" | ".join(str(row[k]).replace("|","\\|") for k in ("key","default","group","unit","stage","binding"))+" |")
    (directory/"parameters.md").write_text("\n".join(lines)+"\n")
    return dict(exposed_parameters=len(PARAMETERS), numeric_occurrences=len(raw), directory=str(directory))
