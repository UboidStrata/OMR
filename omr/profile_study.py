"""Finite, opt-in terrain profiling; native runs are separate from offline audit."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gzip
import importlib.util
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from queue import Empty
from pathlib import Path
import sys
import time

import numpy as np

from . import configuration
from .profiling import (SCHEMA, EVALUATOR, ContactMemory, ObservationRecorder, digest,
                        eligibility, fixed_query_scores, paired_outcomes, repeatability,
                        world_identity, write_csv, write_json)

ROOT = Path(__file__).resolve().parents[1]


def fresh(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def route(start, goal):
    start, goal = list(map(float, start)), list(map(float, goal))
    if len(start) != 3 or len(goal) != 2 or not all(map(math.isfinite, start + goal)):
        raise ValueError("Routes need finite start [x,y,yaw] and goal [x,y]")
    if np.linalg.norm(np.asarray(start[:2]) - goal) <= 1.5:
        raise ValueError("Route start must be outside the 1.5 m goal region")
    return dict(start=start, goal=goal)


def create_plan(out, *, seeds, variant, appearance, cfg, passes, repeats, horizon, routes=None):
    from .calibration import environment, make_world, source_identity
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("World seeds must be distinct")
    if passes < 2 or passes > 16 or repeats < 1 or repeats > 8:
        raise ValueError("Use 2–16 scout passes and 1–8 delivery repetitions")
    if not math.isfinite(horizon) or horizon <= 0 or not math.isclose(horizon / .1, round(horizon / .1)):
        raise ValueError("Horizon must be positive whole 0.1 s control ticks")
    if cfg["evidence_mode"] != "legacy" or cfg["information_mode"] != "normal":
        raise ValueError("Study supports legacy contact inference and normal information only")
    if not cfg["contact_validity_gate"]:
        raise ValueError("Study requires the existing contact_validity_gate enabled explicitly")
    worlds = []
    for index, seed in enumerate(seeds):
        case = dict(layout=dict(base_kind="feshfesh", seed=seed, variant=variant), appearance=appearance)
        terrain, _ = make_world(case)
        a = list(terrain.start); b = list(terrain.goal)
        reverse_yaw = math.atan2(a[1] - b[1], a[0] - b[0])
        if routes is None:
            scout = [route(a, b) if j % 2 == 0 else route([*b, reverse_yaw], a[:2]) for j in range(passes)]
            delivery = [route(a, b)]
        else:
            if set(routes) != {"scout", "delivery"} or not routes["scout"] or not routes["delivery"]:
                raise ValueError("Routes JSON must contain nonempty scout and delivery arrays")
            scout = [route(r["start"], r["goal"]) for r in routes["scout"]]
            delivery = [route(r["start"], r["goal"]) for r in routes["delivery"]]
            if len(scout) > 16 or len(delivery) > 8:
                raise ValueError("Custom routes exceed the finite study budget")
        for r in scout + delivery:
            half = (terrain.N - 1) * terrain.res / 2
            if any(abs(v) > half for v in r["start"][:2] + r["goal"]):
                raise ValueError("Route lies outside this world")
        # Independent sensor streams; the same query stream is reused across arms.
        streams = np.random.SeedSequence([seed, 20261201]).spawn(len(scout) + repeats * len(delivery))
        sensors = [int(s.generate_state(1)[0]) for s in streams]
        if len(set(sensors)) != len(sensors):
            raise ValueError("Sensor seed collision; change the world seed")
        worlds.append(dict(id=f"world_{index:03d}", case=case, world_id=world_identity(terrain),
                           n=terrain.N, res=terrain.res, scout=scout, delivery=delivery,
                           sensor_seeds=sensors))
    count = sum(len(w["scout"]) + 2 * len(w["delivery"]) * repeats for w in worlds)
    data = dict(schema=SCHEMA, cfg=cfg, config_hash=digest(cfg), worlds=worlds,
                repeats=repeats, horizon_s=horizon, scheduled_episodes=count,
                strategy="omr", evaluator_id=EVALUATOR,
                method="contact_mean_once_per_scout_traverse_cell",
                memory_scope="qualified contact only; geometry/semantics/control state reset",
                reset_contract="independent simulator restarts at declared poses; physical relocation time/cost not modeled",
                source_at_design=source_identity(version=2)["sha256"], environment_at_design=environment(),
                hypothesis="Does retained qualified contact evidence improve prediction or delivery after equal finite scouting?",
                interpretation="preliminary same-world study; not new-world transfer or SOTA comparison")
    data["id"] = digest(data)[:20]
    out = fresh(out); write_json(out / "design.json", data)
    print(f"Design: {out / 'design.json'}\nScheduled: {count} native episodes; CPU only. "
          "Use run --workers to parallelize independent worlds; traverses within a world stay sequential.")
    return data


def load_plan(path):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA or data.get("id") != digest({k: v for k, v in data.items() if k != "id"})[:20]:
        raise ValueError("Unsupported or edited design; create a fresh plan")
    if configuration.load(overrides=data["cfg"]) != data["cfg"]:
        raise ValueError("Design configuration is not resolved by this source")
    return data


def native_ready():
    missing = [p for p in ("pybullet", "pybullet_data", "skimage") if importlib.util.find_spec(p) is None]
    if missing:
        raise RuntimeError("Native study not run; missing " + ", ".join(missing) + ". Follow docs/USAGE.md setup.")


def validate_world_output(saved, world, design):
    """Require every scheduled job exactly once, with its original paired inputs."""
    if saved.get("schema") != SCHEMA or saved.get("design_id") != design["id"]:
        raise ValueError("World result belongs to another design or schema")
    expected = {}
    index = 0
    for j, r in enumerate(world["scout"]):
        expected[f"{world['id']}_scout_{j:02d}"] = ("scout", None, "", r, world["sensor_seeds"][index])
        index += 1
    for repeat in range(design["repeats"]):
        for j, r in enumerate(world["delivery"]):
            for arm in ("retained", "cleared"):
                expected[f"{world['id']}_deliver_{repeat:02d}_{j:02d}_{arm}"] = (
                    "deliver", arm, f"query_{repeat:02d}_{j:02d}", r, world["sensor_seeds"][index])
            index += 1
    seen = set(); query_files = []
    for row in saved["records"]:
        tid = row["traverse_id"]
        if tid in seen or tid not in expected:
            raise ValueError("Duplicate or unscheduled traverse in world output")
        seen.add(tid)
        phase, arm, query, r, seed = expected[tid]
        required = dict(world_id=world["world_id"], config_hash=design["config_hash"],
            evaluator_id=design["evaluator_id"], design_id=design["id"], phase=phase,
            delivery_id=query, start=r["start"], goal=r["goal"], sensor_seed=seed,
            horizon_s=design["horizon_s"])
        if arm is not None: required["memory_condition"] = arm
        if any(row.get(k) != v for k, v in required.items()):
            raise ValueError("World output does not match scheduled traverse inputs")
        if phase == "deliver" and arm == "cleared": query_files.append(row["observation_path"])
    if seen != set(expected):
        raise ValueError("World output is missing scheduled traverses")
    if sorted(saved["query_files"]) != sorted(query_files):
        raise ValueError("Held-out query files do not match cleared deliveries")
    for row in saved["profiles"]:
        if row["world_id"] != world["world_id"] or row["traverse_id"] not in seen:
            raise ValueError("Profile belongs to another world or traverse")
    paired_outcomes(saved["records"])


_WORLD_QUEUE = None
_WORLD_STOP = None


def _init_world_worker(queue, stop):
    global _WORLD_QUEUE, _WORLD_STOP
    _WORLD_QUEUE, _WORLD_STOP = queue, stop


class _WorldProgress:
    def update(self, detail="", outcome=None, *, advance=1):
        # Parent counts a failed process once, including failures before episode setup.
        _WORLD_QUEUE.put((detail, None if outcome == "error" else outcome, advance))


def _run_profile_world(payload):
    plan_path, world_id, deadline = payload
    from .runtime import native_logs, numerical_threads
    with native_logs(Path(plan_path).parent), numerical_threads():
        _execute(plan_path, 0., _WorldProgress(), world_id=world_id,
                 deadline=deadline, stop_event=_WORLD_STOP)
    return world_id


def _parallel_worlds(plan_path, world_ids, count, deadline, progress, *, worker=_run_profile_world):
    """Process-isolated world jobs; each world retains its sequential scout history."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue(); stop = context.Event()
    def drain():
        while True:
            try: detail, outcome, advance = queue.get_nowait()
            except (Empty, EOFError, OSError): break
            progress.update(detail, outcome, advance=advance)
    jobs = iter(world_ids); futures = {}
    try:
        with ProcessPoolExecutor(max_workers=count, mp_context=context,
                initializer=_init_world_worker, initargs=(queue, stop)) as pool:
            def submit():
                if time.monotonic() > deadline:
                    raise RuntimeError("Profiling wall budget reached before starting another world")
                world = next(jobs, None)
                if world is not None:
                    futures[pool.submit(worker, (str(plan_path), world, deadline))] = world
            try:
                for _ in range(count): submit()
                while futures:
                    finished, _ = wait(futures, timeout=.2, return_when=FIRST_COMPLETED)
                    drain()
                    for future in finished:
                        world = futures.pop(future)
                        try: future.result()
                        except Exception as error:
                            progress.update(f"{world}: worker failed; incomplete attempts retained", outcome="error", advance=0)
                            raise RuntimeError(f"Profiling {world} failed: {error}; incomplete attempts retained") from error
                    for _ in finished: submit()
            except BaseException:
                stop.set()
                for future in futures: future.cancel()
                raise
    finally:
        drain(); queue.close(); queue.join_thread()


def execute(plan_path, wall_budget_s=600., workers=1):
    if not math.isfinite(wall_budget_s) or wall_budget_s <= 0:
        raise ValueError("Wall budget must be positive and finite")
    if workers < 1:
        raise ValueError("Workers must be positive")
    native_ready()
    from .calibration import run_lock
    from .progress import BatchProgress
    from .runtime import native_logs, numerical_threads, workers as worker_count
    design = load_plan(plan_path)
    directory = Path(plan_path).parent
    with run_lock(directory), native_logs(directory), numerical_threads():
        saved_count = 0; pending = []
        for world in design["worlds"]:
            path = directory / world["id"] / "complete.json"
            if path.exists():
                saved = json.loads(path.read_text())
                validate_world_output(saved, world, design)
                saved_count += len(saved["records"])
            else: pending.append(world["id"])
        count = worker_count(workers, len(pending)) if pending else 0
        invocation = 1
        while (directory / f"execution_{invocation:03d}.json").exists(): invocation += 1
        receipt_path = directory / f"execution_{invocation:03d}.json"
        receipt = dict(schema=SCHEMA, workers_requested=workers, workers_used=count,
            process_mode="resume_only" if count == 0 else "sequential" if count == 1 else "spawn_worlds", pending_worlds=pending,
            resumed_episodes=saved_count, wall_budget_s=wall_budget_s, status="running")
        write_json(receipt_path, receipt)
        print(f"Profiling workers: requested={workers}, using={count}, unfinished worlds={len(pending)}. "
              "Scouts remain sequential within each world.", file=sys.stderr)
        try:
            with BatchProgress("Terrain profiles", design["scheduled_episodes"], done=saved_count,
                               workers=count, interval=1.) as progress:
                if count == 1 or not pending:
                    _execute(plan_path, wall_budget_s, progress)
                else:
                    _parallel_worlds(plan_path, pending, count, time.monotonic() + wall_budget_s, progress)
            result = report(plan_path)
            receipt["status"] = "complete" if result.get("complete") else "report_incomplete"
            return result
        except BaseException as error:
            receipt.update(status="error", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            write_json(receipt_path, receipt)


def _execute(plan_path, wall_budget_s, study_progress, *, world_id=None, deadline=None, stop_event=None):
    from .calibration import environment, make_world, source_identity
    from .runner import run_episode
    data = load_plan(plan_path); directory = Path(plan_path).parent
    records = []; profiles = []; completed = 0; wall_start = time.perf_counter()
    deadline = time.monotonic() + wall_budget_s if deadline is None else deadline
    if world_id is not None and world_id not in {w["id"] for w in data["worlds"]}:
        raise ValueError("Unscheduled profiling world")
    def check_budget():
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Profiling interrupted after another world failed; partial attempt retained")
        if time.monotonic() > deadline:
            raise RuntimeError("Profiling wall budget reached; partial attempt retained, resume explicitly")
    for w in data["worlds"]:
        if world_id is not None and w["id"] != world_id: continue
        check_budget()
        done = directory / w["id"] / "complete.json"
        if done.exists():
            saved = json.loads(done.read_text())
            validate_world_output(saved, w, data)
            completed += len(saved["records"])
            study_progress.update(f"{w['id']}: complete world retained; skipped", advance=0)
            continue
        folder = directory / w["id"]; folder.mkdir(exist_ok=True)
        attempt_no = 1
        while (folder / f"attempt_{attempt_no:03d}").exists():
            attempt_no += 1
        attempt = fresh(folder / f"attempt_{attempt_no:03d}")
        terrain, _ = make_world(w["case"])
        if world_identity(terrain) != w["world_id"]:
            raise ValueError("Reconstructed world differs from the design")
        source = source_identity(version=2)["sha256"]; env = environment()
        stack = "profiling-" + source[:16]
        contacts = []; world_records = []; world_profiles = []; query_files = []
        seed_index = 0; scout_cost_s = 0.; scout_penalized_s = 0.; scout_work_j = 0.; scout_work_known = True
        scout_safe = 0; scout_failures = 0
        scout_id = digest([data["id"], w["id"], w["scout"], w["sensor_seeds"][:len(w["scout"])]])

        def episode(r, *, phase, label, sensor_seed, memory, delivery_id=""):
            nonlocal completed
            check_budget()
            traverse = f"{w['id']}_{label}"
            t = replace(terrain, start=tuple(r["start"]), goal=tuple(r["goal"]), notes=dict(terrain.notes))
            dx, dy = np.asarray(r["goal"]) - np.asarray(r["start"][:2])
            travel = f"bearing_{math.degrees(math.atan2(dy, dx)):.1f}_deg"
            ctx = dict(world_id=w["world_id"], stack_id=stack, config_hash=data["config_hash"],
                       evaluator_id=EVALUATOR, traverse_id=traverse, phase=phase,
                       memory_condition="retained" if memory is not None else "cleared",
                       sensor_seed=sensor_seed, travel_direction=travel)
            observer = ObservationRecorder(attempt / (label + ".csv"), context=ctx, start=r["start"], goal=r["goal"])
            start = time.perf_counter()
            label_ui = f"{w['id']} {phase.upper()} {ctx['memory_condition']}"
            study_progress.update(f"{label_ui} | starting | {len(contacts)} saved contact summaries", advance=0)

            def progress(p):
                check_budget()
                study_progress.update(
                    f"{label_ui} | Sim {p['simulation_s']:.1f}/{data['horizon_s']:g}s | "
                    f"eligible {observer.counts.get('qualified', 0)} | "
                    f"RTF {p.get('real_time_factor', 0.):.1f} | {p['stage']}", advance=0)

            try:
                outcome, _, _ = run_episode(kind=w["case"]["layout"]["base_kind"], seed=terrain.seed,
                    strategy=data["strategy"], cfg=data["cfg"],
                    terrain_override=t, sensor_seed=sensor_seed, max_time=data["horizon_s"],
                    diagnostics=False, sample_cb=observer, initial_contacts=memory,
                    progress_cb=progress, progress_interval_s=1.)
            finally:
                observer.close()
            if outcome["failure"] in ("execution_body_invariant", "software_error"):
                write_json(attempt / (label + "_failed_outcome.json"), outcome)
                raise RuntimeError("Native integrity failure: " + outcome["failure"])
            elapsed = time.perf_counter() - start
            energy = (outcome.get("energy") or {}).get("positive_work_j")
            record = dict(**ctx, delivery_id=delivery_id, scouting_id=scout_id,
                design_id=data["id"], source_id=source, environment=env,
                start=r["start"], goal=r["goal"], horizon_s=data["horizon_s"],
                raw_goal=outcome["success"], safe_success=outcome["safe_success"],
                terminal_reason=outcome["failure"], violations=outcome["violations"],
                mission_time_s=outcome["time"], penalized_time_s=outcome["capped_mission_time_s"],
                positive_work_j=energy, wall_s=elapsed, eligible_count=observer.counts.get("qualified", 0),
                sample_count=observer.counts.get("samples", 0),
                observation_path=str(observer.path.relative_to(directory)),
                memory_contact_count=0 if memory is None else len(memory.contacts))
            write_json(attempt / (label + "_outcome.json"), outcome)
            world_records.append(record); world_profiles.extend(observer.profiles())
            completed += 1
            study_progress.update(f"{label_ui} | {record['terminal_reason'] or 'goal'} | "
                f"safe={bool(record['safe_success'])} | eligible {record['eligible_count']}",
                outcome="goal" if record["safe_success"] else record["terminal_reason"] or "non_safe_goal")
            return observer.contacts(), record

        try:
            for j, r in enumerate(w["scout"]):
                memory = ContactMemory(w["world_id"], data["config_hash"], w["n"], w["res"], list(contacts)) if contacts else None
                added, record = episode(r, phase="scout", label=f"scout_{j:02d}",
                                        sensor_seed=w["sensor_seeds"][seed_index], memory=memory)
                seed_index += 1; contacts.extend(added)
                scout_cost_s += record["mission_time_s"]
                scout_penalized_s += record["penalized_time_s"]
                scout_safe += int(record["safe_success"]); scout_failures += int(not record["safe_success"])
                if record["positive_work_j"] is None: scout_work_known = False
                else: scout_work_j += record["positive_work_j"]
            memory = ContactMemory(w["world_id"], data["config_hash"], w["n"], w["res"], contacts)
            memory.save(attempt / "contact_memory.json")
            for repeat in range(data["repeats"]):
                for j, r in enumerate(w["delivery"]):
                    seed = w["sensor_seeds"][seed_index]; seed_index += 1
                    # Alternate order across worlds/repetitions; both still share one exact memory file.
                    arms = ("cleared", "retained") if (w["case"]["layout"]["seed"] + repeat + j) % 2 else ("retained", "cleared")
                    for arm in arms:
                        _, rec = episode(r, phase="deliver", label=f"deliver_{repeat:02d}_{j:02d}_{arm}",
                            sensor_seed=seed, memory=memory if arm == "retained" else None,
                            delivery_id=f"query_{repeat:02d}_{j:02d}")
                        rec.update(scouting_time_s=scout_cost_s, scouting_penalized_time_s=scout_penalized_s,
                            scouting_work_j=scout_work_j if scout_work_known else None,
                            scouting_safe_traverses=scout_safe, scouting_unsafe_or_failed_traverses=scout_failures,
                            total_time_s=scout_cost_s + rec["mission_time_s"],
                            total_penalized_time_s=scout_penalized_s + rec["penalized_time_s"],
                            whole_protocol_safe_success=bool(scout_failures == 0 and rec["safe_success"]),
                            total_positive_work_j=(scout_work_j + rec["positive_work_j"])
                                if scout_work_known and rec["positive_work_j"] is not None else None)
                        if arm == "cleared": query_files.append(rec["observation_path"])
            paired_outcomes(world_records)
            saved = dict(schema=SCHEMA, design_id=data["id"], records=world_records,
                         profiles=world_profiles, query_files=query_files,
                         memory_path=str((attempt / "contact_memory.json").relative_to(directory)))
            validate_world_output(saved, w, data)
            temporary = done.with_suffix(".tmp"); write_json(temporary, saved); temporary.replace(done)
            records.extend(world_records); profiles.extend(world_profiles)
        except BaseException as error:
            study_progress.update(f"{w['id']}: {type(error).__name__}; partial attempt retained", outcome="error", advance=0)
            write_json(attempt / "error.json", dict(type=type(error).__name__, message=str(error),
                completed_records=world_records, interpretation="world incomplete; partial attempts excluded from aggregate"))
            raise
    study_progress.update("Collection finished; preparing report after closing progress display", advance=0)


def report(plan_path):
    from .calibration import block_ci
    from .mapping import BeliefMap
    data = load_plan(plan_path); directory = Path(plan_path).parent
    records = []; profiles = []; predictions = []; missing = []; memory_maps = {}; memory_cells = []
    incomplete_attempts = []
    for w in data["worlds"]:
        path = directory / w["id"] / "complete.json"
        if not path.exists():
            missing.append(w["id"])
            for attempt in sorted(path.parent.glob("attempt_*")):
                if attempt.is_dir():
                    incomplete_attempts.append(dict(world=w["id"], path=str(attempt.relative_to(directory)),
                        error_path=str((attempt / "error.json").relative_to(directory))
                            if (attempt / "error.json").exists() else None))
            continue
        saved = json.loads(path.read_text())
        validate_world_output(saved, w, data)
        records.extend(saved["records"]); profiles.extend(saved["profiles"])
        memory = ContactMemory.load(directory / saved["memory_path"])
        scout_ids = {r["traverse_id"] for r in saved["records"] if r["phase"] == "scout"}
        if any(c["traverse_id"] not in scout_ids for c in memory.contacts):
            raise ValueError("Memory contains a contact outside the shared scouting history")
        queries = []
        query_records = {r["observation_path"]: r for r in saved["records"] if r["phase"] == "deliver" and r["memory_condition"] == "cleared"}
        for q in saved["query_files"]:
            with (directory / q).open(newline="") as f: rows = list(csv.DictReader(f))
            for row in rows:
                if any(str(row[k]) != str(query_records[q][k]) for k in
                       ("world_id", "traverse_id", "config_hash", "evaluator_id", "sensor_seed", "phase", "memory_condition")):
                    raise ValueError("Query sample identity differs from its manifest")
            queries.extend(rows)
        def belief():
            cfg = data["cfg"]
            return BeliefMap(w["n"], w["res"], v_max=cfg["v_max"], cfg=cfg,
                prior_soft=cfg["prior_soft"], prior_strength=cfg["prior_strength"],
                soft_prior_level=cfg["soft_prior_level"], prior_slope_deg=cfg["prior_slope_deg"],
                prior_slope_std=cfg["prior_slope_std"])
        retained = belief(); memory.apply(retained, w["world_id"])
        direct = np.zeros((w["n"], w["n"]), bool)
        for contact in memory.contacts: direct[contact["iy"], contact["ix"]] = True
        mass = retained.a_soft + retained.a_firm
        support = mass > data["cfg"]["prior_strength"] + 1e-8
        provenance = np.where(direct, 2, np.where(support, 1, 0))
        memory_maps[w["world_id"]] = (provenance, w["res"])
        for iy, ix in np.argwhere(support | direct):
            memory_cells.append(dict(world_id=w["world_id"], iy=int(iy), ix=int(ix),
                p_soft=float(retained.a_soft[iy, ix] / mass[iy, ix]), evidence_mass=float(mass[iy, ix]),
                provenance="direct_contact_cell" if direct[iy, ix] else "native_contact_kernel_inference",
                uncertainty_kind="native_beta_evidence_not_calibrated_probability"))
        predictions.extend(fixed_query_scores(memory, belief, queries, data["cfg"]))
    pairs = paired_outcomes(records)
    flat_records = [{k: v for k, v in r.items() if k != "environment"} for r in records]
    sources = {r["source_id"] for r in records}
    envs = {digest(r["environment"]) for r in records}
    mixed = len(sources) > 1 or len(envs) > 1
    complete = not missing and not mixed and len(records) == data["scheduled_episodes"] and all(r["pair_status"] == "complete" for r in pairs)
    out = directory / "report"; out.mkdir(exist_ok=True)
    write_csv(out / "profile_manifest.csv", flat_records, fields=None if flat_records else ["world_id", "traverse_id", "status"])
    write_csv(out / "profiles.csv", profiles, fields=list(profiles[0]) if profiles else ["world_id", "traverse_id", "eligible_count"])
    reps = repeatability(profiles)
    write_csv(out / "repeatability.csv", reps, fields=list(reps[0]) if reps else ["world_id", "repeatability_status"])
    write_csv(out / "paired_outcomes.csv", pairs, fields=list(pairs[0]) if pairs else ["world_id", "pair_status"])
    deliveries = [r for r in flat_records if r["phase"] == "deliver"]
    write_csv(out / "profile_results.csv", deliveries, fields=list(deliveries[0]) if deliveries else ["world_id", "memory_condition", "safe_success"])
    write_csv(out / "prediction_queries.csv", predictions, fields=list(predictions[0]) if predictions else ["world_id", "arm", "brier"])
    write_csv(out / "memory_cells.csv", memory_cells, fields=list(memory_cells[0]) if memory_cells else ["world_id", "provenance", "p_soft"])
    world_deltas = []
    for world in sorted({p["world_id"] for p in pairs}):
        values = [p["safe_goal_delta"] for p in pairs if p["world_id"] == world and p["pair_status"] == "complete"]
        if values: world_deltas.append(float(np.mean(values)))
    summaries = []
    for w in data["worlds"]:
        for arm in ("retained", "cleared"):
            rows = [r for r in predictions if r["world_id"] == w["world_id"] and r["arm"] == arm]
            if rows:
                # One query-traverse mean, then equal weight per query traverse.
                ids = sorted({r["query_traverse_id"] for r in rows})
                means = [np.mean([r["brier"] for r in rows if r["query_traverse_id"] == key]) for key in ids]
                summaries.append(dict(world_id=w["world_id"], arm=arm, query_traverses=len(ids),
                    eligible_samples=len(rows), brier_mean_of_traverses=float(np.mean(means)),
                    interpretation="experienced_slip_label_prediction_not_calibrated_terrain_truth"))
    write_csv(out / "prediction_results.csv", summaries, fields=list(summaries[0]) if summaries else ["world_id", "arm", "brier_mean_of_traverses"])
    status = dict(schema=SCHEMA, complete=complete, missing_worlds=missing,
        mixed_sources_or_environments=mixed, completed_episodes=len(records), scheduled_episodes=data["scheduled_episodes"],
        native_status="complete" if complete else "incomplete_or_mixed" if records or incomplete_attempts else "not_run",
        incomplete_attempts=incomplete_attempts,
        independent_worlds=len(world_deltas),
        safe_goal_delta=float(np.mean(world_deltas)) if world_deltas and not mixed else None,
        world_block_ci95=block_ci(world_deltas) if len(world_deltas) >= 2 and not mixed else None,
        repeated_scout_strata=sum(r["distinct_traverse_count"] > 1 for r in reps),
        retention_activated=any(r["memory_condition"] == "retained" and r["memory_contact_count"] > 0 for r in deliveries),
        memory_benefit="not_established" if not complete else "inspect_paired_outcomes_and_uncertainty",
        limitations=["Same-world contact-memory study; no SOTA or new-world claim.",
                     "Shared finite scouting is charged separately and in every delivery arm.",
                     "Delivery safe_success excludes prior scouting; whole_protocol_safe_success includes it.",
                     "Failed/unsafe scout traverses are retained; no physical safety guarantee.",
                     "Each traverse restarts at its declared pose; this is not continuous multi-goal exploration.",
                     "Reset/relocation time and energy are not modeled; totals describe recorded episode effort only.",
                     "Cell samples are correlated; uncertainty resamples worlds, not ticks.",
                     "Frozen-query Brier scores use the same cleared-arm contacts for both maps.",
                     "Beta evidence is not calibrated terrain or failure probability."])
    write_json(out / "status.json", status)
    (out / "profiling_limits.md").write_text("# Profiling status\n\n" + json.dumps(status, indent=2) + "\n")
    if profiles: plot_profiles(out, profiles, reps, memory_maps)
    print(json.dumps(status, indent=2))
    return status


def plot_profiles(out, profiles, reps, memory_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for world in sorted({r["world_id"] for r in profiles}):
        rows = [r for r in profiles if r["world_id"] == world and r["phase"] == "scout"]
        if not rows: continue
        provenance, res = memory_maps[world]
        half = (provenance.shape[0] - 1) * res / 2
        fig, grid = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        axes = grid.ravel()
        sc = axes[0].scatter([r["x_m"] for r in rows], [r["y_m"] for r in rows],
            c=[r["slip_mean"] for r in rows], vmin=0, vmax=1, cmap="viridis", s=13)
        fig.colorbar(sc, ax=axes[0], label="Mean eligible slip")
        axes[0].set(title="Measured contact locations only", xlabel="x (m)", ylabel="y (m)",
                    aspect="equal", xlim=(-half, half), ylim=(-half, half))
        for tid in sorted({r["traverse_id"] for r in rows}):
            r = sorted((r for r in rows if r["traverse_id"] == tid), key=lambda r: r["station_m"])
            bearing = r[0]["travel_direction"].removeprefix("bearing_").removesuffix("_deg")
            axes[1].scatter([q["station_m"] for q in r], [q["slip_mean"] for q in r], s=5,
                label=f"{tid.rsplit('_scout_', 1)[-1]} ({bearing}°)")
        axes[1].set(title="Per-traverse spatial profiles", xlabel="Distance along requested direction (m)", ylabel="Mean eligible slip", ylim=(0, 1))
        axes[1].legend(title="Scout pass", fontsize=7)
        repeated = [r for r in reps if r["world_id"] == world and r["between_traverse_sd"] is not None]
        if repeated:
            deviations = [r["between_traverse_sd"] for r in repeated]
            axes[2].hist(deviations, bins=15, range=(0., max(.05, max(deviations) * 1.05)))
        else: axes[2].text(.5, .5, "No repeated matched strata", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set(title="Direction and speed matched repeats", xlabel="SD between traverse means", ylabel="Cell strata")
        from matplotlib.colors import ListedColormap
        im = axes[3].imshow(provenance, origin="lower", extent=(-half, half, -half, half),
            vmin=-.5, vmax=2.5, cmap=ListedColormap(["#F0F0F0", "#8FB9D2", "#173E62"]))
        bar = fig.colorbar(im, ax=axes[3], ticks=[0, 1, 2])
        bar.ax.set_yticklabels(["Unknown", "Kernel inference", "Contact cell"])
        axes[3].set(title="Retained contact evidence provenance", xlabel="x (m)", ylabel="y (m)")
        for ext in ("png", "svg"): fig.savefig(out / f"terrain_profile_{world[:12]}.{ext}", dpi=180)
        plt.close(fig)


def audit(out, evidence=ROOT / "evidence"):
    """Audit genuine supplied evidence; never manufacture missing trajectories."""
    evidence = Path(evidence).resolve()
    source = evidence / "final_audit/failure_traces/failed_case_audit.json.gz"
    snapshots = sorted((evidence / "consolidated/frozen").glob("*.npz"))
    if not source.is_file() or not snapshots:
        raise ValueError("Provide the research archive's evidence directory with --evidence")
    snapshot = snapshots[0]
    data = json.loads(gzip.decompress(source.read_bytes()))
    out = fresh(out)
    rows = []; transitions = []
    for entry in data:
        for arm in ("omr", "reactive"):
            trace = entry[arm]; values = trace["transitions"]
            known = [eligibility(r["proprio"], {})[1] for r in values]
            rows.append(dict(case=entry["family"], arm=arm, reported_ticks=trace["n"],
                retained_transitions=len(values), qualification_known=sum(not k.startswith("unknown") for k in known),
                qualified_count=sum(k == "qualified" for k in known),
                full_trajectory=False, independent_repeat_traverses=False,
                source=str(source.relative_to(evidence))))
            for r, state in zip(values, known):
                transitions.append(dict(case=entry["family"], arm=arm, t_s=r["t"],
                    x_m=r["xy"][0], y_m=r["xy"][1], slip_ema=r["proprio"].get("slip_ema"),
                    body_v_mps=r["proprio"].get("v"), eligibility_status=state,
                    scope="archived_sparse_transition_not_aligned_native_profile"))
    write_csv(out / "archive_coverage.csv", rows)
    write_csv(out / "archived_transitions.csv", transitions)
    meta = json.loads(snapshot.with_suffix(".json").read_text())
    with np.load(snapshot, allow_pickle=False) as a:
        n = meta["N"]; res = meta["res"]
        p_soft = a["a_soft"] / (a["a_soft"] + a["a_firm"])
        observed = a["n_obs"] > 0
        prior_mass = meta["cfg"].get("prior_strength", 2.)
        support = a["a_soft"] + a["a_firm"] > prior_mass + 1e-8
        cells = []
        for iy, ix in np.argwhere(support | observed):
            cells.append(dict(snapshot_id=snapshot.stem, iy=int(iy), ix=int(ix),
                x_m=float(ix * res - (n - 1) * res / 2), y_m=float(iy * res - (n - 1) * res / 2),
                p_soft=float(p_soft[iy, ix]), evidence_mass=float(a["a_soft"][iy, ix] + a["a_firm"][iy, ix]),
                lidar_count=int(a["n_obs"][iy, ix]), stored_slope_deg=float(a["slope"][iy, ix]),
                stored_roughness_m=float(a["rough"][iy, ix]), geometry_dirty=meta["dirty"],
                evidence_provenance="mixed_existing_map_sources_not_separable",
                contact_count="unknown", distinct_traverse_count="unknown"))
        write_csv(out / "archived_belief_cells.csv", cells)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        half = (n - 1) * res / 2; extent = (-half, half, -half, half)
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
        image = ax[0].imshow(np.ma.masked_where(~support, p_soft), origin="lower", extent=extent, vmin=0, vmax=1, cmap="viridis")
        fig.colorbar(image, ax=ax[0], label="Stored soft-ground belief")
        ax[0].set_title("Stored mixed-source soil evidence")
        seen_image = ax[1].imshow(observed, origin="lower", extent=extent, vmin=0, vmax=1, cmap="Greys")
        seen_bar = fig.colorbar(seen_image, ax=ax[1], ticks=[0, 1])
        seen_bar.ax.set_yticklabels(["Unobserved", "Observed"])
        ax[1].set_title("Observed geometry cells")
        rough_image = ax[2].imshow(np.ma.masked_where(~observed, a["rough"]), origin="lower", extent=extent,
                                  cmap="magma", vmin=0, vmax=max(.01, float(np.max(a["rough"]))))
        fig.colorbar(rough_image, ax=ax[2], label="Stored roughness (m)")
        ax[2].set_title("Stored roughness cache" + (" (dirty)" if meta["dirty"] else ""))
        for x in ax: x.set(xlabel="x (m)", ylabel="y (m)")
        fig.suptitle("Archived belief query — no repeat-traverse or current-performance claim")
        for ext in ("png", "svg"): fig.savefig(out / ("archived_belief." + ext), dpi=180)
        plt.close(fig)
    status = dict(schema=SCHEMA, scope="audit_of_supplied_historical_evidence_zero_new_missions",
        source=str(source.relative_to(evidence)), source_sha256=__import__("hashlib").sha256(source.read_bytes()).hexdigest(),
        cases=len(data), policy_records=len(rows), retained_transitions=len(transitions),
        reported_ticks=sum(r["reported_ticks"] for r in rows),
        qualified_transitions=sum(r["qualified_count"] for r in rows),
        qualification_known_transitions=sum(r["qualification_known"] for r in rows),
        snapshot=str(snapshot.relative_to(evidence)), snapshot_scope=meta["scope"],
        repeated_profile_goal="not_addressed_by_supplied_evidence",
        retained_memory_benefit="not_addressed_by_supplied_evidence",
        native_status="not_run_by_this_audit", observations="sparse mixed-time transitions; no missing fields inferred")
    write_json(out / "status.json", status)
    (out / "README.md").write_text("# Supplied evidence audit\n\n" + json.dumps(status, indent=2) +
        "\n\nThe map figure describes one archived belief, selected by filename, not by outcome. "
        "LiDAR counts are not contact counts. Different policies are not repeat passes. "
        "The archive does not establish repeated-path terrain characterization or memory benefit.\n")
    print(json.dumps(status, indent=2)); return status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); s = p.add_subparsers(dest="command", required=True)
    a = s.add_parser("audit", help="audit supplied historical evidence; zero missions")
    a.add_argument("--out", required=True)
    a.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    a = s.add_parser("plan", help="freeze finite scouting and paired delivery; zero missions")
    a.add_argument("--out", required=True); a.add_argument("--world-seeds", type=int, nargs="+", default=[1300008])
    a.add_argument("--variant", choices=("nominal", "short_strip", "large_patch", "two_patches"), default="short_strip")
    a.add_argument("--appearance", choices=("hidden", "visible"), default="hidden")
    a.add_argument("--config", default=str(ROOT / "configs/experiments/profiling_reference.json"))
    a.add_argument("--scout-passes", type=int, default=4); a.add_argument("--delivery-repeats", type=int, default=1)
    a.add_argument("--horizon", type=float, default=160.)
    a.add_argument("--routes", help="JSON with explicit scout/delivery start and goal arrays")
    a = s.add_parser("run", help="run/resume whole-world jobs sequentially; requires native dependencies")
    a.add_argument("--plan", required=True)
    a.add_argument("--wall-budget-s", type=float, default=600., help="soft wall-time cap checked at progress boundaries")
    a.add_argument("--workers", type=int, default=1, help="spawn independent worlds in parallel; capped by cores and pending worlds")
    a = s.add_parser("report", help="rebuild tables and figures from complete world jobs; zero missions")
    a.add_argument("--plan", required=True)
    args = p.parse_args(argv)
    if args.command == "audit": audit(args.out, args.evidence)
    elif args.command == "plan":
        create_plan(args.out, seeds=args.world_seeds, variant=args.variant, appearance=args.appearance,
            cfg=configuration.load(args.config), passes=args.scout_passes, repeats=args.delivery_repeats,
            horizon=args.horizon, routes=json.loads(Path(args.routes).read_text()) if args.routes else None)
    elif args.command == "run": execute(args.plan, args.wall_budget_s, workers=args.workers)
    else: report(args.plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
