"""Prospective qualification of a reusable static operating configuration.

This module does not alter simulation or navigation. Qualification is empirical
and scoped to a frozen protocol, not a guarantee for every possible mission.
"""
from __future__ import annotations
from .configuration import compatible_resolved
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
from . import calibration as c, benchmarking as b, missions as ms
from .configuration import load as load_configuration

PROTOCOL = "operating_checkpoint_v1"
DEFAULT_CRITERIA = dict(min_validation_worlds=20, min_safe_rate=.90,
                        min_condition_safe_rate=.80, max_violation_rate=.01,
                        forbidden_failures=["rollover", "off_map"])
QUALIFICATION_SCOPE = (
    "Empirical operating checkpoint for the declared simulator, robot, terrain "
    "families, sensing and 160 s horizon. No universal mission, real-desert, "
    "formal-safety or population success-probability guarantee."
)


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(c.clean(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def family(case):
    """Physical world seeds remain grouped across variants and appearances."""
    if isinstance(case,dict) and case.get("protocol")=="omr_stack_case_v1":
        if case.get("recipe")=="saved_suite":
            return family(case["entry"]["case"])
        if case.get("recipe")=="traction_stress_v1":
            seed=case.get("seed")
            if type(seed) is not int:raise ValueError("Physical world seed must be an integer")
            return seed
        raise ValueError("Unknown stack comparison terrain recipe")
    if not isinstance(case, dict) or not isinstance(case.get("layout"), dict):
        raise ValueError("Development history needs canonical cases with physical layout seeds")
    seed = case["layout"].get("seed")
    if type(seed) is not int: raise ValueError("Physical world seed must be an integer")
    return seed


def development_history(paths):
    if not paths or ("none" in paths and paths != ["none"]):
        raise ValueError("Declare development JSON inputs or the explicit value 'none'")
    records, used = [], set()
    for item in paths:
        if item == "none": continue
        path = Path(item)
        raw = path.read_bytes(); data = json.loads(raw)
        cases = data.get("cases")
        if isinstance(cases, dict):
            if not cases or any(not isinstance(values, list) for values in cases.values()):
                raise ValueError("Study history case phases must be lists")
            cases = [case for values in cases.values() for case in values]
        if data.get("protocol") == PROTOCOL:
            cases = data.get("validation_cases", []) + [entry["case"] for entry in data.get("preservation_entries", [])]
        if not isinstance(cases, list) or not cases:
            raise ValueError("Development input must expose canonical cases (search, RL metadata, calibration study or previous checkpoint plan): " + str(path))
        seeds = sorted({family(case) for case in cases}); used.update(seeds)
        records.append(dict(path=str(path), sha256=c.digest(data), world_seeds=seeds,
                            role="Declared candidate design/training/selection history"))
    return records, used


def make_plan(cfg_file, development, *, suite=ms.DEFAULT_SUITE, reference=ms.DEFAULT_REFERENCE,
              seed0=1700000, validation_worlds=20):
    if type(validation_worlds) is not int or validation_worlds < DEFAULT_CRITERIA["min_validation_worlds"]:
        raise ValueError("Qualification requires at least 20 independent validation worlds")
    if type(seed0) is not int: raise ValueError("Validation seed origin must be an integer")
    cfg = load_configuration(cfg_file)
    if cfg["information_mode"] != "normal":
        raise ValueError("Operating checkpoints require ordinary information_mode=normal")
    entries = ms.load_suite(suite)
    if len(entries) != 100: raise ValueError("Preservation contract requires the complete 100-mission suite")
    # Validate reference identity/completeness now, before any physics execution.
    reference_data = ms.read_json(reference)
    reference_rows = reference_data.get("paired_outcomes") if isinstance(reference_data, dict) else reference_data
    if not isinstance(reference_rows, list): raise ValueError("Invalid preservation reference")
    names = [ms.case_name(entry["case"]) for entry in entries]
    reference_names = [row["case"] for row in reference_rows]
    if len(set(reference_names)) != 100 or set(reference_names) != set(names):
        raise ValueError("Reference and complete saved suite differ")
    history, development_seeds = development_history(development)
    excluded = set(development_seeds) | {family(entry["case"]) for entry in entries}
    bank = c.read_json(ms.ROOT / "configs/failure_bank.json")
    built_in_development_seeds = sorted({item["seed"] for item in bank["cases"]})
    excluded.update(built_in_development_seeds)
    seeds, seed = [], seed0
    while len(seeds) < validation_worlds:
        if seed not in excluded: seeds.append(seed)
        seed += 1
    validation = [case for seed in seeds for case in b.canonical_cases(seed, 1)]
    data = dict(protocol=PROTOCOL, candidate_kind="static_parameters", strategy="omr",
                cfg=cfg, cfg_sha256=c.digest(cfg), horizon_s=ms.HORIZON_S,
                criteria=dict(DEFAULT_CRITERIA),
                operating_domain=dict(platform="Supplied Husky-class PyBullet simulator", horizon_s=160.0,
                    terrain_family="feshfesh canonical nominal, short_strip and large_patch layouts",
                    conditions=sorted({b.condition(case) for case in validation}),
                    information_mode="normal", scope="Fixed declared generator, sensors, dynamics and policy; no guarantee for arbitrary terrain or hardware"),
                preservation_entries=entries,
                preservation_reference=reference_data, development_history=history,
                undeclared_development_caveat="Only declared histories and built-in development banks can be checked. Declare every data-dependent selection/training input.",
                declared_untuned=development == ["none"],
                built_in_development_seeds=built_in_development_seeds,
                built_in_development_provenance=dict(file="configs/failure_bank.json", sha256=c.digest(bank)),
                validation_seed_origin=seed0,
                excluded_world_seeds=sorted(excluded), validation_cases=validation,
                source_at_design=c.source_identity(), environment_at_design=c.environment(),
                interpretation=QUALIFICATION_SCOPE)
    data["id"] = c.digest(data)[:20]
    return data


def validate_plan(plan):
    if plan.get("protocol") != PROTOCOL or plan.get("candidate_kind") != "static_parameters":
        raise ValueError("Unsupported checkpoint protocol or candidate type")
    if plan.get("id") != c.digest({k:v for k,v in plan.items() if k != "id"})[:20]:
        raise ValueError("Saved plan was modified; create a new prospective plan")
    if plan["cfg_sha256"] != c.digest(plan["cfg"]): raise ValueError("Candidate configuration identity changed")
    if plan["cfg"].get("information_mode") != "normal":
        raise ValueError("Operating checkpoints require ordinary information")
    if plan["strategy"] != "omr" or plan["horizon_s"] != 160.0:
        raise ValueError("This checkpoint protocol fixes OMR and the nominal 160 s horizon")
    if plan["criteria"] != DEFAULT_CRITERIA:
        raise ValueError("Protocol v1 criteria are fixed; use a new protocol version for a changed acceptance policy")
    entries = plan["preservation_entries"]; validation = plan["validation_cases"]
    if len(entries) != 100 or len({ms.case_name(x["case"]) for x in entries}) != 100:
        raise ValueError("Checkpoint preservation suite must contain 100 distinct cases")
    if not validation or len({x["id"] for x in validation}) != len(validation):
        raise ValueError("Empty or duplicate validation cases")
    declared_development = {seed for history in plan["development_history"] for seed in history["world_seeds"]}
    required_exclusions = declared_development | {family(entry["case"]) for entry in entries}
    built_in = plan.get("built_in_development_seeds")
    if not isinstance(built_in, list) or not built_in or any(type(seed) is not int for seed in built_in):
        raise ValueError("Plan needs frozen built-in development world families")
    required_exclusions.update(built_in)
    if not required_exclusions <= set(plan["excluded_world_seeds"]):
        raise ValueError("Development and preservation exclusions were removed")
    seeds = {family(case) for case in validation}
    if len(seeds) < plan["criteria"]["min_validation_worlds"] or seeds & set(plan["excluded_world_seeds"]):
        raise ValueError("Insufficient or leaked validation world families")
    if len(validation) != 5 * len(seeds): raise ValueError("Validation requires five conditions per world family")
    expected = {c.digest(x) for seed in seeds for x in b.canonical_cases(seed, 1)}
    if {c.digest(x) for x in validation} != expected:
        raise ValueError("Validation must retain every declared canonical condition and sensor identity")
    # The guard also checks candidate keys and numeric ranges without changing it.
    if not compatible_resolved(plan["cfg"]): raise ValueError("Configuration is not resolved")


def jobs(plan):
    validate_plan(plan)
    values = [dict(split="preservation", index=i, case=entry["case"], expected_physical=entry["physical_sha256"])
              for i, entry in enumerate(plan["preservation_entries"])]
    values += [dict(split="validation", index=i, case=case, expected_physical=None)
               for i, case in enumerate(plan["validation_cases"])]
    for item in values: item["job_key"] = c.digest([plan["id"], item])[:24]
    return values


def execute_job(args):
    """Same native engine and parameters; only result collection is new."""
    plan, job = args
    row = dict(**{k:v for k,v in job.items() if k!="capture_prefix"}, plan_id=plan["id"], cfg_sha256=plan["cfg_sha256"],
               execution_source_sha256=c.source_identity()["sha256"],
               execution_environment=c.environment(), status="error")
    try:
        from .runner import run_episode
        terrain, physical = c.make_world(job["case"])
        if job["expected_physical"] and physical != job["expected_physical"]:
            raise ValueError("Saved physical world identity differs")
        case = job["case"]
        from .snapshots import capturing
        prefix=job.get("capture_prefix")
        with capturing(prefix) as capture:
            result, _, _ = run_episode(kind=case["layout"]["base_kind"], seed=case["layout"]["seed"],
                                 strategy=plan["strategy"], cfg=plan["cfg"], max_time=plan["horizon_s"],
                                 terrain_override=terrain, sensor_seed=case["sensor_seed"])
        snapshots=[] if capture is None else capture.finish(result)
        row.update(failure_snapshots=snapshots)
        row.update(status="complete", physical_sha256=physical,
                   result=ms.record(job["index"], dict(case=case), result),
                   work_model=(result.get("energy") or {}).get("model"))
    except Exception as error:
        import traceback
        row.update(error=str(error), traceback=traceback.format_exc())
    return c.clean(row)


def validated_rows(plan, rows, *, require_complete=False):
    expected = {job["job_key"]:job for job in jobs(plan)}
    found = {}; physical = {}
    for row in rows:
        key = row.get("job_key")
        if key in found: raise ValueError("Duplicate checkpoint job; evidence cannot be counted twice")
        if key not in expected: raise ValueError("Unknown checkpoint job")
        if row.get("plan_id") != plan["id"] or row.get("cfg_sha256") != plan["cfg_sha256"]:
            raise ValueError("Checkpoint task or configuration mismatch")
        job = expected[key]
        if any(row.get(k) != job[k] for k in ("case", "split", "index", "expected_physical")):
            raise ValueError("Checkpoint case or treatment identity mismatch")
        if row.get("status") not in ("complete", "error"): raise ValueError("Unknown checkpoint execution status")
        if row["status"] == "complete":
            if not isinstance(row.get("execution_source_sha256"), str) or not row["execution_source_sha256"]:
                raise ValueError("Missing execution source provenance")
            if not isinstance(row.get("execution_environment"), dict) or not row["execution_environment"]:
                raise ValueError("Missing execution environment provenance")
            if not isinstance(row.get("physical_sha256"), str) or not row["physical_sha256"]:
                raise ValueError("Missing physical world identity")
            if job["expected_physical"] and row["physical_sha256"] != job["expected_physical"]:
                raise ValueError("Preservation physical world differs")
            layout = c.digest(row["case"]["layout"])
            if layout in physical and physical[layout] != row["physical_sha256"]:
                raise ValueError("Paired appearances use different physical worlds")
            physical[layout] = row["physical_sha256"]
            result = row.get("result")
            if not isinstance(result, dict): raise ValueError("Completed checkpoint job lacks result")
            ms.validate_records([result], [dict(case=x["case"]) for x in plan["preservation_entries"]]
                                if job["split"] == "preservation" else [dict(case=x) for x in plan["validation_cases"]],
                                [job["index"]])
            if result.get("condition") != b.condition(job["case"]): raise ValueError("Result condition mismatch")
            failure = result.get("failure")
            if ((result["goal"] and failure is not None) or
                    (not result["goal"] and (not isinstance(failure, str) or not failure))):
                raise ValueError("Goal/failure evidence is inconsistent")
            if result["time"] > plan["horizon_s"] + .100001 or result["hazard_time"] > result["time"] + 1e-8:
                raise ValueError("Impossible result duration")
            work = result.get("positive_work_j")
            if work is not None and (isinstance(work, bool) or not isinstance(work, (int, float)) or not math.isfinite(work) or work < 0):
                raise ValueError("Invalid mechanical work")
        found[key] = row
    missing = sorted(set(expected) - set(found))
    errors = [key for key,row in found.items() if row["status"] != "complete"]
    if require_complete and (missing or errors): raise ValueError("Checkpoint evidence is incomplete or contains software errors")
    return found, missing, errors


def preservation_comparison(plan, rows):
    """Use the project's existing outcome-preservation definition, not exact fields."""
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        suite = Path(directory)/"suite.json"; reference = Path(directory)/"reference.json"
        write_atomic(suite, plan["preservation_entries"])
        write_atomic(reference, plan["preservation_reference"])
        return ms.compare(rows, reference, suite_path=suite)


def metrics(rows, horizon=160.):
    if not rows: return None
    condition = {}
    for name in sorted({row["condition"] for row in rows}):
        values = [row for row in rows if row["condition"] == name]
        condition[name] = dict(n=len(values), safe_goals=sum(row["safe"] for row in values),
                               safe_rate=sum(row["safe"] for row in values)/len(values))
    safe = sum(row["safe"] for row in rows)
    works = [row.get("positive_work_j") for row in rows]
    total_work = sum(works) if all(value is not None for value in works) else None
    return dict(n=len(rows), goals=sum(row["goal"] for row in rows), safe_goals=safe, safe_rate=safe/len(rows),
                violation_episodes=sum(row["violations"] > 0 for row in rows),
                violation_rate=sum(row["violations"] > 0 for row in rows)/len(rows),
                failure_counts=dict(Counter(row.get("failure") for row in rows if not row["goal"])),
                capped_all_attempt_time_s=statistics.mean(min(row["time"],horizon) if row["safe"] else horizon for row in rows),
                mean_hazard_time_s=statistics.mean(row["hazard_time"] for row in rows),
                total_positive_work_j=total_work,
                positive_work_per_safe_mission_j=total_work/safe if total_work is not None and safe else None,
                conditions=condition)


def qualify(plan, rows):
    found, missing, errors = validated_rows(plan, rows)
    complete = [row for row in found.values() if row["status"] == "complete"]
    preservation = [row["result"] for row in complete if row["split"] == "preservation"]
    validation = [row["result"] for row in complete if row["split"] == "validation"]
    sources = sorted({row["execution_source_sha256"] for row in complete})
    environments = sorted({c.digest(row["execution_environment"]) for row in complete})
    report = dict(protocol=PROTOCOL, plan_id=plan["id"], candidate_kind=plan["candidate_kind"],
                  cfg_sha256=plan["cfg_sha256"], status="unqualified", qualified=False,
                  missing_jobs=missing, software_errors=errors, failed_gates=[],
                  execution_sources=sources, environment_identities=environments,
                  preservation_metrics=metrics(preservation), validation_metrics=metrics(validation),
                  preservation_comparison=None, interpretation=QUALIFICATION_SCOPE)
    if missing or errors: report["failed_gates"].append("complete_error_free_evidence")
    from .runtime import invariant_failure
    if any(invariant_failure(row) for row in complete):
        report["failed_gates"].append("software_execution_invariant")
    if len(sources) != 1: report["failed_gates"].append("single_consistent_execution_source")
    if len(environments) != 1: report["failed_gates"].append("single_consistent_execution_environment")
    if len(preservation) == 100:
        comparison = preservation_comparison(plan, preservation); report["preservation_comparison"] = comparison
        if not comparison["passed"]: report["failed_gates"].append("preservation_no_regression")
    else: report["failed_gates"].append("complete_100_mission_preservation")
    if any(row.get("failure") in plan["criteria"]["forbidden_failures"] for row in preservation):
        report["failed_gates"].append("preservation_hard_failures")
    m = report["validation_metrics"]; criteria = plan["criteria"]
    if len(validation) != len(plan["validation_cases"]): report["failed_gates"].append("complete_independent_validation")
    if m:
        if m["safe_rate"] + 1e-12 < criteria["min_safe_rate"]: report["failed_gates"].append("validation_safe_rate")
        if any(item["safe_rate"] + 1e-12 < criteria["min_condition_safe_rate"] for item in m["conditions"].values()):
            report["failed_gates"].append("validation_condition_safe_rate")
        if m["violation_rate"] > criteria["max_violation_rate"] + 1e-12: report["failed_gates"].append("validation_violation_rate")
        if any(m["failure_counts"].get(name, 0) for name in criteria["forbidden_failures"]): report["failed_gates"].append("validation_hard_failures")
    else: report["failed_gates"].append("validation_outcomes_available")
    # Intervals are descriptive and use grouped world families, not appearances.
    blocks = defaultdict(list)
    for row in complete:
        if row["split"] == "validation": blocks[family(row["case"])].append(float(row["result"]["safe"]))
    report["validation_world_blocks"] = len(blocks)
    report["uncertainty_note"] = "Grouped-world bootstrap is descriptive and can be degenerate when observed blocks agree. Finite validation does not establish a population guarantee."
    report["validation_safe_rate_block_ci95"] = c.block_ci([statistics.mean(blocks[key]) for key in sorted(blocks)]) if len(blocks)>1 else None
    report["preservation_pass"] = bool(report["preservation_comparison"] and report["preservation_comparison"]["passed"] and "preservation_hard_failures" not in report["failed_gates"])
    report["operational_validation_pass"] = not any(gate.startswith("validation_") or gate == "complete_independent_validation" for gate in report["failed_gates"])
    report["evidence_integrity_pass"] = not any(gate in report["failed_gates"] for gate in (
        "complete_error_free_evidence", "single_consistent_execution_source", "single_consistent_execution_environment"))
    report["qualified"] = not report["failed_gates"]
    report["status"] = "qualified" if report["qualified"] else "unqualified"
    return report


def audit_saved(directory, *, suite=ms.DEFAULT_SUITE, reference=ms.DEFAULT_REFERENCE):
    directory = Path(directory); spec = c.read_json(directory/"run.json")
    entries = ms.load_suite(suite)
    if spec.get("suite_cases") != entries or spec.get("strategy") != "omr" or spec.get("horizon_s") != 160.0:
        raise ValueError("Audit requires the unchanged saved suite, OMR policy and nominal 160 s horizon")
    if spec.get("indices") != list(range(100)):
        raise ValueError("A subset cannot establish the full preservation contract")
    rows = read_rows(directory/"episodes.jsonl"); ms.validate_records(rows, entries)
    comparison = ms.compare(rows, reference, suite_path=suite)
    cfg = c.resolve(spec["resolved_config"])
    return dict(protocol=PROTOCOL, status="diagnostic_reference_only", qualified=False,
                cfg_sha256=c.digest(cfg), configuration=cfg, metrics=metrics(rows),
                preservation_comparison=comparison,
                preservation_eligible=comparison["passed"],
                missing_qualification=["prospectively_declared_independent_validation"] + (
                    [] if all(row.get("actual_source_sha256") and row.get("environment") for row in rows)
                    else ["complete_execution_provenance"]),
                interpretation="This is a measured diagnostic reference snapshot. It is never a qualified operating checkpoint; future certification requires the prospective plan.")
