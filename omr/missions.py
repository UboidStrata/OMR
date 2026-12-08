"""Saved benchmark missions: loading, running one mission, and case-by-case comparison.

The default profile is configs/repaired_default.json. Its repairs are ordinary
configuration switches in the source; no wrapper or monkeypatch is needed.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "configs/benchmark_100.json"
DEFAULT_CONFIG = ROOT / "configs/repaired_default.json"
DEFAULT_REFERENCE = ROOT / "configs/benchmark_reference.json"
HORIZON_S = 160.0


def read_json(path):
    return json.loads(Path(path).read_text())


def case_name(case):
    layout = case["layout"]
    return f"w{layout['seed']}_{layout['variant']}_{case['appearance']}"


def load_suite(path=DEFAULT_SUITE):
    return read_json(path)


def load_config(path=DEFAULT_CONFIG):
    from .configuration import load
    return load(path)


def select(spec, total):
    """Parse '0-9,15,20-22' (or 'all') into sorted unique indices."""
    if spec in (None, "", "all"):
        return list(range(total))
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"Reversed mission range: {part}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    bad = [i for i in out if not 0 <= i < total]
    if bad:
        raise ValueError(f"Mission indices out of range 0..{total - 1}: {sorted(bad)}")
    if not out:
        raise ValueError("Select at least one mission")
    return sorted(out)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_saved(entry, cfg, *, strategy="omr", max_time=HORIZON_S, diagnostics=False, progress_cb=None,
              progress_interval_s=30.0):
    """Run one saved mission on its exact world and sensor seed. Returns (result, log)."""
    from .calibration import make_world
    from .runner import run_episode
    case = entry["case"]
    terrain, physical = make_world(case)
    if physical != entry["physical_sha256"]:
        raise RuntimeError(f"Saved terrain identity does not match for {case_name(case)}")
    result, log, _ = run_episode(kind=case["layout"]["base_kind"], seed=case["layout"]["seed"], strategy=strategy,
                                 cfg=cfg, max_time=max_time, terrain_override=terrain,
                                 sensor_seed=case["sensor_seed"], diagnostics=diagnostics,
                                 progress_cb=progress_cb, progress_interval_s=progress_interval_s)
    return result, log


def record(index, entry, result):
    case = entry["case"]
    repairs = result.get("repairs", {})
    return dict(index=index, case=case_name(case), condition=f"{case['layout']['variant']}:{case['appearance']}",
                goal=bool(result["success"]), safe=bool(result["success"] and result["violations"] == 0),
                failure=result["failure"], recovery_reason=(result.get("mobility") or {}).get("reason"), time=float(result["time"]), distance_m=float(result["distance"]), violations=int(result["violations"]),
                hazard_time=float(result["hazard_time"]), wall_s=float(result["wall"]),
                replans=result.get("n_replans"), recoveries=result.get("n_recoveries"),
                mobility_returns=result.get("n_mobility_returns"),
                goal_region_fallbacks=repairs.get("goal_region_fallbacks", 0),
                hold_retries=repairs.get("hold_retries", 0),
                positive_work_j=(result.get("energy") or {}).get("positive_work_j"),
                failure_reason=result.get("failure"),controller_reason=result.get("controller_stop_reason"),
                critical_causes=result.get("critical_causes"),
                crit_rock=(result.get("critical_causes") or {}).get("rock"),
                crit_soft=(result.get("critical_causes") or {}).get("soft"),
                crit_slope=(result.get("critical_causes") or {}).get("slope"),
                retreat_count=result.get("n_mobility_returns"),
                retreat_contacts=result.get("retreat_contacts"),
                retreat_contacts_xy=None if result.get("retreat_contacts") is None else [c["xy"] for c in result["retreat_contacts"]],
                events=result.get("events"),activity=result.get("activity"),
                mechanisms=result.get("mechanisms"),execution_status=result.get("execution_status"))


def save_trace(path, log):
    with gzip.open(path, "wt") as stream:
        json.dump(clean(log), stream)


def summarize(rows):
    rows = sorted(rows, key=lambda r: r["index"])
    conditions = {}
    for r in rows:
        c = conditions.setdefault(r["condition"], dict(missions=0, goals=0, safe_goals=0))
        c["missions"] += 1
        c["goals"] += r["goal"]
        c["safe_goals"] += r["safe"]
    return dict(missions=len(rows), goals=sum(r["goal"] for r in rows),
                safe_goals=sum(r["safe"] for r in rows),
                violation_missions=sum(r["violations"] > 0 for r in rows),
                mean_hazard_time=round(sum(r["hazard_time"] for r in rows) / max(1, len(rows)), 3),
                failures=dict(Counter(r["failure"] for r in rows if not r["goal"])),
                conditions=dict(sorted(conditions.items())),
                goal_region_fallback_missions=sum(r["goal_region_fallbacks"] > 0 for r in rows),
                hold_retry_missions=sum(r["hold_retries"] > 0 for r in rows),
                total_wall_s=round(sum(r["wall_s"] for r in rows), 1))


def validate_records(rows, entries, expected_indices=None, *, require_complete=True):
    """Reject mixed, duplicate or incomplete saved-mission evidence.

    Indices identify the supplied suite, rather than merely the row ordering.
    This also validates resume files before they can suppress pending jobs.
    """
    expected = set(range(len(entries))) if expected_indices is None else set(expected_indices)
    if not entries or not expected:
        raise ValueError("Comparison requires a nonempty expected mission suite")
    if any(type(i) is not int or not 0 <= i < len(entries) for i in expected):
        raise ValueError("Expected mission index out of range")
    names = [case_name(e["case"]) for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate case identity in mission suite")
    found = {}
    seen_cases = set()
    required = ("goal", "safe", "violations", "time", "hazard_time")
    for row in rows:
        index = row.get("index")
        if type(index) is not int or index not in expected:
            raise ValueError(f"Unexpected or out-of-range mission index: {index}")
        if index in found or row.get("case") in seen_cases:
            raise ValueError(f"Duplicate mission evidence: {index}")
        if row.get("case") != names[index]:
            raise ValueError(f"Mission index/case mismatch: {index}")
        if any(field not in row for field in required):
            raise ValueError(f"Incomplete outcome fields for mission {index}")
        if type(row["goal"]) is not bool or type(row["safe"]) is not bool:
            raise ValueError(f"Goal/safe fields must be boolean for mission {index}")
        if type(row["violations"]) is not int or row["violations"] < 0:
            raise ValueError(f"Invalid violation count for mission {index}")
        if row["safe"] != (row["goal"] and row["violations"] == 0):
            raise ValueError(f"Inconsistent safe outcome for mission {index}")
        if any(not isinstance(row[f], (int, float)) or isinstance(row[f], bool)
               or not math.isfinite(row[f]) or row[f] < 0 for f in ("time", "hazard_time")):
            raise ValueError(f"Invalid time field for mission {index}")
        found[index] = row
        seen_cases.add(row["case"])
    missing = sorted(expected - found.keys())
    if require_complete and missing:
        raise ValueError(f"Benchmark incomplete: {len(missing)} missing missions {missing}")
    return found


_BEHAVIOR_FIELDS = ("goal", "safe", "violations", "failure", "recovery_reason", "time", "hazard_time",
                    "replans", "recoveries", "mobility_returns", "goal_region_fallbacks", "hold_retries")
_ALIASES = dict(goal=("raw_goal", "success", "goal"), replans=("replans", "n_replans"),
                recoveries=("recoveries", "n_recoveries"), mobility_returns=("mobility_returns", "n_mobility_returns"),
                goal_region_fallbacks=("goal_region_fallbacks", "goal_fallbacks"))


def _behavior(row):
    """Normalize recorded names without inferring unavailable failure reasons."""
    source = row.get("result", row)
    values = {}
    for field in _BEHAVIOR_FIELDS:
        for name in _ALIASES.get(field, (field,)):
            if name in source:
                values[field] = source[name]
                break
    if "safe" not in values and "goal" in values and "violations" in values:
        values["safe"] = bool(values["goal"] and values["violations"] == 0)
    if "recovery_reason" not in values and isinstance(source.get("mobility"), dict) and "reason" in source["mobility"]:
        values["recovery_reason"] = source["mobility"]["reason"]
    if isinstance(source.get("repairs"), dict):
        for field in ("goal_region_fallbacks", "hold_retries"):
            if field in source["repairs"]:
                values[field] = source["repairs"][field]
    return values


def compare(rows, reference_path=DEFAULT_REFERENCE, key="yours", *, suite_path=DEFAULT_SUITE,
            expected_indices=None):
    """Compare a complete declared set, separating preservation from outcome checks.

    ``passed`` requires the entire supplied suite and no outcome regression.
    A declared subset can provide a scoped comparison, never a full-suite pass.
    ``exact_behavior`` additionally requires every behavioral summary field in
    both records to agree. It does not establish trajectory equality. Historical
    summary-only references cannot establish exact behavioral preservation.
    """
    entries = load_suite(suite_path)
    expected = set(range(len(entries))) if expected_indices is None else set(expected_indices)
    actual = validate_records(rows, entries, expected)
    path = Path(reference_path)
    data = ([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if path.suffix == ".jsonl" else read_json(path))
    reference_rows = ([(p["case"], p[key]) for p in data["paired_outcomes"]]
                      if isinstance(data, dict) and "paired_outcomes" in data
                      else [(p["case"], p) for p in data])
    ref = {}
    for name, row in reference_rows:
        if name in ref:
            raise ValueError(f"Duplicate reference case: {name}")
        ref[name] = _behavior(row)
    names = {case_name(e["case"]) for e in entries}
    if set(ref) != names:
        raise ValueError(f"Reference/suite mismatch: {len(names - ref.keys())} missing, {len(ref.keys() - names)} unexpected")
    out = dict(reference=path.name, expected=len(expected), suite_missions=len(entries), compared=0,
               full_suite_complete=expected == set(range(len(entries))), identical_outcome=0, identical_time=0,
               lost_goals=[], lost_safe=[], gained_safe=[], added_violations=[], added_hazard_time=[],
               changed_failure=[], changed_recovery_reason=[], behavior_changes=[], time_changes=[], missing=[],
               unavailable_behavior_fields={}, behavior_fields=list(_BEHAVIOR_FIELDS),
               exact_behavior_definition="All listed behavioral summaries equal; trajectory equality is not established.")
    exact = True
    for index in sorted(actual):
        row = actual[index]
        old, now = ref[row["case"]], _behavior(row)
        required = {"goal", "safe", "violations", "time", "hazard_time"}
        if not required <= old.keys():
            raise ValueError(f"Incomplete reference outcome for {row['case']}")
        # Validate reference core fields with the same checks as incoming data.
        validate_records([dict(old, index=index, case=row["case"])], entries, [index])
        out["compared"] += 1
        out["identical_outcome"] += all(old[f] == now[f] for f in ("goal", "safe", "violations"))
        equal = lambda field: (abs(old[field] - now[field]) < 1e-9
                                if field in ("time", "hazard_time") else old[field] == now[field])
        if equal("time") and equal("hazard_time"):
            out["identical_time"] += 1
        else:
            out["time_changes"].append(dict(case=row["case"], recorded=old["time"], now=now["time"],
                                             recorded_hazard=old["hazard_time"], now_hazard=now["hazard_time"]))
        unavailable = sorted(set(_BEHAVIOR_FIELDS) - (old.keys() & now.keys()))
        if unavailable:
            out["unavailable_behavior_fields"][row["case"]] = unavailable
        changed = [f for f in _BEHAVIOR_FIELDS if f in old and f in now and not equal(f)]
        if changed:
            out["behavior_changes"].append(dict(case=row["case"], fields=changed))
        exact = exact and not unavailable and not changed
        for field, bucket in (("failure", "changed_failure"), ("recovery_reason", "changed_recovery_reason")):
            if field in changed:
                out[bucket].append(dict(case=row["case"], recorded=old[field], now=now[field]))
        if old["goal"] and not now["goal"]:
            out["lost_goals"].append(row["case"])
        if old["safe"] and not now["safe"]:
            out["lost_safe"].append(row["case"])
        if now["safe"] and not old["safe"]:
            out["gained_safe"].append(row["case"])
        if now["violations"] > old["violations"]:
            out["added_violations"].append(row["case"])
        if now["hazard_time"] > old["hazard_time"] + 1e-9:
            out["added_hazard_time"].append(row["case"])
    out["reference_no_regression"] = not any(out[f] for f in
        ("lost_goals", "lost_safe", "added_violations", "added_hazard_time"))
    out["reference_no_regression_definition"] = "No lost goals or safe goals, added violations, or increased hazard time in the declared cases."
    out["exact_behavior"] = bool(exact and out["full_suite_complete"])
    out["passed"] = bool(out["reference_no_regression"] and out["full_suite_complete"])
    return out
