#!/usr/bin/env python3
"""Design or audit the focused strategic-return study. Native jobs use omr compare."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omr import calibration as cal, return_layout, runtime, stack_experiments as stacks
from omr.contracts import METRIC_VERSION
from omr.exposure import FootprintExposure
from scripts.compare_stack import read_rows

ARMS = ("omr", "omr_norevert")
PROFILE = "profiling_reference"


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def planned_cases(phase, blocks):
    seeds = [1941000] if phase == "preflight" else range(1942000, 1942000 + blocks)
    conditions = ("late_slip",) if phase == "preflight" else return_layout.CONDITIONS
    cases = []
    for seed in seeds:
        for condition in conditions:
            terrain, geometry = return_layout.make(seed, condition)
            case = dict(protocol=stacks.CASE_PROTOCOL, recipe=return_layout.RECIPE,
                        family=f"{condition}_{seed}", condition=condition, seed=seed,
                        world_block=str(seed), sensor_seed=seed + 100003,
                        physical_sha256=cal.physical_identity(terrain),
                        appearance_sha256=cal.digest(terrain.hidden.tolist()), geometry=geometry)
            case["id"] = cal.digest(case)[:16]
            cases.append(case)
    return cases


def design(phase, blocks, destination):
    plan = stacks.design(planned_cases(phase, blocks), [PROFILE], strategies=ARMS, horizon=160.)
    config = plan["profiles"][PROFILE]
    if not (config["allow_revert"] and config["mobility_return_scope"] == "independent"
            and config["retain_return_alternative"] and config["information_mode"] == "normal"):
        raise ValueError("Profile no longer isolates strategic return with shared physical recovery")
    plan["evaluation_phase"] = phase
    plan["id"] = cal.digest({k: v for k, v in plan.items() if k != "id"})[:20]
    out = runtime.destination(destination)
    cal.write_json(out / "design.json", plan)
    cal.write_json(out / "protocol.json", dict(
        design_id=plan["id"], phase=phase, evaluator_id=METRIC_VERSION,
        primary_endpoint="goal within recorded horizon outcome and zero center critical ticks",
        secondary_exposure="post-control sampled disc, radius 0.75 m; separate from center evaluator",
        treatment="Explicit strategic return available versus unavailable; shared independent mobility recovery",
        primary_stratum="late_slip", block="geometry/background seed",
        expected_episodes=len(stacks.jobs(plan)), horizon_s=plan["horizon_s"],
        environment_at_design=plan["environment"], source_at_design=plan["source_v2"]["sha256"],
        design="design.json", runner="python -m omr compare run --design design.json --workers 2 --action-log --action-levels E --save-traces"))
    emit(out / "design.json")
    if phase == "preflight":
        plot_layout(out, plan["cases"][0])
    print(f"{out.resolve()}/design.json | {len(stacks.jobs(plan))} scheduled | zero native episodes")


def plot_layout(out, case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    terrain, _ = stacks.world(case)
    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    ax.imshow(terrain.H, origin="lower", extent=terrain.extent, cmap="Greys", alpha=.64)
    soft = ax.contourf(*terrain.world_grid(), terrain.soft, levels=[.03,.30,.55,.75,.91],
                       cmap="Oranges", alpha=.85)
    ax.plot(*zip(*case["geometry"]["bypass_points_xy"]), "--", color="#186c8c",
            linewidth=1.8, label="Designed firm bypass")
    ax.scatter([terrain.start[0], terrain.goal[0]], [terrain.start[1], terrain.goal[1]],
               color=["#245caa", "#237a46"], zorder=4)
    ax.annotate("Start", terrain.start[:2], xytext=(-6,8), textcoords="offset points")
    ax.annotate("Goal", terrain.goal, xytext=(-5,8), textcoords="offset points")
    ax.set(xlabel="World x (m)", ylabel="World y (m)", xlim=(-36,35), ylim=(-19,20),
           title="Development layout for strategic return")
    ax.legend(loc="upper left")
    fig.colorbar(soft, ax=ax, label="Simulated softness (hidden from appearance)")
    for suffix in ("png", "svg"):
        fig.savefig(out/f"development_layout.{suffix}", dpi=180)
    plt.close(fig)


def project(trace):
    return [tuple(tick[key] for key in ("pre_t", "post_pose", "final_command")) for tick in trace]


def first_difference(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return dict(tick=i, time_s=left[0], exact_match=False,
                        command_changed=left[2] != right[2], pose_changed=left[1] != right[1])
    if len(a) != len(b):
        longer = a if len(a) > len(b) else b
        return dict(tick=min(len(a), len(b)), time_s=longer[min(len(a), len(b))][0],
                    exact_match=False, trace_length_changed=True)
    return dict(exact_match=True)


def inspect_trace(directory, row, terrain):
    trace = read_rows(directory / row["trace"])
    exposure = FootprintExposure(terrain)
    for tick in trace:
        exposure.add(tick["post_xy"], tick["post_t"] - tick["pre_t"])
    geometry = row["case"].get("geometry")
    first_postfork_slip = None
    if geometry:
        first_postfork_slip = next((tick["pre_t"] for tick in trace
            if tick["pre_pose"][0] > geometry["fork_xy"][0]
            and abs(tick["pre_pose"][1]) <= geometry["corridor_half_width_m"]
            and tick["monitor_updated"].get("slip") and "slip" in tick["raw_alarms"]), None)
    accepted_return = next((tick["pre_t"] for tick in trace if any(
        name == "revert" for _, name in tick["events"])), None)
    departure = next((tick["pre_t"] for tick in trace if any(
        name == "alt_forward" for _, name in tick["events"])), None)
    if not trace or not math.isclose(exposure.elapsed_s, row["result"]["time"], abs_tol=1e-6):
        raise ValueError(f"Missing or incomplete trace for {row['job_key']}")
    checks = dict(postfork_raw_slip_alarm_s=first_postfork_slip,
                  first_strategic_commit_s=accepted_return,
                  first_onward_departure_s=departure)
    return project(trace), exposure.summary(success=row["result"]["success"]), checks


def decision_events(path, metadata):
    events = []
    for event in read_rows(path):
        kind, detail = event["ev"], event["d"]
        item = {**metadata, "seq": event["seq"], "time_s": event["t"], "event": kind,
                "reason": detail.get("reason"), "choice": detail.get("chosen"),
                "continue_score_s": detail.get("J_cont"), "revise_score_s": detail.get("J_rev"),
                "return_score_s": detail.get("J_ret")}
        if kind == "decide" and event["comp"] == "supervisor":
            decision = detail["detail"]
            returns = [p for p in decision["candidates"] if p["action"] == "revert"]
            item.update(anchors_considered=decision["return_candidates_considered"],
                        admitted_returns=sum(p.get("rejection") is None for p in returns),
                        return_rejections=json.dumps(Counter(p["rejection"] for p in returns if p.get("rejection")),
                                                     sort_keys=True))
        elif kind == "commit":
            item["choice"] = detail.get("kind")
        elif kind not in ("alarm_gate", "commit_rejected", "controller_stop", "controller_blocked", "controller_retry",
                          "return_alternative_rejected", "failure", "run_end"):
            continue
        events.append(item)
    return events


def emit(plan_path):
    plan = cal.read_json(plan_path)
    directory = Path(plan_path).parent
    attempts = read_rows(directory / "episodes.jsonl")
    stacks.summarize(plan, attempts)
    if tuple(plan["strategies"]) != ARMS or list(plan["profiles"]) != [PROFILE]:
        raise ValueError("Expected the declared paired return study")
    attempts_by_job = {row["job_key"]: row for row in attempts}
    outcomes, events, traces = [], [], {}
    complete = []
    for job in stacks.jobs(plan):
        case = job["case"]
        row = attempts_by_job.get(job["job_key"], {})
        fields = dict(design_id=plan["id"], job_key=job["job_key"], case_id=case["id"],
                      world=case["family"], world_block=case.get("world_block", str(case["seed"])),
                      condition=case.get("condition", case["family"]), seed=case["seed"],
                      sensor_seed=case["sensor_seed"], arm=job["strategy"], profile=job["profile"],
                      evaluator_id=METRIC_VERSION, expected_physical_sha256=case["physical_sha256"],
                      stack_id=row.get("actual_source_sha256"), status=row.get("status", "pending"),
                      trace=row.get("trace"), action_log=row.get("action_log"), error=row.get("error"),
                      environment_id=cal.digest(row["environment"]) if row.get("environment") else None)
        if fields["status"] == "complete":
            result = row["result"]
            if (row["physical_sha256"] != case["physical_sha256"]
                    or result["metric_version"] != METRIC_VERSION
                    or result["information_mode"] != "normal"
                    or not fields["stack_id"] or not fields["environment_id"]):
                raise ValueError(f"Identity or evaluator mismatch for {job['job_key']}")
            integrity = runtime.invariant_failure(row)
            safe = result["success"] and result["violations"] == 0
            if result["safe_success"] != safe:
                raise ValueError("Inconsistent terminal labels")
            work = result.get("energy") or {}
            fields.update(physical_sha256=row["physical_sha256"], integrity_error=integrity,
                          raw_goal=result["success"], center_violation_free_goal=safe,
                          failure=result["failure"], center_critical_ticks=result["violations"],
                          center_hazard_s=result["hazard_time"], mission_s=result["time"],
                          penalized_s=min(result["time"], plan["horizon_s"]) if safe else plan["horizon_s"],
                          shaft_work_j=work.get("positive_work_j"), work_model=work.get("model"),
                          wall_s=row.get("wall_s"), alarms=result.get("n_alarms"), replans=result.get("n_replans"),
                          strategic_commits=result.get("n_reverts"),
                          onward_departures=(result.get("activity") or {}).get("return_to_forward_transitions"),
                          physical_retreats=result.get("n_mobility_returns"),
                          physical_retreats_completed=result.get("n_mobility_returns_completed"))
            if row.get("trace"):
                terrain, _ = stacks.world(case)
                path, exposure, checks = inspect_trace(directory, row, terrain)
                traces[(case["id"], job["strategy"])] = path
                fields.update(exposure, **checks)
            if row.get("action_log"):
                metadata = {k: fields[k] for k in ("job_key", "case_id", "world", "arm")}
                events.extend(decision_events(directory / row["action_log"], metadata))
            if not integrity:
                complete.append(fields)
        outcomes.append(fields)
    write_csv(directory / "run_manifest.csv", outcomes)
    write_csv(directory / "core_results.csv", outcomes)
    write_csv(directory / "events.csv", events, None if events else
              ["job_key", "case_id", "world", "arm", "seq", "time_s", "event", "reason", "choice",
               "continue_score_s", "revise_score_s", "return_score_s"])
    by = {(row["case_id"], row["arm"]): row for row in complete}
    pairs = []
    for case in plan["cases"]:
        key = case["id"]
        a, b = (by.get((key, arm)) for arm in ARMS)
        if not a or not b or (a["stack_id"], a["environment_id"]) != (b["stack_id"], b["environment_id"]):
            continue
        pa, pb = (traces.get((key, arm)) for arm in ARMS)
        delta = int(a["center_violation_free_goal"]) - int(b["center_violation_free_goal"])
        pairs.append(dict(world=a["world"], block=a["world_block"], condition=a["condition"],
                          delta=delta, enabled=a["center_violation_free_goal"], disabled=b["center_violation_free_goal"],
                          penalized_delta_s=a["penalized_s"]-b["penalized_s"],
                          strategic_commits=a["strategic_commits"], onward_departures=a["onward_departures"],
                          postfork_raw_slip_alarm_s=a.get("postfork_raw_slip_alarm_s"),
                          first_strategic_commit_s=a.get("first_strategic_commit_s"),
                          first_onward_departure_s=a.get("first_onward_departure_s"),
                          first_motion_difference=first_difference(pa, pb) if pa and pb else None))
    homogeneous = len({(r["stack_id"], r["environment_id"]) for r in complete}) == 1
    ready = homogeneous and len(pairs) == len(plan["cases"])
    strata = {}
    if ready:
        for name in ["overall", *sorted({p["condition"] for p in pairs})]:
            selected = [p for p in pairs if name == "overall" or p["condition"] == name]
            blocks = defaultdict(list)
            for pair in selected:
                blocks[pair["block"]].append(pair["delta"])
            values = [mean(blocks[k]) for k in sorted(blocks)]
            strata[name] = dict(pairs=len(selected), world_blocks=len(values),
                                enabled_only=sum(p["delta"] > 0 for p in selected),
                                ties=sum(p["delta"] == 0 for p in selected),
                                disabled_only=sum(p["delta"] < 0 for p in selected),
                                delta=mean(values), interval95=cal.block_ci(values) if len(values)>1 else None)
    def exposed(pair):
        times = [pair[key] for key in ("postfork_raw_slip_alarm_s",
                                       "first_strategic_commit_s", "first_onward_departure_s")]
        return all(value is not None for value in times) and times[0] <= times[1] < times[2]

    summary = dict(design=plan["id"], complete=ready, pairs=pairs, contrasts=strata,
                   demonstrated_ordered_activation=ready and any(exposed(p) for p in pairs),
                   expected_episodes=len(outcomes), valid_episodes=len(complete),
                   reached_onward_after_strategic_return=any((p["strategic_commits"] or 0) > 0
                                                            and (p["onward_departures"] or 0) > 0 for p in pairs))
    cal.write_json(directory / "m1_summary.json", summary)
    (directory / "result_limits.md").write_text(
        "This study compares explicit strategic return with the same OMR stack minus that option.\n"
        "Current-pose replanning and physical retreats remain in both arms. A tied inactive result\n"
        "measures this bank only. Check the event ordering and trigger before interpreting return activation.\n"
        "Center ticks are the primary evaluator. The footprint disc is a sampled spatial diagnostic.\n"
        "Blank fields are unavailable. Incomplete or mixed runs have no aggregate contrast. Bootstrap\n"
        "intervals resample whole seed blocks. Small or all-tied samples can yield misleadingly narrow intervals.\n")
    if ready:
        plot_results(directory, pairs)
    return summary


def plot_results(directory, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, max(2.4, .23*len(pairs)+1.4)), constrained_layout=True)
    ax.barh([p["world"] for p in pairs], [p["penalized_delta_s"] for p in pairs], color="#206283")
    ax.axvline(0, color="#59717f", linewidth=1)
    ax.set_xlabel("Return enabled minus disabled, penalized time (s)")
    ax.set_title("Matched mission effort by world")
    ax.invert_yaxis()
    for suffix in ("png", "svg"):
        fig.savefig(directory/f"paired_effort.{suffix}", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("design")
    create.add_argument("--phase", choices=("preflight", "heldout"), required=True)
    create.add_argument("--blocks", choices=(4, 8), type=int, default=8)
    create.add_argument("--out", required=True)
    report = commands.add_parser("report")
    report.add_argument("--design", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "design":
        design(args.phase, args.blocks, args.out)
    else:
        print(json.dumps(emit(args.design), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
