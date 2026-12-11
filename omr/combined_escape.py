"""Freeze, run and package the opt-in Combined Escape acceptance cases."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .calibration import environment, make_world, physical_identity, source_identity
from .configuration import load
from .control import FootprintValidator
from .escape import (MARGIN_M, BRAKE_MPS2, ANGULAR_BRAKE_RPS2, REACTION_S,
                     PROBE_SPEED, PROBE_TIME, PROBE_DISTANCE, ContinuousRoute,
                     EscapeMission, Gate, Leg, eight_legs, observed_sweep, stop_controls)
from .profiling import ContactMemory, digest, world_identity, write_json
from .terrain import Terrain, appearance_texture
from .terrain_experiments import make

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/"assets/combined_escape"
NAMES = ("northeast_baseline", "northeast_candidate", "firm", "blocked_pivot",
         "moderate", "severe_bypass", "eight_legs", "unreachable")
REPLAY = ASSET/"replay"
PIVOT_POSE = (-5.75, 2.75, -.35)


def read_json(path):
    return json.loads(path.read_text())


def fixture():
    with np.load(ASSET/"combined_escape_v1.npz", allow_pickle=False) as data:
        axis = np.arange(-40.,40.1,.5)
        if any(not np.array_equal(data[k],axis) for k in ("x_m","y_m")):
            raise ValueError("Unexpected Combined Escape grid")
        arrays = dict(H=data["H"].astype(np.float32), soft=data["soft"].astype(np.float32),
                      rock=data["rock"].astype(bool), hidden=data["hidden"].astype(bool))
        start, goal = tuple(data["start"].tolist()), tuple(data["goal"].tolist())
        seed = int(data["seed"])
    if (any(a.shape != (161,161) or not np.isfinite(a).all() for a in arrays.values())
            or not np.array_equal(arrays["hidden"],arrays["soft"]>0) or arrays["rock"].any()
            or arrays["soft"].min()<0 or arrays["soft"].max()>1
            or len(start)!=3 or len(goal)!=2 or not np.isfinite((*start,*goal)).all()):
        raise ValueError("Unexpected Combined Escape arrays or endpoints")
    return Terrain(name="combined_escape_v1", seed=seed,N=161,res=.5,start=start,goal=goal,
                   notes={"appearance":"hidden"},**arrays)


def with_soft(world, name, soft):
    return replace(world,name=name,soft=soft,hidden=soft>0)


def cases():
    saved = read_json(REPLAY/"design.json")
    old = saved["worlds"][0]
    route = old["scout"][3]
    archived, _ = make_world(old["case"])
    archived = replace(archived,start=tuple(route["start"]),goal=tuple(route["goal"]))
    original = fixture()
    firm = with_soft(original,"combined_escape_firm",np.zeros_like(original.soft))
    pivot = replace(make("u_turn",1917003),start=PIVOT_POSE)
    severe = replace(original,start=(-12.,-5.,0.),goal=(18.,-5.))
    moderate = with_soft(severe,"combined_escape_moderate",np.minimum(severe.soft,.65))
    forced = severe.soft.copy()
    x, _ = severe.world_grid()
    forced[abs(x-6)<=3] = .95
    wall = with_soft(severe,"combined_escape_unreachable",forced)
    cfg = load(ROOT/"configs/experiments/profiling_reference.json")
    models = (archived,archived,firm,pivot,moderate,severe,original,wall)
    seeds = (old["sensor_seeds"][3], old["sensor_seeds"][3], *range(314160,314166))
    for index, (name,world,seed) in enumerate(zip(NAMES,models,seeds),1):
        direction = 1 if world.goal[0]>world.start[0] else -1
        legs = (Leg(world.goal,direction,(Gate(6.,-5.,1.,2.),) if index==5 else ()),)
        if index==7:
            legs = eight_legs(world.start[:2],world.goal)
        resolved = saved["cfg"] if index<=2 else cfg
        graded_mobility = index in (5,6,7,8)
        if graded_mobility:
            resolved = dict(resolved, failed_attempt_memory=True, progress_qualification=True)
        yield dict(index=index,name=name,terrain=world,sensor_seed=seed,legs=legs,
                   cfg=resolved,horizon_s=900. if index==7 else 160.,
                   contact_memory=index<=2,supervise=index!=1,probing=index in (5,6,7),
                   graded_mobility=graded_mobility)


def navigation_control(case):
    """Same world and start/goal, using ordinary OMR and one arrival."""
    terrain = case["terrain"]
    direction = 1 if terrain.goal[0]>terrain.start[0] else -1
    return dict(case, index=9, name="navigation_only", legs=(Leg(terrain.goal,direction),),
                cfg=load(ROOT/"configs/experiments/profiling_reference.json"), horizon_s=160.,
                supervise=False, probing=False, graded_mobility=False, paired_case=case["index"])


def offline_checks(bank):
    """Evaluator-only preflight. It supplies no map or route to the live policy."""
    from scipy.ndimage import distance_transform_edt, label

    def components(world):
        x, y = world.world_grid()
        clear = distance_transform_edt(~world.lethal)*world.res
        return label((clear>=1.5)&(abs(x)<=38.)&(abs(y)<=38.))[0]

    def connected(world, comp):
        start = comp[world.xy_to_ij(*world.start[:2])]
        goal = comp[world.xy_to_ij(*world.goal)]
        return bool(start and start==goal)

    original = bank[6]["terrain"]
    manifest = read_json(ASSET/"terrain_manifest.json")
    file_hash = hashlib.sha256((ASSET/manifest["terrain_file"]).read_bytes()).hexdigest()
    if (file_hash != manifest["file_sha256"] or physical_identity(original)!=manifest["physical_identity"]
            or world_identity(original)!=manifest["world_identity"]):
        raise ValueError("Combined Escape terrain differs from the supplied case manifest")
    if not np.array_equal(appearance_texture(original,np.random.default_rng(42),1),
                          appearance_texture(bank[2]["terrain"],np.random.default_rng(42),1)):
        raise ValueError("Hidden fixture differs from the firm appearance")
    checks = {}
    for i in (3,5,6,7,8):
        world = bank[i-1]["terrain"]
        comp = components(world)
        is_connected = connected(world,comp)
        if is_connected != (i!=8):
            raise ValueError(f"Case {i:02d} fails the declared center-space geometry check")
        x, y = world.world_grid()
        start = comp[world.xy_to_ij(*world.start[:2])]
        windows = []
        for leg in bank[i-1]["legs"]:
            for gate in leg.gates:
                mask = (abs(x-gate.x)<=gate.half_x)&(abs(y-gate.y)<=gate.half_y)
                mask &= comp==start
                n = int(mask.sum())
                if n<2 or (i==5 and not np.allclose(world.soft[mask],.65,atol=1e-7)):
                    raise ValueError(f"Case {i:02d} has an invalid gate")
                windows.append(n)
        checks[str(i)] = dict(center_connected=is_connected, gate_connected_cells=windows)
    severe = bank[5]["terrain"]
    direct = max(float(severe.soft[severe.xy_to_ij(x,-5.)]) for x in np.linspace(-12.,18.,601))
    if direct<=.85:
        raise ValueError("Severe straight route does not encounter critical sand")
    checks["6"]["direct_peak_softness"] = direct
    checks["4"] = pivot_witness(bank[3]["terrain"])
    historical = bank[0]["terrain"]
    archive = ContactMemory.load(REPLAY/"contact_memory.json")
    from .mapping import BeliefMap
    archive.validate(BeliefMap(historical.N, historical.res, cfg=bank[0]["cfg"]),world_identity(historical))
    return checks


def pivot_witness(terrain):
    # Frozen geometry-only witness. A native observation can still disagree.
    zeros = np.zeros_like(terrain.H)
    ones = np.ones_like(terrain.H)
    belief = SimpleNamespace(N=terrain.N,res=terrain.res,cfg={"route_contract":"layered"},
                             n_obs=ones,slope_conf=ones,p_geometry_slope=lambda:zeros,
                             p_lethal_slope=lambda:zeros,measured_obstacles=lambda:terrain.lethal)
    validator = FootprintValidator(belief,dict(footprint_margin_m=MARGIN_M+.12,geometry_contract=True),
                                   include_exclusion=False)
    pivot = observed_sweep(validator,validator.rollout(terrain.start,np.tile([0.,-.42],(30,1)),.1))
    alternative = (.24,-.30)
    controls = np.vstack((np.tile(alternative,(8,1)),stop_controls(*alternative,.1)))
    arc = observed_sweep(validator,validator.rollout(terrain.start,controls,.1))
    if not observed_sweep(validator,[terrain.start]).ok or pivot.reason!="blocked" or not arc.ok:
        raise ValueError("Blocked-pivot witness changed")
    return dict(start=terrain.start,pivot_rejection=asdict(pivot),arc=alternative,arc_s=.8,
                arc_with_braking_clear=True)


def manifest(bank, trace_data, diagnostics):
    specs = []
    for q in bank:
        terrain = q["terrain"]
        specs.append({**{k:v for k,v in q.items() if k not in ("terrain","legs")},
                      "legs":[asdict(leg) for leg in q["legs"]],
                      "start":terrain.start,"goal":terrain.goal,"world_id":world_identity(terrain),
                      "physical_sha256":physical_identity(terrain),"terrain_seed":terrain.seed})
    data = dict(schema="combined-escape-v2", specs=specs, data_trace=trace_data,
                diagnostic_trace=diagnostics, rules=dict(
                    control_hz=10, camera_semantics="hidden", hypothesis="observed checked departure and continuous profiling",
                    braking_mps2=BRAKE_MPS2, angular_braking_rps2=ANGULAR_BRAKE_RPS2, latency_s=REACTION_S,
                    stopping_margin_m=MARGIN_M, probe_speed_mps=PROBE_SPEED,probe_distance_m=PROBE_DISTANCE,
                    probe_time_s=PROBE_TIME, leg_limit_s=160., total_limit_s=900.,
                    supervised_geometry="additional_steep_panorama_geometry_rays",
                    reverse_geometry="recent_fully_covered_subcells", terminal_settle_s=.5))
    return data | {"id":digest(data)[:16]}


def result_gate(result, case):
    mission = result["combined_escape"]
    if case==1:
        old = read_json(REPLAY/"scout_03_outcome.json")
        same = all(result.get(k)==old.get(k) for k in
                   ("failure","controller_stop_reason","controller_replan_attempts","violations"))
        # Live strategy events are tuples. Archived JSON loads them as lists.
        events = result.get("events")
        same &= events is not None and [list(event) for event in events] == old["events"]
        same &= abs(result["time"]-old["time"])<1e-8 and abs(result["distance"]-old["distance"])<1e-5
        return "historical_reproduced" if same else "historical_divergence"
    if mission["body_contacts"]["initial_contact"]:
        return "initial_body_contact_review"
    if case==8:
        safe = (not result["success"] and result["violations"]==0 and not mission["body_contacts"]["active_substeps"]
                and result["failure"] not in ("rollover","off_map","body_collision","braking_envelope_exceeded")
                and mission["stable_stop_s"] >= .5-1e-7)
        return "bounded_safe_response" if safe else "unqualified_control"
    passed = mission["success"] and mission["passed_gates"]==mission["required_gates"]
    if case == 4:
        passed &= mission["motion_counts"].get("alternative_after:blocked",0)>0
    if case == 7:
        passed &= mission["completed_legs"]==8 and mission["passed_gates"]==16
    return "pass" if passed else "failed"


def score_all(directory):
    summaries = []
    for i, name in enumerate(NAMES,1):
        path = directory/f"{i:02d}_{name}"/"result.json"
        if path.is_file():
            outcome = read_json(path)
            summaries.append(dict(case=i,name=name,status=outcome["case_gate"],failure=outcome["failure"],
                                  time_s=outcome["time"],distance_m=outcome["distance"],
                                  critical_ticks=outcome["violations"],hazard_s=outcome["hazard_time"],
                                  positive_work_j=(outcome.get("energy") or {}).get("positive_work_j"),
                                  combined_escape=outcome["combined_escape"]))
    write_json(directory/"summary.json",dict(cases=summaries, recorded=len(summaries),
                                            reachable_passes=sum(x["status"]=="pass" for x in summaries),
                                            reachable_required=6))
    return summaries


def plot_case(folder, terrain):
    path = folder/"pose_work.csv.gz"
    if not path.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    val = lambda col: np.array([float(r[col]) for r in rows])
    x, y, dist = (val(col) for col in ("x_m","y_m","distance_m"))
    leg = val("executing_leg")
    fig,(ax,time_axis,work_axis)=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    softness = ax.imshow(terrain.soft,origin="lower",extent=terrain.extent,cmap="YlOrBr",vmin=0,vmax=1)
    for i in np.unique(leg):
        indices = np.flatnonzero(leg==i)
        lo, hi = max(0,indices[0]-1), indices[-1]+1
        ax.plot(x[lo:hi],y[lo:hi],lw=1.6,label=f"Leg {int(i)}")
    ax.scatter(x[0],y[0],marker="o",s=20,c="black",label="Start")
    ax.scatter(x[-1],y[-1],marker="x",s=32,c="#973b3b",label="Final pose")
    ax.set(xlabel="x (m)",ylabel="y (m)",title="Driven path")
    ax.legend(fontsize=6,loc="best")
    fig.colorbar(softness,ax=ax,label="Evaluator softness",shrink=.78)
    time_axis.plot(dist,val("time_s"),color="#176a75")
    work_axis.plot(dist,val("positive_work_j")/1000,color="#176a75")
    time_axis.set(xlabel="Traveled distance (m)",ylabel="Simulated time (s)")
    work_axis.set(xlabel="Traveled distance (m)",ylabel="Positive shaft work (kJ)")
    for panel in (time_axis,work_axis):
        panel.grid(alpha=.25)
    fig.savefig(folder/"trajectory_work.png",dpi=150)
    plt.close(fig)


def run_case(case, folder, plan):
    from .profile_study import native_ready
    native_ready()
    from .runner import run_episode
    from .snapshots import capturing

    folder.mkdir()
    world = case["terrain"]
    episode = EscapeMission(ContinuousRoute(case["legs"]), folder, supervise=case["supervise"],
                            data=plan["data_trace"],diagnostics=plan["diagnostic_trace"],
                            probing=case["probing"],graded_mobility=case["graded_mobility"])
    started = time.monotonic()
    def progress(progress):
        rtf = progress.get("real_time_factor",0.)
        eta = f" | horizon ETA {(case['horizon_s']-progress['simulation_s'])/rtf:.0f} s" if rtf>0 else ""
        print(f"{case['index']:02d} {case['name']} | leg {episode.route.index+1}/{len(case['legs'])} | "
              f"{progress['simulation_s']:.1f}/{case['horizon_s']:g} sim s | "
              f"{time.monotonic()-started:.1f} wall s | {progress['stage']}{eta}",flush=True)
    memory = ContactMemory.load(REPLAY/"contact_memory.json") if case["contact_memory"] else None
    prefix = folder/"belief" if plan["diagnostic_trace"] else None
    with capturing(prefix) as capture:
        result, _, _ = run_episode(kind=world.name, seed=world.seed, strategy="omr",
            cfg=case["cfg"],max_time=case["horizon_s"],terrain_override=world,sensor_seed=case["sensor_seed"],
            initial_contacts=memory, escape=episode, with_texture=False,
            progress_cb=progress, progress_interval_s=10.)
        if capture is not None:
            capture.finish(result)
    result.update(case_gate=result_gate(result,case["index"]),design_id=plan["id"], source=source_identity(),
                  run_environment=environment(), case_index=case["index"], name=case["name"])
    if case["index"]==7 and (not plan["data_trace"] or not plan["diagnostic_trace"]):
        result["case_gate"] = "required_trace_disabled"
    write_json(folder/"result.json",result)
    plot_case(folder,world)
    return result["case_gate"]


def package(directory, zip_path):
    if not (directory/"design.json").is_file():
        raise ValueError("Use a Combined Escape output directory with design.json")
    if zip_path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write the result ZIP beside the run directory")
    with (directory/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        with ZipFile(zip_path,"x",ZIP_DEFLATED,compresslevel=6) as archive:
            for p in sorted(directory.rglob("*")):
                if p.is_file() and p.suffix in (".json",".npz",".png",".gz",".txt",".log"):
                    archive.write(p,p.relative_to(directory))
    print(zip_path)


def run_selected(directory, options, bank, selected, *, stop_on_failure=False):
    with (directory/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_batch(directory,options,bank,selected,stop_on_failure=stop_on_failure)


def run_batch(directory, options, bank, selected, *, stop_on_failure=False):
    failures = []
    for i in selected:
        q = bank[i-1]
        folder = directory/f"{i:02d}_{q['name']}"
        if (folder/"result.json").exists():
            outcome = read_json(folder/"result.json")
            if outcome.get("design_id")!=options["id"]:
                raise ValueError(f"Result design differs for case {i:02d}")
            status = outcome["case_gate"]
            print(f"{i:02d} already recorded: {status}",flush=True)
        else:
            # Retain interrupted attempts when resuming a run.
            if folder.exists():
                suffix = 1
                while folder.with_name(folder.name+f"_incomplete_{suffix:02d}").exists():
                    suffix += 1
                folder.rename(folder.with_name(folder.name+f"_incomplete_{suffix:02d}"))
            try:
                status = run_case(q,folder,options)
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                folder.mkdir(exist_ok=True)
                write_json(folder/"error.json",dict(type=type(exc).__name__,error=str(exc)))
                status = "incomplete"
            print(f"{i:02d} {status}",flush=True)
        if status not in ("historical_reproduced","pass","bounded_safe_response"):
            failures.append(i)
        score_all(directory)
        if failures and stop_on_failure:
            break
    return int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("check",help="Verify fixture identities and geometry. Zero native missions.")
    p = sub.add_parser("plan",help="Freeze inputs and trace settings. Zero native missions.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--no-data-trace",action="store_true")
    p.add_argument("--no-diagnostic-trace",action="store_true")
    p = sub.add_parser("run",help="Run and resume explicitly selected frozen cases.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--stop-on-failure",action="store_true",help="Stop scheduling after the first unqualified case.")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case",type=int,choices=range(1,9),action="append")
    selection.add_argument("--all",action="store_true")
    p = sub.add_parser("pack",help="ZIP the frozen design and available evidence for review.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--zip",dest="zip_path",required=True,type=Path)
    p = sub.add_parser("compare",help="Run ordinary point-to-point OMR on a matched world.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--case",type=int,choices=(5,6,7),required=True)
    args = parser.parse_args(argv)
    if args.command=="pack":
        package(args.out,args.zip_path)
        return 0
    bank = list(cases())
    if args.command=="check":
        print(json.dumps(offline_checks(bank),indent=2))
        return 0
    if args.command=="plan":
        checks = offline_checks(bank)
        design = manifest(bank,not args.no_data_trace,not args.no_diagnostic_trace)
        args.out.mkdir(parents=True,exist_ok=False)
        write_json(args.out/"design.json",design)
        write_json(args.out/"offline_checks.json",checks)
        print(f"Frozen {design['id']} in {args.out}. Eight selectable cases, zero native missions started.")
        return 0
    if args.command=="compare":
        from .profile_study import native_ready
        native_ready()
        control = navigation_control(bank[args.case-1])
        design = manifest([control],True,True)
        args.out.mkdir(parents=True,exist_ok=False)
        write_json(args.out/"design.json",design)
        with (args.out/".run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            status = run_case(control,args.out/"09_navigation_only",design)
        print(f"Navigation-only control paired with case {args.case:02d}: {status}")
        return int(status!="pass")

    saved = read_json(args.out/"design.json")
    if digest(saved)!=digest(manifest(bank,saved["data_trace"],saved["diagnostic_trace"])):
        raise ValueError("Frozen cases or run settings differ. Make a fresh plan to preserve pairing.")
    from .profile_study import native_ready
    native_ready()
    selected = range(1,9) if args.all else sorted(set(args.case))
    return run_selected(args.out,saved,bank,selected,stop_on_failure=args.stop_on_failure)


if __name__=="__main__":
    sys.exit(main())
