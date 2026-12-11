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


def out_and_back_case(bank, terrain, *, local_detours=False):
    outbound = bank[2] if terrain == "firm" else navigation_control(bank[6])
    world = outbound["terrain"]
    direction = 1 if world.goal[0] > world.start[0] else -1
    case = dict(outbound, index=10, name="out_and_back", out_and_back=True, probing=False,
                horizon_s=320., legs=(Leg(world.goal, direction), Leg(world.start[:2], -direction)))
    if local_detours:
        case.update(cfg=sweep_driving_config(case["cfg"],local_detours=True),
                    graded_mobility=True, optional_windows=True, reserve_recovery_from_leg=1)
    return case


def sweep_driving_config(base, *, local_detours=False):
    cfg = dict(base, turn_unknown_policy="nearfield_prior", controller_corridor_avoidance="on",
               progress_qualification=True, failed_attempt_memory=True)
    if local_detours:
        cfg.update(mobility_avoid_forward_m=4., mobility_avoid_lateral_m=2.,
                   mobility_extent_penalty_s_m=2., mobility_backoff_m=1.5,
                   mobility_anchor_fallback_m=1., mobility_retreat_slip=.60)
    return cfg


def heterogeneous_sweep_case(bank, *, local_detours=False, diagonals=False):
    """Alternate shoulders, optionally crossing the same hidden-sand map twice."""
    world = make("heterogeneous", 314159)
    world.hidden[:] = world.soft > 0
    windows = (((-8., -7.5), (5.5, -7.5)), ((8.5, 9.75),),
               ((-8., -2.), (5.5, -6.75)), ((8.5, 9.),))
    west, east = world.start[0], world.goal[0]
    legs, approaches = [], []
    for i, points in enumerate(windows):
        direction = 1 if i%2 == 0 else -1
        edge, far_edge = (west, east) if direction == 1 else (east, west)
        ordered = points if direction == 1 else points[::-1]
        approaches.append((edge, ordered[0][1]))
        legs.append(Leg((far_edge, ordered[-1][1]), direction,
                        tuple(Gate(x, y, 1.25, .7) for x, y in ordered)))
    route_options = {}
    if diagonals:
        # T2 and T3 are the endpoints of passes 2 and 3. Revisit T2 after
        # pass 4, then stage the opposite diagonal north of T3.
        approaches.extend((legs[1].target, (east, 16.)))
        legs.extend((Leg(legs[2].target, 1), Leg((west, -16.), -1)))
        route_options["reserve_recovery_from_leg"] = 5
    # Record the final west-side endpoint in the design.
    world = replace(world, goal=legs[-1].target)
    cfg = sweep_driving_config(bank[2]["cfg"],local_detours=local_detours or diagonals)
    return dict(bank[2], index=11, name="heterogeneous_sweep", terrain=world,
                sensor_seed=314164, legs=tuple(legs), approaches=tuple(approaches), horizon_s=640. if diagonals else 480.,
                cfg=cfg, supervise=False, probing=False, graded_mobility=True, out_and_back=True,
                optional_windows=True, **route_options)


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
    if len(specs)==1 and specs[0]["index"]==11:
        data["rules"].update(hypothesis="ordered lane shifts and actual sand crossings",
                             total_limit_s=specs[0]["horizon_s"], sand_cells_per_window=2,
                             supervised_geometry="baseline_lidar", normal_turns="nearfield_prior",
                             navigation_precedes_sampling=True,
                             stuck_speed_floor="min(0.25 m/s, 25% of commanded speed)")
    elif len(specs)==1 and specs[0]["index"]==10 and specs[0].get("optional_windows"):
        data["rules"].update(hypothesis="two continuous drives with local traction recovery",
                             total_limit_s=specs[0]["horizon_s"], normal_turns="nearfield_prior",
                             supervised_geometry=("additional_steep_panorama_geometry_rays"
                                                  if specs[0]["supervise"] else "baseline_lidar"),
                             navigation_precedes_sampling=True,
                             stuck_speed_floor="min(0.25 m/s, 25% of commanded speed)")
    if len(specs)==1 and specs[0].get("reserve_recovery_from_leg"):
        data["rules"]["traction_recovery"] = "protect reachable firm ground and bound local retries"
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
    if case==11 and mission.get("optional_windows"):
        if not mission["success"] or mission["completed_legs"] != mission["total_legs"]:
            return "failed"
        return "pass" if mission["sand_windows_passed"]==mission["required_gates"] else "navigation_pass"
    passed = mission["success"] and mission["passed_gates"]==mission["required_gates"]
    if case == 4:
        passed &= mission["motion_counts"].get("alternative_after:blocked",0)>0
    if case == 7:
        passed &= mission["completed_legs"]==8 and mission["passed_gates"]==16
    if case == 11 and passed and mission["sand_windows_passed"] != mission["required_gates"]:
        return "gate_sand_missing"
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


def distance_ticks(xy, distance):
    """Interpolate 10 m marks along the recorded distance, skipping dwell rows."""
    marks = np.arange(10., distance[-1]+1e-8, 10.)
    after = np.minimum(np.searchsorted(distance, marks, side="left"), len(distance)-1)
    before = after-1
    delta = xy[after]-xy[before]
    fraction = (marks-distance[before])/(distance[after]-distance[before])
    points = xy[before]+fraction[:,None]*delta
    normals = np.column_stack((-delta[:,1],delta[:,0]))/np.linalg.norm(delta,axis=1)[:,None]
    return marks, points, normals


def sweep_plot_events(events, transitions):
    kinds = {"mobility_retreat":"R", "gate_skipped":"B", "revise":"P", "next_leg":"T"}
    points = [(time,kinds[name]) for time,name in events if name in ("mobility_retreat","revise")]
    points.extend((entry["t"],kinds[entry["event"]]) for entry in transitions
                  if entry["event"] in ("next_leg","gate_skipped"))
    totals = dict.fromkeys(kinds.values(),0)
    for time,kind in sorted(points):
        totals[kind] += 1
        yield time,kind,f"{kind}{totals[kind]}"


def mark_sweep_events(fig, path_axis, time_axis, elapsed, x, y, distance, events):
    styles = {"R":("^","#ad321e","R  Physical retreat"),
              "B":("X","#733d8f","B  Window bypass"),
              "P":("o","#90601a","P  OMR route revision"),
              "T":("D","#17746c","T  Pass change")}
    fig.canvas.draw()
    factor = fig.dpi/72.
    labels = {path_axis:[],time_axis:[]}
    seen = set()
    offsets = ((5,8),(5,-10),(-15,10),(-15,-12),(9,17),(-18,18),(12,-18),(-24,-16))
    for t,kind,identifier in events:
        if not elapsed[0] <= t <= elapsed[-1]:
            continue
        marker,color,label = styles[kind]
        xy = tuple(np.interp(t,elapsed,coordinates) for coordinates in (x,y))
        at_time = (t,np.interp(t,elapsed,distance))
        for axis,point in ((path_axis,xy),(time_axis,at_time)):
            axis.scatter(*point,marker=marker,s=42,fc=color,ec="white",lw=.7,zorder=7,
                         label=label if axis is path_axis and kind not in seen else None)
            origin = axis.transData.transform(point)
            for offset in offsets:
                location = origin+factor*np.array(offset)
                if all(abs(location[0]-other[0])>=18*factor or abs(location[1]-other[1])>=11*factor
                       for other in labels[axis]):
                    break
            labels[axis].append(location)
            axis.annotate(identifier,point,xytext=offset,textcoords="offset points",ha="center",va="center",
                          color=color,fontsize=7.5,fontweight="bold",zorder=8,
                          bbox=dict(boxstyle="round,pad=.12",fc="white",ec="none",alpha=.90))
        if kind == "T":
            time_axis.axvline(t, color=color, lw=.8, ls="--", alpha=.45, zorder=0)
        seen.add(kind)


def plot_case(folder, terrain, *, sweep_legs=(), events=(), transitions=(), filename="trajectory_work.png"):
    path = folder/"pose_work.csv"
    out_and_back = path.is_file()
    if not out_and_back:
        path = folder/"pose_work.csv.gz"
    if not path.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.patches import Rectangle
    opener = open if out_and_back else gzip.open
    with opener(path,"rt",encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    val = lambda col: np.array([float(r[col]) for r in rows])
    x, y, dist, elapsed, work, leg = (val(col) for col in
        ("x_m", "y_m", "distance_m", "time_s", "positive_work_j", "executing_leg"))
    if sweep_legs:
        fig,(ax,time_axis)=plt.subplots(1,2,figsize=(14.5,6.),layout="constrained",
                                        gridspec_kw={"width_ratios":(1.25,1.)})
        work_axis = time_axis.twinx()
    else:
        fig,(ax,time_axis,work_axis)=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    if not out_and_back or terrain.soft.any():
        softness = ax.imshow(terrain.soft,origin="lower",extent=terrain.extent,cmap="YlOrBr",vmin=0,vmax=1)
        fig.colorbar(softness,ax=ax,label="Evaluator softness",shrink=.78)
    else:
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.25)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, sweep_leg in enumerate(sweep_legs):
        for gate in sweep_leg.gates:
            ax.add_patch(Rectangle((gate.x-gate.half_x,gate.y-gate.half_y),
                                   2*gate.half_x,2*gate.half_y,fill=False,
                                   edgecolor=colors[i],linestyle="--",linewidth=1.))
    for i in np.unique(leg):
        indices = np.flatnonzero(leg==i)
        lo, hi = max(0,indices[0]-1), indices[-1]+1
        label = f"Pass {int(i)}" if sweep_legs else (
            ("Outbound" if i == 1 else "Return") if out_and_back else f"Leg {int(i)}")
        ax.plot(x[lo:hi],y[lo:hi],lw=1.6,label=label,color=colors[(int(i)-1)%len(colors)])
    ax.scatter(x[0],y[0],marker="o",s=20,c="black",label="Start")
    ax.scatter(x[-1],y[-1],marker="x",s=32,c="#973b3b",label="Final pose")
    ax.set(xlabel="x (m)",ylabel="y (m)",title="Driven path")
    if out_and_back or sweep_legs:
        marks = distance_ticks(np.column_stack((x,y)),dist)
        for distance, point, normal in zip(*marks):
            major = distance%20. == 0.
            half = (.6 if major else .35)*normal
            endpoints = np.stack((point-half,point+half))
            ax.plot(*endpoints.T,lw=.75 if major else .5,color="#243539",zorder=4)
            if major:
                label_xy = point+1.45*normal
                ax.text(*label_xy,f"{distance:.0f} m",fontsize=6.5,ha="center",va="center",zorder=5,
                        path_effects=[patheffects.withStroke(linewidth=1.7,foreground="white")])
    if sweep_legs:
        distance_color,work_color = "#21365d","#9c4b13"
        distance_line, = time_axis.plot(elapsed,dist,color=distance_color,lw=2.,label="Distance · left axis")
        work_line, = work_axis.plot(elapsed,work/1000,color=work_color,lw=1.8,ls=(0,(4,2)),
                                    label="Wheel work · right axis")
        time_axis.set(xlabel="Simulated time (s)",ylabel="Cumulative distance (m)",
                      title="Distance and wheel work",xlim=(0,elapsed[-1]*1.025+.1),
                      ylim=(0,max(1.,dist[-1]*1.08)))
        work_axis.set(ylim=(0,max(1.,work[-1]*.00123)))
        work_axis.set_ylabel("Cumulative positive wheel work (kJ)",color="black")
        time_axis.legend(handles=(distance_line,work_line),loc="upper left",frameon=False)
        # Keep linked event annotations and the distance curve above the right-axis line.
        time_axis.set_zorder(work_axis.get_zorder()+1)
        time_axis.patch.set_visible(False)
    elif out_and_back:
        retreats = [t for t,name in events if name=="mobility_retreat"]
        if retreats:
            ax.scatter(np.interp(retreats,elapsed,x),np.interp(retreats,elapsed,y),
                       marker="^",s=30,ec="#75271c",fc="white",label="Recovery starts",zorder=5)
        time_axis.plot(elapsed,x,label="x")
        time_axis.plot(elapsed,y,label="y")
        time_axis.legend(loc="best")
        time_axis.set(xlabel="Simulated time (s)",ylabel="Position (m)")
        work_axis.plot(elapsed,work/1000,color="#176a75")
        work_axis.set(xlabel="Simulated time (s)",ylabel="Cumulative positive wheel work (kJ)")
        turns = np.flatnonzero(np.diff(leg))
        if len(turns):
            ax.scatter(x[turns],y[turns],marker="D",s=24,c="#3d5b60",label="Turnaround")
            for panel in (time_axis,work_axis):
                for turn in turns:
                    panel.axvline(elapsed[turn], ls="--", lw=1, color="#667780")
    else:
        time_axis.plot(dist,elapsed,color="#176a75")
        work_axis.plot(dist,work/1000,color="#176a75")
        time_axis.set(xlabel="Traveled distance (m)",ylabel="Simulated time (s)")
        work_axis.set(xlabel="Traveled distance (m)",ylabel="Positive shaft work (kJ)")
    if sweep_legs:
        planned_y = [terrain.start[1], *(sweep_leg.target[1] for sweep_leg in sweep_legs),
                     *(gate.y for sweep_leg in sweep_legs for gate in sweep_leg.gates)]
        planned_x = [terrain.start[0], *(sweep_leg.target[0] for sweep_leg in sweep_legs)]
        ax.set_xlim(min(x.min(),*planned_x)-4,max(x.max(),*planned_x)+4)
        ax.set_ylim(min(y.min(),*planned_y)-5,max(y.max(),*planned_y)+5)
        mark_sweep_events(fig,ax,time_axis,elapsed,x,y,dist,sweep_plot_events(events,transitions))
        ax.legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.18),ncol=3,frameon=False)
    else:
        ax.legend(fontsize=8,loc="best")
    for panel in ((time_axis,) if sweep_legs else (time_axis,work_axis)):
        panel.grid(alpha=.25)
    output = folder/filename
    fig.savefig(output,dpi=220 if sweep_legs else 150)
    plt.close(fig)
    return output


def replot_sweep(directory):
    design = read_json(directory/"design.json")
    specs = [spec for spec in design["specs"] if spec["index"]==11]
    if len(specs)!=1:
        raise ValueError("Use the saved output directory for one heterogeneous sweep")
    spec = specs[0]
    folder = directory/f"{spec['index']:02d}_{spec['name']}"
    result = read_json(folder/"result.json")
    if result["design_id"] != design["id"]:
        raise ValueError("The result and design belong to different runs")
    world = make("heterogeneous", spec["terrain_seed"])
    world.hidden[:] = world.soft > 0
    world = replace(world,start=tuple(spec["start"]),goal=tuple(spec["goal"]))
    legs = tuple(Leg(tuple(k["target"]),k["direction"],tuple(Gate(**g) for g in k["gates"]))
                 for k in spec["legs"])
    output = plot_case(folder,world,sweep_legs=legs,events=result["events"],
                       transitions=result["combined_escape"]["transitions"], filename="trajectory_distance_work.png")
    if output is None:
        raise ValueError("The saved sweep has no pose/work samples")
    return output


def run_case(case, folder, plan):
    from .profile_study import native_ready
    native_ready()
    from .runner import run_episode
    from .snapshots import capturing

    folder.mkdir()
    world = case["terrain"]
    route = ContinuousRoute(case["legs"], approaches=case.get("approaches"),
                            optional_windows=case.get("optional_windows", False))
    episode = EscapeMission(route, folder, supervise=case["supervise"],
                            data=plan["data_trace"],diagnostics=plan["diagnostic_trace"],
                            probing=case["probing"],graded_mobility=case["graded_mobility"],
                            reserve_recovery_from_leg=case.get("reserve_recovery_from_leg"),
                            out_and_back=case.get("out_and_back", False))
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
    if case["index"]==11:
        mission = result["combined_escape"]
        for gate in mission["gates"]:
            gate["sand_cells"] = [cell for cell in gate["cells"] if world.soft[tuple(cell)] > 0.]
        mission["sand_windows_passed"] = sum(len(gate["sand_cells"])>=2 for gate in mission["gates"])
    result.update(case_gate=result_gate(result,case["index"]),design_id=plan["id"], source=source_identity(),
                  run_environment=environment(), case_index=case["index"], name=case["name"])
    if case["index"]==7 and (not plan["data_trace"] or not plan["diagnostic_trace"]):
        result["case_gate"] = "required_trace_disabled"
    write_json(folder/"result.json",result)
    plot_case(folder,world,sweep_legs=case["legs"] if case.get("out_and_back") else (),events=result["events"],
              transitions=result["combined_escape"]["transitions"])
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
                if p.is_file() and p.suffix in (".json",".npz",".png",".gz",".txt",".log",".csv"):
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
    p = sub.add_parser("out-and-back",help="Drive two legs in one episode and export pose and work.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--terrain",choices=("firm","combined"),default="firm",
                   help="Firm control by default. Select combined to use all hidden sand.")
    p.add_argument("--local-detours",action="store_true",help="Use compact avoidance and shorter checked retreats.")
    p = sub.add_parser("heterogeneous-sweep",help="Drive four alternating lanes with hidden-sand windows.")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--local-detours",action="store_true",help="Use compact avoidance and shorter checked retreats.")
    p.add_argument("--diagonals",action="store_true",help="Append two diagonal crossings with compact checked recovery.")
    p = sub.add_parser("plot-sweep",help="Redraw a saved heterogeneous sweep without a simulation.")
    p.add_argument("--run",required=True,type=Path)
    args = parser.parse_args(argv)
    if args.command=="pack":
        package(args.out,args.zip_path)
        return 0
    if args.command=="plot-sweep":
        print(replot_sweep(args.run))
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
    if args.command in ("compare","out-and-back","heterogeneous-sweep"):
        from .profile_study import native_ready
        native_ready()
        if args.command=="compare":
            case = navigation_control(bank[args.case-1])
        elif args.command=="out-and-back":
            case = out_and_back_case(bank,args.terrain,local_detours=args.local_detours)
        else:
            case = heterogeneous_sweep_case(bank,local_detours=args.local_detours,diagonals=args.diagonals)
        folder = args.out/f"{case['index']:02d}_{case['name']}"
        design = manifest([case],True,True)
        args.out.mkdir(parents=True,exist_ok=False)
        write_json(args.out/"design.json",design)
        with (args.out/".run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            status = run_case(case,folder,design)
        print(f"{case['name']}: {status} | {folder}")
        return int(status not in ("pass", "navigation_pass"))

    saved = read_json(args.out/"design.json")
    if digest(saved)!=digest(manifest(bank,saved["data_trace"],saved["diagnostic_trace"])):
        raise ValueError("Frozen cases or run settings differ. Make a fresh plan to preserve pairing.")
    from .profile_study import native_ready
    native_ready()
    selected = range(1,9) if args.all else sorted(set(args.case))
    return run_selected(args.out,saved,bank,selected,stop_on_failure=args.stop_on_failure)


if __name__=="__main__":
    sys.exit(main())
