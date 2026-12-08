#!/usr/bin/env python3
"""Design, resume and summarize paired stack contenders without changing defaults."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c,stack_experiments as s,runtime,missions
from omr.progress import BatchProgress
from omr.terrain_experiments import FAMILIES


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    design=commands.add_parser("design",help="Create immutable case/profile inputs; zero native missions")
    group=design.add_mutually_exclusive_group()
    group.add_argument("--group",choices=tuple(s.GROUPS),default=None)
    group.add_argument("--profiles",nargs="+")
    design.add_argument("--families",nargs="+",choices=FAMILIES,
                        default=["firm_crest","mild_shortcut","severe_hidden","heterogeneous"])
    design.add_argument("--seed",type=int,default=1917000)
    design.add_argument("--strategies",nargs="+",default=["omr"])
    design.add_argument("--horizon",type=float,default=160.)
    design.add_argument("--suite",default=str(missions.DEFAULT_SUITE))
    design.add_argument("--missions",help="Use exact saved-suite indices instead of synthetic families")
    design.add_argument("--contact-mode",choices=("center","wheels"),default="center",help="Shared physical model across every profile")
    design.add_argument("--out",required=True)
    run=commands.add_parser("run",help="Run pending jobs; completed jobs are retained")
    run.add_argument("--design",required=True);run.add_argument("--workers",type=int,default=1)
    run.add_argument("--retry-errors",action="store_true");run.add_argument("--dry-run",action="store_true")
    run.add_argument("--action-log",action="store_true")
    run.add_argument("--action-levels",nargs="+",choices=("E","T","P"),default=["E","T","P"],
                     help="Action-log levels: E decisions/reasons, T tick samples, P call spans")
    run.add_argument("--save-traces",action="store_true",help="Save detailed replay diagnostics; off for outcome-only campaigns")
    run.add_argument("--failure-snapshots",action="store_true",help="Save first-critical/terminal frozen beliefs only for unsuccessful or unsafe missions")
    run.add_argument("--profile-mode",choices=("off","summary","ticks","full"),default="off",
                     help="Optional component profiling; off avoids profiling cost and tick files")
    run.add_argument("--raw-lidar-cell",action="append",default=[],metavar="IY,IX",help="Copy existing returns at up to eight target map cells; requires --failure-snapshots")
    run.add_argument("--cprofile-case",type=int,help="cProfile one saved-suite case in this design; writes pstats and cumulative text")
    report=commands.add_parser("report",help="Summarize existing rows; no mission execution")
    report.add_argument("--design",required=True)
    return parser.parse_args(argv)


def worker(payload):
    plan,job,directory,options=payload
    # Retain the old direct-worker binding for callers outside this CLI.
    if isinstance(options,bool):options=dict(action_log=options,save_traces=True,profile_mode="ticks")
    options={"action_log":False,"action_levels":("E","T","P"),"save_traces":False,"profile_mode":"off","failure_snapshots":False,**options}
    row=dict(**job,design_id=plan["id"],status="error",actual_source_sha256=c.source_identity()["sha256"])
    row["artifacts"]=dict(options)
    profile_case=options.pop("cprofile_case",None)
    try:
        from scripts.run_headless import execute
        terrain,physical=s.world(job["case"])
        prefix=Path(directory)/"episodes"/job["job_key"]
        prefix.parent.mkdir(parents=True,exist_ok=True)
        with runtime.native_logs(prefix.parent):
            import cProfile
            prof=cProfile.Profile() if profile_case is not None and job["case"]["family"]==f"saved_{profile_case:03d}" else None
            if prof is not None:prof.enable()
            try:
                record=execute(kind="feshfesh",seed=job["case"]["seed"],strategy=job["strategy"],
                    cfg=plan["profiles"][job["profile"]],max_time=plan["horizon_s"],out=str(prefix),
                    sensor_seed=job["case"]["sensor_seed"],terrain_override=terrain,
                    quiet=True,overwrite=True,**options)
            finally:
                if prof is not None:
                    import pstats
                    prof.disable();prof.dump_stats(str(prefix)+".pstats")
                    with Path(str(prefix)+"_cprofile.txt").open("w") as stream:
                        pstats.Stats(prof,stream=stream).strip_dirs().sort_stats("cumulative").print_stats(60)
        row.update(status="complete",result=record["result"],timings=record["timings"],
                   environment=record["environment"],
                   physical_sha256=physical,wall_s=record["job_wall_s"])
        if options["save_traces"]:row["trace"]=str(prefix.relative_to(directory))+"_trace.jsonl"
        if options["action_log"]:row["action_log"]=str(prefix.relative_to(directory))+".actionlog.jsonl"
        if options["profile_mode"]!="off":row["profile_path"]=str(prefix.relative_to(directory))+"_profile.json"
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
    return row


def stop_reason(row):
    """An ordinary mission failure is evidence; a software defect stops spending."""
    return runtime.invariant_failure(row)


def design_path(value):
    path=Path(value)
    return path/"design.json" if path.is_dir() else path


def read_rows(path, *, repair=False):
    if repair:
        with runtime.record_stream(path):pass
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_jobs(plan,path,workers,*,retry_errors=False,dry_run=False,action_log=False,
             save_traces=False,profile_mode="off",action_levels=("E","T","P"),failure_snapshots=False,raw_lidar_cells=(),cprofile_case=None):
    s.validate(plan)
    directory=path.parent
    rows=read_rows(directory/"episodes.jsonl",repair=True)
    s.summarize(plan,rows)
    latest={r["job_key"]:r for r in rows}
    pending=[j for j in s.jobs(plan) if j["job_key"] not in latest or
             (retry_errors and latest[j["job_key"]]["status"]=="error")]
    if raw_lidar_cells and not failure_snapshots:raise ValueError("Raw LiDAR capture requires --failure-snapshots")
    if len(raw_lidar_cells)>8 or any(len(cell)!=2 or any(type(x) is not int or x<0 for x in cell) for cell in raw_lidar_cells):
        raise ValueError("Use at most eight nonnegative IY,IX target cells")
    if cprofile_case is not None and f"saved_{cprofile_case:03d}" not in {v["family"] for v in plan["cases"]}:
        raise ValueError("cProfile case must belong to this saved-suite design")
    count=runtime.workers(workers,len(pending))
    print(f"Design {plan['id']}: total={len(s.jobs(plan))}, pending={len(pending)}, workers={count}",file=sys.stderr)
    if dry_run:
        return 0
    if pending and any(importlib.util.find_spec(name) is None for name in ("pybullet","skimage")):
        raise RuntimeError("Native dependencies unavailable; run with the prepared .venv/bin/python")
    options=dict(action_log=action_log,save_traces=save_traces,profile_mode=profile_mode,action_levels=tuple(action_levels),failure_snapshots=failure_snapshots,raw_lidar_cells=raw_lidar_cells,cprofile_case=cprofile_case)
    with BatchProgress("Stack comparison",len(pending),workers=count) as progress:
        if pending:
            context=multiprocessing.get_context("spawn")
            with runtime.numerical_threads(), ProcessPoolExecutor(max_workers=count,mp_context=context,max_tasks_per_child=1) as executor:
                jobs=iter(pending);futures={};stopped=False
                def submit_one():
                    job=next(jobs,None)
                    if job is not None:futures[executor.submit(worker,(plan,job,str(directory),options))]=job
                for _ in range(count):submit_one()
                with (directory/"episodes.jsonl").open("a",encoding="utf-8") as stream:
                    while futures:
                        finished,_=wait(futures,return_when=FIRST_COMPLETED)
                        for future in finished:
                            job=futures.pop(future)
                            try:row=future.result()
                            except Exception as error:
                                row=dict(**job,design_id=plan["id"],status="error",
                                         error=f"Worker failed: {type(error).__name__}: {error}")
                            rows.append(row)
                            stream.write(json.dumps(c.clean(row),allow_nan=False)+"\n");stream.flush()
                            outcome="error" if row["status"]=="error" else "goal" if row["result"]["success"] else "failure"
                            progress.update(f"{row['profile']} {row['case']['family']}",outcome)
                            reason=stop_reason(row)
                            if reason:
                                stopped=True
                                c.write_json(directory/"invariant_stop.json",dict(reason=reason,job=row["job_key"],
                                    interpretation="No new work submitted. Already running jobs are retained; investigate before resuming."))
                        if not stopped:
                            for _ in finished:submit_one()
    summary=s.summarize(plan,rows)
    c.write_json(directory/"summary.json",summary)
    print(json.dumps(c.clean(summary),indent=2,allow_nan=False))
    return 2 if any(g["errors"] or g["missing"] for g in summary["groups"]) else 0


def main(argv=None):
    args=arguments(argv)
    if args.command=="design":
        case_list=s.saved_cases(args.suite,args.missions) if args.missions else s.cases(args.families,args.seed)
        names=args.profiles or s.GROUPS[args.group or "screen"]
        plan=s.design(case_list,names,strategies=args.strategies,horizon=args.horizon,contact_mode=args.contact_mode)
        directory=runtime.destination(args.out)
        c.write_json(directory/"design.json",plan)
        for case in case_list:c.write_json(directory/"cases"/(case["family"]+".json"),case)
        for name,cfg in plan["profiles"].items():c.write_json(directory/"profiles"/(name+".json"),cfg)
        print(f"Saved {directory.resolve()}/design.json; mission cost={len(s.jobs(plan))}; native qualified=false")
        return 0
    path=design_path(args.design);plan=c.read_json(path);s.validate(plan)
    if args.command=="report":
        report=s.summarize(plan,read_rows(path.parent/"episodes.jsonl"))
        c.write_json(path.parent/"summary.json",report)
        print(json.dumps(c.clean(report),indent=2,allow_nan=False));return 0
    return run_jobs(plan,path,args.workers,retry_errors=args.retry_errors,dry_run=args.dry_run,
                    action_log=args.action_log,save_traces=args.save_traces,profile_mode=args.profile_mode,
                    action_levels=args.action_levels,failure_snapshots=args.failure_snapshots,
                    raw_lidar_cells=[tuple(map(int,v.split(","))) for v in args.raw_lidar_cell],cprofile_case=args.cprofile_case)


if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError) as error:
        print(f"ERROR: {error}",file=sys.stderr);raise SystemExit(2)
