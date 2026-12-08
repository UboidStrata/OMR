#!/usr/bin/env python3
"""Known development regressions. A passing gate permits a NEW research study.

Baseline navigation failures are expected controls. Repaired cases must reach
the goal; a protected stop or a completed backtrack alone does not pass.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from omr import calibration as c


def definitions(smoke=False):
    cases=[dict(name="seed101",generator="original",seed=101,variant="large_patch",appearance="hidden",critical=True)]
    if smoke:return cases
    for seed in (60000,80000,80001,80002,80003):
        cases.append(dict(name=f"large_hidden_{seed}",generator="canonical",seed=seed,variant="large_patch",appearance="hidden",critical=True))
    for seed in (60000,80000):
        cases.append(dict(name=f"nominal_{seed}",generator="canonical",seed=seed,variant="nominal",appearance="visible",critical=False))
    for appearance in ("hidden","visible"):
        cases.append(dict(name=f"short_{appearance}_60000",generator="canonical",seed=60000,variant="short_strip",appearance=appearance,critical=False))
    return cases


def design(cfg,smoke=False,only_case=None):
    if smoke and only_case:raise ValueError("Choose --smoke or --only-case, not both")
    cases=definitions(smoke)
    if only_case:
        cases=[case for case in cases if case["name"]==only_case]
        if not cases:raise ValueError("Unknown diagnostic case: "+only_case)
    raw_cfg=dict(cfg)
    cfg=c.resolve(cfg)
    if not cfg["mobility_guard"]:raise ValueError("Repaired diagnostic cfg must enable mobility_guard")
    source=c.source_identity()["sha256"]
    jobs=[]
    for case in cases:
        modes=[("baseline","omr",{**cfg,"mobility_guard":False}),
               ("repaired","omr",cfg)]
        if case["name"]=="seed101" and not smoke and not only_case:
            modes += [("selected4","omr",{**cfg,"mobility_guard":False,"patch_radius_m":4.0}),
                      ("oracle","oracle",{**cfg,"mobility_guard":False}),
                      ("omr_truth","omr_truth",{**cfg,"mobility_guard":False})]
        for mode,strategy,values in modes:
            job=dict(case=case,mode=mode,strategy=strategy,cfg=c.resolve(values),source_sha256=source,horizon_s=2.0 if smoke else 160.0)
            job["id"]=c.digest(job)[:20];jobs.append(job)
    return dict(schema=1,purpose="smoke" if smoke else "case_debug" if only_case else "development_regression",source_sha256=source,
                environment=c.environment(),repaired_raw_cfg=raw_cfg,jobs=jobs)


def perform(args):
    job,directory,workers,quiet,retry=args
    from scripts.run_headless import execute
    prefix=Path(directory)/"episodes"/(job["case"]["name"]+"_"+job["mode"])
    path=Path(str(prefix)+"_run.json")
    if path.exists():
        previous=c.read_json(path)
        if previous.get("run_id")!=job["id"] or previous.get("source_sha256")!=job["source_sha256"]:
            raise ValueError("Existing diagnostic belongs to different source/configuration")
        if previous.get("environment")!=c.environment():
            raise ValueError("Diagnostic runtime environment changed; use a new output directory")
        if previous["status"]=="complete":return dict(job=job,record=previous,resumed=True)
        if not retry:return dict(job=job,record=previous,resumed=True)
    case=job["case"];terrain=None;sensor_seed=case["seed"]
    try:
        if case["generator"]=="canonical":
            layout=dict(seed=case["seed"],base_kind="feshfesh",variant=case["variant"])
            terrain,physical=c.make_world(dict(layout=layout,appearance=case["appearance"]))
            sensor_seed=int(c.digest(dict(layout=layout,repeat=0))[:8],16)
        else:
            from omr.terrain import make_terrain
            terrain=make_terrain("feshfesh",case["seed"])
        record=execute(kind="feshfesh",seed=case["seed"],strategy=job["strategy"],cfg=job["cfg"],
              max_time=job["horizon_s"],out=prefix,terrain_override=terrain,sensor_seed=sensor_seed,
              save_traces=True,quiet=quiet,progress_interval_s=3.0,overwrite=retry,
              run_identity=job["id"],worker_count=workers,action_log=True,
              log_metadata=dict(nominal=case["variant"]=="nominal",condition=case["variant"]+":"+case["appearance"],
                                world_block=str(case["seed"]),physical_sha256=c.physical_identity(terrain)))
    except Exception as error:
        record=c.read_json(path) if path.exists() else dict(status="error",error=str(error),traceback=traceback.format_exc())
    return dict(job=job,record=record,resumed=False)


def make_gate(manifest,records):
    by_id={row["job"]["id"]:row for row in records}
    failures=[]
    physical={}
    for job in manifest["jobs"]:
        row=by_id.get(job["id"])
        if row is None or row["record"]["status"]!="complete":
            failures.append(job["case"]["name"]+"/"+job["mode"]+": missing or software error")
            continue
        record=row["record"]
        if (record.get("run_id")!=job["id"] or record.get("source_sha256")!=job["source_sha256"]
                or record.get("cfg")!=job["cfg"] or record.get("environment")!=manifest["environment"]):
            failures.append(job["case"]["name"]+"/"+job["mode"]+": record identity mismatch")
            continue
        identity=record.get("physical_sha256")
        if not identity:
            failures.append(job["case"]["name"]+": missing physical terrain identity")
            continue
        physical.setdefault(job["case"]["name"],set()).add(identity)
        if job["mode"]!="repaired":continue
        result=row["record"]["result"]
        if not result["success"]:
            reason=result.get("mobility",{}).get("reason") or result.get("controller_stop_reason")
            failures.append(job["case"]["name"]+": "+str(result["failure"])+(": "+str(reason) if reason else ""))
        elif job["case"]["critical"] and result.get("violations",0)>0:
            failures.append(job["case"]["name"]+": reached goal with lethal-ground exposure")
    for name,hashes in physical.items():
        if len(hashes)>1:failures.append(name+": physical pairing mismatch")
    status="failed" if failures else "passed"
    if manifest["purpose"]=="smoke":status="smoke_only"
    elif manifest["purpose"]=="case_debug":status="case_only_failed" if failures else "case_only_passed"
    gate=dict(schema=1,suite_version=1,purpose=manifest["purpose"],
              status=status,
              source_sha256=manifest["source_sha256"],manifest_sha256=c.digest(manifest),
              environment=manifest["environment"],
              physical_identities={k:sorted(v) for k,v in physical.items()},
              expected_episodes=len(manifest["jobs"]),recorded_episodes=len(records),failures=failures,
              rule="All repaired development cases reach goal; critical cases have no lethal-ground exposure; no software errors. Baseline navigation failures do not fail the gate.",
              interpretation="Development evidence only. A passing gate does not establish held-out reliability or optimal parameters.")
    if "repaired_raw_cfg" in manifest:gate["repaired_raw_cfg"]=manifest["repaired_raw_cfg"]
    gate["gate_id"]=c.digest(gate)[:16]
    return gate


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/revision_checks")
    p.add_argument("--cfg-file",default=str(ROOT/'configs/mobility_default.json'))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--smoke",action="store_true");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--only-case",choices=[case["name"] for case in definitions()],
                   help="Debug one paired case; cannot certify the full development gate")
    p.add_argument("--quiet-progress",action="store_true");p.add_argument("--retry-errors",action="store_true")
    a=p.parse_args(argv)
    if a.workers<1:p.error("workers must be positive")
    manifest=design(c.read_json(a.cfg_file),a.smoke,a.only_case)
    if a.dry_run:
        print(json.dumps(dict(episodes=len(manifest["jobs"]),purpose=manifest["purpose"],horizon_s=manifest["jobs"][0]["horizon_s"],out=a.out),indent=2));return 0
    if not c.doctor()["ready_for_physics"]:raise RuntimeError("Native dependencies missing. Run calibrate.py doctor in the locked environment.")
    directory=Path(a.out);directory.mkdir(parents=True,exist_ok=True)
    with c.run_lock(directory):
        path=directory/'manifest.json'
        if path.exists() and c.read_json(path)!=manifest:
            raise ValueError("Diagnostic source or design changed; choose a NEW --out directory")
        c.write_json(path,manifest)
        from omr.progress import BatchProgress
        from omr.native_output import banner
        import os
        banner();os.environ["OMR_NATIVE_NOTICE"]="1"
        os.environ.setdefault("OMR_NATIVE_LOG_DIR",str(directory/"native_logs"))
        jobs=[(j,str(directory),a.workers,True,a.retry_errors) for j in manifest["jobs"]]
        rows=[]
        with BatchProgress("development",len(jobs),workers=a.workers,quiet=a.quiet_progress) as progress:
            def consume(iterator):
                for row in iterator:
                    rows.append(row);r=row["record"];result=r.get("result",{})
                    outcome="GOAL" if result.get("success") else "FAIL:"+str(result.get("failure")) if r["status"]=="complete" else "ERROR"
                    progress.update(f"last {row['job']['case']['name']} {row['job']['mode']} {outcome}"+
                                    (" reused" if row.get("resumed") else ""),
                                    "error" if r["status"]!="complete" else "goal" if result.get("success") else "fail")
            if a.workers==1:consume(map(perform,jobs))
            else:
                import multiprocessing as mp
                with mp.get_context("spawn").Pool(a.workers) as pool:consume(pool.imap_unordered(perform,jobs))
        rows.sort(key=lambda x:x["job"]["id"])
        c.write_json(directory/'suite_report.json',dict(manifest=manifest,episodes=rows))
        gate=make_gate(manifest,rows);c.write_json(directory/'development_gate.json',gate)
        summary=[]
        for row in rows:
            j=row["job"];r=row["record"];v=r.get("result",{})
            summary.append(dict(case=j["case"]["name"],mode=j["mode"],status=r["status"],success=v.get("success"),
                  failure=v.get("failure"),simulation_s=v.get("time"),wall_s=r.get("job_wall_s"),
                  mobility_returns=v.get("n_mobility_returns"),completed_returns=v.get("n_mobility_returns_completed"),
                  violation_ticks=v.get("violations"),abort_reason=v.get("mobility",{}).get("reason"),
                  controller_replans=v.get("controller_replan_attempts"),controller_stop_reason=v.get("controller_stop_reason")))
        with (directory/'suite_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(f"Development gate: {gate['status']}. Details: {directory/'development_gate.json'}")
    return 0 if gate["status"] in ("passed","case_only_passed") or (a.smoke and not any(r["record"]["status"]!="complete" for r in rows)) else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);raise SystemExit(2)
