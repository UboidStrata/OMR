#!/usr/bin/env python3
"""Focused missions, failure-bank checks and information-by-policy comparisons."""
import argparse
from collections import Counter
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c,benchmarking as b
from omr.contracts import STACK_VERSION
from omr import runtime
from omr.progress import BatchProgress
from omr.strategies import REGISTRY


def case(seed,variant,appearance):
    layout=dict(seed=seed,base_kind="feshfesh",variant=variant)
    value=dict(layout=layout,appearance=appearance,noise_repeat=0,
               sensor_seed=int(c.digest(dict(layout=layout,repeat=0))[:8],16),
               world_block=str(seed),layout_id=c.digest(layout)[:12],nominal=variant=="nominal")
    value["id"]=c.digest(value)[:16]
    return value


def run_job(args):
    manifest,job,directory,trace=args
    row=dict(**job,manifest_id=manifest["id"],source_sha256=manifest["source"]["sha256"],
             execution_stack=STACK_VERSION,actual_source_sha256=c.source_identity()["sha256"],
             environment=c.environment(),status="error")
    try:
        from omr.runner import run_episode
        cfg={**manifest["cfg"],"information_mode":job["information"]}
        terrain,physical=c.make_world(job["case"])
        result,log,_=run_episode(kind="feshfesh",seed=job["case"]["layout"]["seed"],
            strategy=job["strategy"],cfg=cfg,terrain_override=terrain,
            sensor_seed=job["case"]["sensor_seed"],max_time=manifest["horizon_s"],diagnostics=trace)
        row.update(status="complete",result=result,physical_sha256=physical)
        if trace:
            path=Path(directory)/"traces"/(job["job_key"]+".jsonl.gz")
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix(".tmp")
            with gzip.open(temporary,"wt") as stream:
                for item in log["diagnostics"]:stream.write(json.dumps(c.clean(item),allow_nan=False)+"\n")
            temporary.replace(path);row["trace"]=str(path.relative_to(directory))
    except Exception as error:
        row.update(error=str(error),traceback=traceback.format_exc())
    return c.clean(row)


def _check_inputs(cases,strategies,information,horizon_s):
    if not cases or len({x['id'] for x in cases})!=len(cases):raise ValueError("Duplicate or empty cases")
    if not strategies or len(set(strategies))!=len(strategies) or set(strategies)-set(REGISTRY):raise ValueError("Unknown or duplicate policies")
    if not information or len(set(information))!=len(information) or set(information)-{"normal","initial_truth","readonly_terrain"}:raise ValueError("Unknown or duplicate information modes")
    if len(information)>1 and set(strategies)&{"oracle","oracle_initial","omr_truth"}:
        raise ValueError("Information factorial requires ordinary policies; use reactive/periodic/threshold/omr with explicit modes")
    if not math.isfinite(horizon_s) or horizon_s<=0 or not math.isclose(horizon_s/.1,round(horizon_s/.1),abs_tol=1e-7):
        raise ValueError("Horizon must be a positive whole number of control ticks")


def manifest(cases,cfg,strategies,information,horizon_s,purpose):
    _check_inputs(cases,strategies,information,horizon_s)
    data=dict(schema=2,stack_version=STACK_VERSION,purpose=purpose,source=c.source_identity(),
              environment=c.environment(),cfg=c.resolve(cfg),cases=cases,strategies=strategies,
              information=information,horizon_s=horizon_s,
              interpretation="Development evidence; no profile or held-out reliability qualification")
    data["id"]=c.digest(data)[:16]
    return data


def jobs(data):
    return [dict(case=world,strategy=strategy,information=information,
                 job_key=c.digest([data["id"],world["id"],strategy,information])[:24])
            for world in data["cases"] for strategy in data["strategies"] for information in data["information"]]


def validate_rows(data,rows):
    if data["id"]!=c.digest({k:v for k,v in data.items() if k!="id"})[:16]:raise ValueError("Manifest changed")
    if data.get("schema")!=2 or data.get("stack_version")!=STACK_VERSION:
        raise ValueError("Unsupported research execution stack")
    _check_inputs(data["cases"],data["strategies"],data["information"],data["horizon_s"])
    expected={x["job_key"]:x for x in jobs(data)}
    latest={}
    for row in rows:
        key=row["job_key"]
        if key not in expected or row.get("manifest_id")!=data["id"] or row.get("source_sha256")!=data["source"]["sha256"]:
            raise ValueError("Episode identity mismatch")
        if any(row[k]!=expected[key][k] for k in ("case","strategy","information")):
            raise ValueError("Episode inputs mismatch")
        latest[key]=row
    # Record source changes as provenance; do not forbid legitimate source edits.
    # The immutable design, cases, policy, information mode and stack still match.
    for row in latest.values():
        if row.get("status") not in ("complete", "error"):
            raise ValueError("Unknown episode status")
        if row.get("execution_stack") != data["stack_version"]:
            raise ValueError("Episode uses another execution stack")
        if row["status"] == "complete" and (not isinstance(row.get("result"), dict) or not row.get("physical_sha256")):
            raise ValueError("Completed episode lacks result or physical identity")
        if row["status"] == "complete":
            result=row["result"]
            if (type(result.get("success")) is not bool or "failure" not in result
                    or type(result.get("violations")) is not int or result["violations"]<0
                    or any(type(result.get(k)) not in (int,float) or not math.isfinite(result[k]) or result[k]<0
                           for k in ("time","hazard_time"))):
                raise ValueError("Completed episode has invalid or missing outcome metrics")
            if (row["strategy"] not in ("oracle","oracle_initial","omr_truth")
                    and result.get("information_mode",row["information"])!=row["information"]):
                raise ValueError("Executed information mode differs from the planned treatment")
    return expected,latest


def summarize(data,rows):
    expected,latest=validate_rows(data,rows)
    errors=sum(x["status"]!="complete" for x in latest.values())
    result=dict(expected=len(expected),complete=len(latest)-errors,missing=len(expected)-len(latest),software_errors=errors)
    if result["missing"] or errors:
        return dict(**result,status="incomplete",summary=None)
    physical={}
    for row in latest.values():
        key=row["case"]["layout_id"]
        if key in physical and physical[key]!=row["physical_sha256"]:raise ValueError("Physical world mismatch")
        physical[key]=row["physical_sha256"]
    flat=[b.flatten(x,arm=x["strategy"]+":"+x["result"].get("information_mode",x["information"])) for x in latest.values()]
    sources=dict(Counter(x.get("actual_source_sha256", "unrecorded") for x in latest.values()))
    infer=len(sources)==1 and 'unrecorded' not in sources
    return dict(**result,status="complete",execution_sources=sources,summary=b.summaries(flat),
                paired=b.paired(flat,reference="omr:normal") if infer else None,
                paired_inference_status='single_execution_source' if infer else 'withheld_mixed_or_missing_execution_sources',
                failure_counts=dict(Counter(x["result"]["failure"] for x in latest.values() if not x["result"]["success"])))


def plot(path,out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with gzip.open(path,"rt") as f:rows=[json.loads(line) for line in f]
    if not rows:raise ValueError("Empty trace")
    fig,axes=plt.subplots(1,4,figsize=(15,3.8),constrained_layout=True)
    xy=np.array([r["post_xy"] for r in rows]);t=[r["pre_t"] for r in rows]
    axes[0].plot(xy[:,0],xy[:,1]);axes[0].set(xlabel="x (m)",ylabel="y (m)",title="Recorded trajectory",aspect="equal")
    axes[1].plot(t,[r["proprio"]["slip_ema"] for r in rows],label="slip EMA")
    axes[1].plot(t,[r["proprio"]["v"] for r in rows],label="body speed (m/s)")
    axes[1].set(xlabel="Measurement time (s)",title="Proprioception");axes[1].legend()
    axes[2].step(t,[r["final_command"][0] for r in rows],label="v command (m/s)")
    axes[2].step(t,[r["final_command"][1] for r in rows],label="yaw command (rad/s)")
    axes[2].set(xlabel="Decision time (s)",title="Applied commands");axes[2].legend()
    if all(row.get("positive_work_j") is not None for row in rows):
        axes[3].plot([row["post_t"] for row in rows],[row["positive_work_j"] for row in rows])
    else:axes[3].text(.1,.5,"Work not recorded",transform=axes[3].transAxes)
    axes[3].set(xlabel="State time (s)",ylabel="Positive joint work (J)",title="Mechanical work")
    target=Path(out);target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=160);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor")
    q=sub.add_parser("plot");q.add_argument("--trace",required=True);q.add_argument("--out",required=True)
    q=sub.add_parser("analyze");q.add_argument("--manifest",required=True)
    for name in ("run","suite","information"):
        q=sub.add_parser(name);q.add_argument("--out",required=True)
        q.add_argument("--cfg-file",default=str(ROOT/"configs/repaired_default.json"))
        q.add_argument("--strategies",nargs="+",choices=tuple(REGISTRY),default=["omr"] if name=="run" else ["reactive","omr"])
        q.add_argument("--max-time",type=float,default=160.);q.add_argument("--workers",type=int,default=1)
        q.add_argument("--trace",action="store_true");q.add_argument("--dry-run",action="store_true")
        q.add_argument("--resume",action="store_true",help="Continue the named output directory; otherwise create a numbered new run")
        q.add_argument("--retry-errors",action="store_true");q.add_argument("--set",action="append",default=[],metavar="KEY=JSON")
        if name=="run":
            q.add_argument("--seed",type=int,default=330000)
            q.add_argument("--variant",choices=c.VARIANTS,default="nominal")
            q.add_argument("--appearance",choices=("hidden","visible"),default="visible")
        else:q.add_argument("--bank",default=str(ROOT/"configs/failure_bank.json"))
    a=p.parse_args(argv)
    if a.command=="doctor":
        state=c.doctor();print(json.dumps(state,indent=2));return 0 if state["ready_for_physics"] else 2
    if a.command=="plot":
        from omr.runtime import result_file
        target=result_file(a.out,'trace.png');plot(a.trace,target);print(f'Output {target.parent}');return 0
    if a.command=="analyze":
        path=Path(a.manifest);data=c.read_json(path)
        result=summarize(data,c.read_attempts(path.parent/"episodes.jsonl"))
        c.write_json(path.parent/"summary.json",result);print(result["status"].capitalize())
        return 0 if result["status"]=="complete" else 2
    if a.workers<1 or not math.isfinite(a.max_time) or a.max_time<=0 or abs(a.max_time*10-round(a.max_time*10))>1e-7:p.error("Positive workers and whole control ticks required")
    from omr.configuration import load as load_configuration
    cfg=load_configuration(a.cfg_file)
    for item in a.set:
        key,value=item.split("=",1);cfg[key]=json.loads(value)
    cfg=c.resolve(cfg)
    cases=([case(a.seed,a.variant,a.appearance)] if a.command=="run" else
           [case(x["seed"],x["variant"],x["appearance"]) for x in c.read_json(a.bank)["cases"]])
    information=["normal","initial_truth","readonly_terrain"] if a.command=="information" else [cfg["information_mode"]]
    data=manifest(cases,cfg,a.strategies,information,a.max_time,a.command)
    directory=runtime.destination(a.out,resume=a.resume);manifest_path=directory/"manifest.json"
    if a.resume:
        saved=c.read_json(manifest_path)
        if any(saved[k]!=data[k] for k in ("cfg","cases","strategies","information","horizon_s")):
            raise ValueError("Resume inputs differ; use a new output directory")
        data=saved
    if not manifest_path.exists():c.write_json(manifest_path,data)
    episodes=directory/"episodes.jsonl"
    with c.run_lock(directory):
        # Preserve an interrupted final write before the strict reader runs.
        # The lock is released here, before the execution lock below.
        with runtime.record_stream(episodes):pass
        expected,previous=validate_rows(data,c.read_attempts(episodes))
    pending=[x for key,x in expected.items() if key not in previous or (a.retry_errors and previous[key]["status"]!="complete")]
    count=runtime.workers(a.workers,len(pending))
    print(f"Output {directory}",file=sys.stderr,flush=True)
    if a.dry_run:print(f"Designed {len(expected)}; pending {len(pending)}; workers {count}");return 0
    if pending and data.get("stack_version")!=STACK_VERSION:raise ValueError("Saved design uses another execution stack; start a new run")
    if pending and not c.doctor()["ready_for_physics"]:raise RuntimeError("Native dependencies missing; design saved, no simulation was run")
    if pending:
        with c.run_lock(directory),runtime.native_logs(directory),mp.get_context("spawn").Pool(count) as pool,runtime.record_stream(directory/"episodes.jsonl") as stream,BatchProgress(a.command,len(expected),done=len(expected)-len(pending),workers=count) as progress:
            args=[(data,x,str(directory),a.trace) for x in pending]
            for row in pool.imap_unordered(run_job,args):
                stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush()
                outcome="error" if row["status"]!="complete" else "goal" if row["result"]["safe_success"] else "failed"
                progress.update(f"{row['strategy']} {row['case']['layout']['seed']} {outcome}",outcome)
    result=summarize(data,c.read_attempts(directory/"episodes.jsonl"))
    c.write_json(directory/"summary.json",result)
    return 0 if result["status"]=="complete" else 2


if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        print(str(error),file=sys.stderr);raise SystemExit(2)
