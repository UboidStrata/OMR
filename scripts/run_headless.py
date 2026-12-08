#!/usr/bin/env python3
"""One episode without video, with progress, timing and optional diagnostic traces."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr.configuration import load as load_config


def execute(*,kind="feshfesh",seed=101,strategy="omr",cfg=None,max_time=160,
            out="results/headless",sensor_seed=None,terrain_override=None,
            save_traces=False,progress_interval_s=1.0,quiet=False,overwrite=False,
            run_identity=None,worker_count=1,action_log=False,action_levels=("E","T","P"),
            log_metadata=None,profile_mode="summary",fast_reads=True,failure_snapshots=False,raw_lidar_cells=()):
    from omr.progress import TerminalProgress
    cfg=load_config(overrides=cfg)
    prefix=Path(out);prefix.parent.mkdir(parents=True,exist_ok=True)
    summary=Path(str(prefix)+"_summary.json")
    metadata=Path(str(prefix)+"_run.json")
    trace_path=Path(str(prefix)+"_trace.jsonl")
    action_path=Path(str(prefix)+".actionlog.jsonl")
    if not overwrite and any(p.exists() for p in (summary,metadata,trace_path,action_path)):
        raise ValueError(f"Output already exists for {prefix}; choose a new prefix or use --overwrite")
    started=time.perf_counter()
    record=dict(status="error",source_sha256=c.source_identity()["sha256"],source_v2=c.source_identity(version=2),kind=kind,seed=seed,
                sensor_seed=seed if sensor_seed is None else sensor_seed,strategy=strategy,cfg=cfg,
                horizon_s=max_time,environment=c.environment(),run_id=run_identity,workers=worker_count)
    if terrain_override is not None:record["physical_sha256"]=c.physical_identity(terrain_override)
    try:
        from omr.instrumentation import Recorder,recording,span
        from omr.telemetry import logging
        from omr.snapshots import capturing
        recorder=None if profile_mode=="off" else Recorder(mode=profile_mode)
        with recording(recorder),span("runner.native_module_import"):
            from omr.runner import run_episode
        meta=dict(scenario=kind,seed=seed,strategy=strategy,cfg=cfg,source="omr",
                  code_sha256=record["source_sha256"],sensor_seed=record["sensor_seed"],
                  versions=record["environment"]["versions"],**dict(log_metadata or {}))
        with logging(action_path if action_log else None,meta,action_levels),recording(recorder), capturing(prefix if failure_snapshots else None,raw_lidar_cells) as capture:
            result,log,_=run_episode(kind=kind,seed=seed,strategy=strategy,cfg=cfg,max_time=max_time,
                sensor_seed=sensor_seed,terrain_override=terrain_override,diagnostics=save_traces,
                progress_cb=TerminalProgress(prefix.name,quiet),progress_interval_s=progress_interval_s,fast_reads=fast_reads)
        if capture is not None:record["failure_snapshots"]=capture.finish(result)
        record.update(status="complete",result=result,timings={} if recorder is None else recorder.summary(),
                      profile_mode=profile_mode,fast_reads=fast_reads)
        if recorder is not None:
            recorder.export(prefix,metadata={k:record[k] for k in ("source_sha256","kind","seed","sensor_seed","strategy","cfg","horizon_s","environment")})
            record["profile_path"]=str(prefix)+"_profile.json"
        if action_log:record["action_log_path"]=action_path.name
        c.write_json(summary,result)
        c.write_json(Path(str(prefix)+"_timings.json"),record["timings"])
        if save_traces:
            with trace_path.open("w") as f:
                for row in log.get("diagnostics",[]):
                    f.write(json.dumps(c.clean(row),allow_nan=False)+"\n")
            record["trace_path"]=trace_path.name
    except Exception as e:
        record.update(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc())
        c.write_json(Path(str(prefix)+"_error.json"),record)
        raise
    finally:
        try:
            import pybullet as bullet
            if bullet.isConnected():bullet.disconnect()
        except ImportError:
            pass
        record["job_wall_s"]=time.perf_counter()-started
        c.write_json(metadata,record)
    return record


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",default="feshfesh");p.add_argument("--seed",type=int,default=101)
    p.add_argument("--strategy",default="omr")
    p.add_argument("--cfg", default="{}")
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument("--cfg-file")
    profiles.add_argument("--profile", help="a profile name in configs/experiments/")
    p.add_argument("--max-time","--max_time",type=float,default=160)
    p.add_argument("--out",required=True);p.add_argument("--save-traces",action="store_true")
    p.add_argument("--progress-interval",type=float,default=1)
    p.add_argument("--quiet",action="store_true");p.add_argument("--overwrite",action="store_true")
    p.add_argument("--action-log",action="store_true")
    p.add_argument("--profile-mode",choices=("off","summary","ticks","full"),default="summary")
    p.add_argument("--reference-reads",action="store_true")
    p.add_argument("--failure-snapshots",action="store_true",help="Save bounded frozen-belief queries only for failed/unsafe missions")
    a=p.parse_args(argv)
    if a.max_time<=0 or a.progress_interval<=0:p.error("time and progress interval must be positive")
    overrides = json.loads(a.cfg)
    if a.profile:
        from omr.stack_experiments import profile
        cfg = load_config(overrides={**profile(a.profile), **overrides})
    else:
        cfg = load_config(a.cfg_file, overrides=overrides)
    r=execute(kind=a.kind,seed=a.seed,strategy=a.strategy,cfg=cfg,max_time=a.max_time,out=a.out,
              save_traces=a.save_traces,progress_interval_s=a.progress_interval,quiet=a.quiet,overwrite=a.overwrite,
              action_log=a.action_log,profile_mode=a.profile_mode,fast_reads=not a.reference_reads,failure_snapshots=a.failure_snapshots)
    print(json.dumps(c.clean(dict(result=r["result"],summary=a.out+"_summary.json")),indent=2,allow_nan=False))
    return 0 if r["result"]["success"] else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as e:
        print(f"ERROR: {e}",file=sys.stderr);raise SystemExit(2)
