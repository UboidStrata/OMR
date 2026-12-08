#!/usr/bin/env python3
"""Audit a measured reference or prospectively qualify a static operating checkpoint."""
from __future__ import annotations
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import checkpoint as ck, calibration as c, runtime
from omr.progress import BatchProgress


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    a=sub.add_parser("audit",help="Zero-mission audit of a completed saved100 benchmark; never qualifies")
    a.add_argument("--run",required=True);a.add_argument("--out",required=True)
    p=sub.add_parser("plan",help="Freeze candidate, development history, thresholds and independent cases")
    p.add_argument("--cfg-file",required=True)
    p.add_argument("--development",nargs="+",required=True,help="Every candidate design/training/selection JSON with canonical cases; 'none' for an untuned manual profile")
    p.add_argument("--validation-worlds",type=int,default=20);p.add_argument("--seed0",type=int,default=1700000)
    p.add_argument("--development-gate",help="Passing stage2a gate.json for this exact candidate configuration")
    p.add_argument("--force-override",metavar="REASON",help="Explicit readiness override, recorded in plan and reports; existing qualification gates remain")
    p.add_argument("--out",required=True)
    r=sub.add_parser("run",help="Resume missing jobs; stop if saved100 preservation fails before validation")
    r.add_argument("--plan",required=True);r.add_argument("--workers",type=int,default=4)
    r.add_argument("--dry-run",action="store_true")
    r.add_argument("--force-override",metavar="REASON",help="Explicit readiness override for an archived plan; recorded in readiness.json")
    r.add_argument("--retry-errors",action="store_true",help="Archive software-error attempts and retry those jobs; completed outcomes are retained")
    q=sub.add_parser("qualify",help="Check records; export configuration and certificate only when qualified")
    q.add_argument("--plan",required=True)
    return parser.parse_args(argv)


def export(directory,plan,report):
    """Publish only a qualified artifact; keep reports for every outcome."""
    readiness=plan.get("development_readiness")
    override=directory/"readiness.json"
    if override.exists():readiness=c.read_json(override)
    if readiness is not None:report=dict(report,development_readiness=readiness)
    ck.write_atomic(directory/"qualification.json",report)
    target=directory/"checkpoint"
    if report["qualified"]:
        target.mkdir(exist_ok=True)
        ck.write_atomic(target/"configuration.json",plan["cfg"])
        ck.write_atomic(target/"certificate.json",dict(report,configuration_file="configuration.json",
                         development_history=plan["development_history"],criteria=plan["criteria"],operating_domain=plan["operating_domain"],
                         source_at_design=plan["source_at_design"],environment_at_design=plan["environment_at_design"]))
    elif target.exists():
        # Prevent a stale qualified artifact from surviving changed evidence.
        archive=runtime.destination(directory/"previous_checkpoint")
        for path in target.iterdir():path.rename(archive/path.name)
        target.rmdir()


def run(plan,path,workers,dry_run=False,retry_errors=False,force_override=None):
    ck.validate_plan(plan);directory=path.parent;episodes=directory/"episodes.jsonl"
    if workers<1:raise ValueError("Workers must be positive")
    with c.run_lock(directory):
        with runtime.record_stream(episodes):pass
        rows=ck.read_rows(episodes);found,missing,errors=ck.validated_rows(plan,rows)
        if errors and not retry_errors:
            raise ValueError("Recorded software errors: diagnose then rerun with --retry-errors; completed navigation failures are valid evidence")
        if errors and not dry_run:
            archive=runtime.output_file(directory/"software_error_attempts.jsonl")
            archive.write_text("".join(__import__('json').dumps(row,allow_nan=False)+"\n" for row in rows if row["status"]=="error"))
            rows=[row for row in rows if row["status"]=="complete"]
            temporary=episodes.with_name(episodes.name+".retry.tmp")
            temporary.write_text("".join(__import__('json').dumps(row,allow_nan=False)+"\n" for row in rows))
            temporary.replace(episodes)
            found,missing,errors=ck.validated_rows(plan,rows)
        pending=[job for job in ck.jobs(plan) if job["job_key"] in missing or (retry_errors and job["job_key"] in errors)]
        count=runtime.workers(workers,len(pending))
        if dry_run:
            print(f"Plan {plan['id']}: total={len(found)+len(missing)}, pending={len(pending)}, workers={count}; preservation first, validation conditional")
            return 0
        completed_preservation=[row["result"] for row in rows if row["split"]=="preservation" and row["status"]=="complete"]
        if len(completed_preservation)==100 and (not ck.preservation_comparison(plan,completed_preservation)["passed"]
                or any(row.get("failure") in plan["criteria"]["forbidden_failures"] for row in completed_preservation)):
            report=ck.qualify(plan,rows);export(directory,plan,report)
            print(f"unqualified: preservation rejected; validation not run; {directory/'qualification.json'}")
            return 1
        if pending:
            readiness=plan.get("development_readiness") or {}
            if force_override:
                if not force_override.strip():raise ValueError("Override reason must not be empty")
                readiness=dict(passed=False,force_override=force_override)
            if not readiness.get("passed") and not readiness.get("force_override"):
                raise ValueError("Preservation BLOCKED: provide a passing 24-case development gate, or explicitly stamp --force-override REASON")
            ck.write_atomic(directory/"readiness.json",readiness)
        if pending and not c.doctor()["ready_for_physics"]:
            raise RuntimeError("Native dependencies missing; plan retained, no missions run")
        from omr.native_output import banner
        banner();previous=os.environ.get("OMR_NATIVE_NOTICE");os.environ["OMR_NATIVE_NOTICE"]="1"
        try:
            with runtime.native_logs(directory),runtime.record_stream(episodes) as stream, \
                 BatchProgress("Checkpoint",len(found)+len(missing),done=len(found),workers=count) as progress:
                stopped=False
                for split in ("preservation","validation"):
                    if stopped:break
                    if split=="validation":
                        pres=[row["result"] for row in rows if row["split"]=="preservation" and row["status"]=="complete"]
                        if (len(pres)!=100 or not ck.preservation_comparison(plan,pres)["passed"]
                                or any(row.get("failure") in plan["criteria"]["forbidden_failures"] for row in pres)):
                            progress.update("preservation rejected; validation not run",advance=0)
                            break
                    tasks=[job for job in pending if job["split"]==split]
                    if not tasks:continue
                    with runtime.numerical_threads(), mp.get_context("spawn").Pool(count) as pool:
                        for row in pool.imap_unordered(ck.execute_job,[(plan,dict(job,capture_prefix=str(directory/"failures"/job["job_key"]))) for job in tasks]):
                            stream.write(__import__('json').dumps(row,allow_nan=False)+"\n");stream.flush();rows.append(row)
                            outcome="error" if row["status"]!="complete" else "goal" if row["result"]["safe"] else "failure"
                            progress.update(f"{split} {row['index']} {outcome}",outcome)
                            defect=runtime.invariant_failure(row)
                            if defect:
                                ck.write_atomic(directory/"invariant_stop.json",dict(reason=defect,job=row["job_key"]))
                                pool.terminate();stopped=True;break
        finally:
            if previous is None:os.environ.pop("OMR_NATIVE_NOTICE",None)
            else:os.environ["OMR_NATIVE_NOTICE"]=previous
        report=ck.qualify(plan,rows);export(directory,plan,report)
    print(f"{report['status']}: {directory/'qualification.json'}")
    return 0 if report["qualified"] else 1


def main(argv=None):
    a=arguments(argv)
    if a.command=="audit":
        report=ck.audit_saved(a.run);directory=runtime.destination(a.out)
        ck.write_atomic(directory/"audit.json",report)
        # Intentionally not named configuration.json or a deployable checkpoint.
        ck.write_atomic(directory/"diagnostic_reference.json",dict(qualified=False,cfg=report["configuration"],
                         source_run=a.run,interpretation=report["interpretation"]))
        print(f"Diagnostic reference: {report['metrics']['safe_goals']}/100 safe; preservation eligible={report['preservation_eligible']}; {directory/'audit.json'}")
        return 0 if report["preservation_eligible"] else 1
    if a.command=="plan":
        plan=ck.make_plan(a.cfg_file,a.development,seed0=a.seed0,validation_worlds=a.validation_worlds)
        from omr.stage2a import verify_gate
        if a.development_gate and a.force_override:raise ValueError("Choose the development gate or an explicit override")
        if a.development_gate:
            readiness=verify_gate(a.development_gate,plan["cfg"])
            # Declare gate selection cases as development so their world families cannot leak into validation.
            plan["development_history"].append(dict(path=a.development_gate,sha256=readiness["id"],
                cases=readiness["cases"],world_seeds=sorted({ck.family(v) for v in readiness["cases"]}),role="Development gate selection"))
        elif a.force_override and a.force_override.strip():readiness=dict(passed=False,force_override=a.force_override)
        else:raise ValueError("Plan BLOCKED: --development-gate gate.json required; Stage 2A does not authorize 100-case sweeps")
        plan["development_readiness"]=readiness
        plan["id"]=c.digest({k:v for k,v in plan.items() if k!="id"})[:20]
        ck.validate_plan(plan)
        directory=runtime.destination(a.out);ck.write_atomic(directory/"plan.json",plan)
        print(f"Plan {directory/'plan.json'}; 100 preservation + {len(plan['validation_cases'])} conditional independent-validation missions")
        return 0
    path=Path(a.plan);plan=c.read_json(path);ck.validate_plan(plan)
    if a.command=="run":return run(plan,path,a.workers,a.dry_run,a.retry_errors,a.force_override)
    with c.run_lock(path.parent):
        report=ck.qualify(plan,ck.read_rows(path.parent/"episodes.jsonl"));export(path.parent,plan,report)
    print(f"{report['status']}: {path.parent/'qualification.json'}")
    return 0 if report["qualified"] else 1

if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError) as error:
        print(f"ERROR: {error}",file=sys.stderr);raise SystemExit(2)
