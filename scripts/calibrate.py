#!/usr/bin/env python3
"""Auditable design, run, select and evaluate commands. See docs/USAGE.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import calibration as c


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json",action="store_true",help="Print the complete JSON report instead of a console summary")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Dependency, version and timing-contract information")
    audit = sub.add_parser("inventory", help="Export exposed settings and source numeric audit")
    audit.add_argument("--out", default="results/parameter_inventory")
    design = sub.add_parser("design", help="Create an immutable study before running episodes")
    design.add_argument("--out", required=True)
    design.add_argument("--spec", help="JSON object of make_design keyword arguments")
    design.add_argument("--trials", type=int, default=9)
    design.add_argument("--method", choices=("screen", "random"), default="screen",
                        help="screen uses default plus one-factor low/high probes; --trials caps random only")
    design.add_argument("--train-worlds", type=int, default=2)
    design.add_argument("--validation-worlds", type=int, default=2)
    design.add_argument("--final-worlds", type=int, default=4)
    design.add_argument("--noise-repeats", type=int, default=1)
    design.add_argument("--horizon", type=float, default=160)
    design.add_argument("--seed", type=int, default=429)
    design.add_argument("--smoke", action="store_true", help="One-second wiring check; cannot export profiles")
    design.add_argument("--include-baselines", action="store_true")
    design.add_argument("--development-gate",help="Override the spec's development_gate_path")
    run = sub.add_parser("run", help="Execute or resume one phase")
    run.add_argument("--study", required=True)
    run.add_argument("--phase", choices=("tuning", "validation", "final"), required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--retry-errors", action="store_true")
    run.add_argument("--save-traces", action="store_true")
    run.add_argument("--progress-interval",type=float,default=5.0)
    run.add_argument("--quiet-progress",action="store_true")
    for name in ("report", "shortlist", "freeze", "regress"):
        s = sub.add_parser(name)
        s.add_argument("--study", required=True)
        if name == "report":
            s.add_argument("--phase", choices=("tuning", "validation", "final"), required=True)
        if name == "shortlist":
            s.add_argument("--top", type=int, default=3)
        if name == "regress":
            s.add_argument("--workers",type=int,default=1)
            s.add_argument("--quiet-progress",action="store_true")
            s.add_argument("--retry-errors",action="store_true")
    demo = sub.add_parser("demo", help="Apply a validated static profile through the original demo")
    demo.add_argument("--profile", required=True)
    demo.add_argument("--kind", default="feshfesh")
    demo.add_argument("--seed", type=int, default=101)
    demo.add_argument("--out", default="results/calibrated_demo")
    demo.add_argument("--headless",action="store_true")
    demo.add_argument("--save-traces",action="store_true")
    args = p.parse_args(argv)
    if args.command == "doctor":
        result = c.doctor()
    elif args.command == "inventory":
        result = c.export_inventory(args.out)
    elif args.command == "design":
        target = Path(args.out)
        if (target / "study.json").exists():
            raise ValueError("Study already exists; choose a new directory")
        kw = c.read_json(args.spec) if args.spec else dict(trials=args.trials, method=args.method, train_worlds=args.train_worlds,
             validation_worlds=args.validation_worlds, final_worlds=args.final_worlds,
             noise_repeats=args.noise_repeats, seed=args.seed, horizon_s=args.horizon,
             include_baselines=args.include_baselines)
        if args.smoke:
            kw.update(purpose="smoke", trials=2, train_worlds=1, validation_worlds=1,
                      final_worlds=1, horizon_s=1.0, variants=["large_patch"], method="random")
        if args.development_gate:kw["development_gate_path"]=args.development_gate
        if args.include_baselines:kw["include_baselines"]=True
        study = c.make_design(**kw)
        c.write_json(target / "study.json", study)
        result = dict(study=str(target / "study.json"), study_id=study["id"], candidates=len(study["candidates"]),
                      cases_per_phase={k: len(v) for k, v in study["cases"].items()}, purpose=study["purpose"])
    elif args.command == "demo":
        profile = c.read_json(args.profile)
        cfg = c.resolve(profile["cfg"])
        command=[sys.executable, str(ROOT / "scripts/run_headless.py"), "--strategy", profile["strategy"],
                                "--kind", args.kind, "--seed", str(args.seed), "--out", args.out,
                                "--cfg", json.dumps(cfg)]
        if args.save_traces:command.append("--save-traces")
        return subprocess.call(command)
    else:
        path = Path(args.study)
        study = c.read_json(path)
        c.validate_design(study)
        directory = path.parent
        if args.command == "run":
            result = c.run_phase(study, args.phase, directory, workers=args.workers, dry_run=args.dry_run,
                                 retry_errors=args.retry_errors, save_traces=args.save_traces,
                                 progress_interval_s=0.0 if args.quiet_progress else args.progress_interval)
        elif args.command == "report":
            result = c.paired_final(study, directory) if args.phase == "final" else c.report_phase(study, args.phase, directory)
        elif args.command == "shortlist":
            result = c.shortlist(study, directory, args.top)
        elif args.command == "regress":
            result=c.regress_candidates(study,directory,workers=args.workers,
                    quiet_progress=args.quiet_progress,retry_errors=args.retry_errors)
        else:
            result = c.freeze(study, directory)
    if args.command=="doctor" and not args.json:
        print(f"Native dependencies ready: {result['ready_for_physics']}; missing={result['missing']}. "
              f"Python {sys.version.split()[0]}; physics/control/LiDAR=120/10/5 Hz. Use --json doctor for versions.")
    elif args.json or args.command not in ("run","report","shortlist"):
        print(json.dumps(c.clean(result), indent=2, allow_nan=False))
    elif args.command=="run":
        print(f"{result['phase']}: {result['completed']}/{result['expected']} complete, "
              f"{result['pending']} pending, {result['existing_errors']} software errors ({result.get('snapshot','plan')}).")
    elif args.command=="shortlist":
        print(f"Shortlist: {len(result['candidate_ids'])} configurations. "
              f"Diagnostic only: {result['diagnostic_only']}. Full details: {directory/'shortlist.json'}")
    else:
        print(f"{args.phase} report: {result.get('valid_episodes',0)} valid episodes. "
              f"Full details: {directory/(args.phase+'_report.json')}")
        for row in result.get("summary",[]):
            print(f"  {row['candidate_id']} {row['strategy']}: {round(row['success_rate']*row['n'])}/{row['n']} goals; "
                  f"qualifies={row['acceptable']}; {len(row['acceptance_failures'])} unmet criteria")
    if args.command=="regress" and result["passed_candidates"]==0:return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
