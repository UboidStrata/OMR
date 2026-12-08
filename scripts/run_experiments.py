#!/usr/bin/env python3
"""Compatibility interface for scenario sweeps, using the managed baseline runner.

The original scenario/seed/strategy arguments remain available. Results now live
in a numbered results/<name>/ directory. Use --resume --out <printed-directory>
to continue exactly that task; software errors require --retry-errors.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import benchmarking as b
from omr import calibration as c
from omr.configuration import load as load_config
from omr.runtime import destination
from scripts.benchmark_baselines import run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="main")
    p.add_argument("--scenarios", nargs="+", choices=b.SCENARIOS, default=list(b.SCENARIOS))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed0", type=int, default=100)
    p.add_argument("--strategies", nargs="+", choices=b.STRATEGIES,
                   default=["periodic", "threshold", "reactive", "omr", "omr_norevert", "thr_revert"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cfg", default="{}", help="JSON overrides on the repaired default profile")
    p.add_argument("--cfg-file")
    p.add_argument("--max-time", "--max_time", type=float, default=160)
    p.add_argument("--out", help="Output directory (default results/<name>)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--save-traces", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Create/inspect the design without running physics")
    a = p.parse_args(argv)
    if a.seeds < 1 or a.workers < 1:
        p.error("Seed and worker counts must be positive")
    if len(set(a.scenarios)) != len(a.scenarios):
        p.error("Duplicate scenarios")
    if a.retry_errors and not a.resume:
        p.error("--retry-errors requires --resume")
    cfg = load_config(a.cfg_file, overrides=json.loads(a.cfg))
    cases = [case for case in b.legacy_cases(a.seed0, a.seeds) if case["legacy_kind"] in a.scenarios]
    requested = b.make_design(cases=cases, cfg=cfg, strategies=a.strategies, horizon=a.max_time,
                              config_label="shared repaired defaults with explicit sweep overrides")
    directory = destination(a.out or ROOT / "results" / a.name, resume=a.resume)
    design_path = directory / "benchmark.json"
    if a.resume:
        design = c.read_json(design_path)
        b.validate(design)
        for field in ("cases", "cfg", "strategies", "horizon_s", "evaluation_phase"):
            if design.get(field) != requested[field]:
                raise ValueError(f"Resume task changed ({field}); use its original arguments or a new directory")
    else:
        design = requested
        c.write_json(design_path, design)
    print(f"Output {directory.resolve()}  design={design_path}", file=sys.stderr)
    return run(design, directory, a.workers, save_traces=a.save_traces,
               retry_errors=a.retry_errors, dry_run=a.dry_run)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        print("ERROR:", error, file=sys.stderr)
        raise SystemExit(2)
