#!/usr/bin/env python3
"""Run the saved 100-mission suite (or a subset) in parallel and compare case by case.

Examples:
  .venv/bin/python scripts/benchmark.py --workers 4
  .venv/bin/python scripts/benchmark.py --missions 0-19 --workers 4 --out results/first20
  .venv/bin/python scripts/benchmark.py --resume --out results/benchmark_1
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import missions as ms
from omr.progress import BatchProgress
from omr.runtime import destination, native_logs, record_stream, workers as cap_workers


def _job(index, suite, config, strategy, trace_dir, horizon):
    entries = ms.load_suite(suite)
    cfg = ms.load_config(config)
    result, log = ms.run_saved(entries[index], cfg, strategy=strategy, max_time=horizon)
    row = ms.record(index, entries[index], result)
    from omr import calibration as c
    row.update(actual_source_sha256=c.source_identity()["sha256"],
               environment=c.environment(), physical_sha256=entries[index]["physical_sha256"])
    if trace_dir:
        ms.save_trace(Path(trace_dir) / f"{index:03d}_{row['case']}.json.gz", log)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default=str(ms.DEFAULT_SUITE))
    p.add_argument("--config", default=str(ms.DEFAULT_CONFIG))
    p.add_argument("--strategy", default="omr")
    p.add_argument("--missions", default="all", help="Indices such as 0-9,15 (default all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="results/benchmark")
    p.add_argument("--resume", action="store_true", help="Continue an existing --out folder")
    p.add_argument("--traces", action="store_true", help="Also save a gzip trace per mission")
    p.add_argument("--reference", default=str(ms.DEFAULT_REFERENCE) if ms.DEFAULT_REFERENCE.is_file() else "none",
                   help="Recorded outcomes for case-by-case comparison; 'none' to skip")
    p.add_argument("--horizon", type=float, default=ms.HORIZON_S)
    a = p.parse_args(argv)
    if not math.isfinite(a.horizon) or a.horizon <= 0:
        p.error("Horizon must be finite and positive")

    entries = ms.load_suite(a.suite)
    wanted = ms.select(a.missions, len(entries))
    out = destination(a.out, resume=a.resume)
    episodes = out / "episodes.jsonl"
    run_path = out / "run.json"
    from omr import calibration as c
    spec = dict(source=c.source_identity(), environment=c.environment(), suite=a.suite, config=a.config, strategy=a.strategy, missions=a.missions,
                indices=wanted, horizon_s=a.horizon, suite_cases=entries,
                resolved_config=ms.load_config(a.config))
    if a.resume:
        if not run_path.exists():
            raise ValueError("Resume requires run.json from the original benchmark")
        previous = ms.read_json(run_path)
        for field in ("strategy", "indices", "horizon_s", "suite_cases", "resolved_config"):
            if previous.get(field) != spec[field]:
                raise ValueError(f"Resume task changed ({field}); choose a new output directory")
    else:
        run_path.write_text(json.dumps(spec, indent=2) + "\n")
    existing = []
    if episodes.exists():
        # Preserve any interrupted final write before reading complete records.
        with record_stream(episodes):
            pass
        for line in episodes.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))
    done = ms.validate_records(existing, entries, wanted, require_complete=False)
    todo = [i for i in wanted if i not in done]
    n = cap_workers(a.workers, len(todo))
    trace_dir = None
    if a.traces:
        trace_dir = out / "traces"
        trace_dir.mkdir(exist_ok=True)
    print(f"Output {out.resolve()}  missions={len(wanted)} pending={len(todo)} workers={n}", file=sys.stderr)
    rows = dict(done)
    errors = []
    if todo:
        with native_logs(out), record_stream(episodes) as stream, \
                BatchProgress("Benchmark", len(wanted), done=len(wanted) - len(todo), workers=n) as bar, \
                ProcessPoolExecutor(max_workers=n, max_tasks_per_child=1) as pool:
            futures = {pool.submit(_job, i, a.suite, a.config, a.strategy, trace_dir, a.horizon): i for i in todo}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    bar.update(f"mission {futures[future]} error: {exc}", "error")
                    errors.append(dict(index=futures[future], error=str(exc)))
                    continue
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows[row["index"]] = row
                bar.update(f"{row['case']} {'GOAL' if row['goal'] else row['failure']}",
                           "goal" if row["goal"] else "failure")
    chosen = [rows[i] for i in wanted if i in rows]
    summary = ms.summarize(chosen)
    missing = sorted(set(wanted) - rows.keys())
    report = dict(summary=summary, expected=len(wanted), missing_indices=missing,
                  software_errors=errors, complete=not missing,
                  full_suite_complete=not missing and len(wanted) == len(entries),
                  execution_sources=sorted({r.get("actual_source_sha256", "unrecorded") for r in chosen}),
                  provenance_note="Historical resumed rows retain unrecorded provenance; current source edits are recorded, never authorization-gated.")
    if a.reference.lower() != "none" and not missing:
        report["comparison"] = ms.compare(chosen, a.reference, suite_path=a.suite, expected_indices=wanted)
    elif missing:
        report["comparison_error"] = "Incomplete mission evidence cannot establish preservation"
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    s = summary
    print(f"Goals {s['goals']}/{s['missions']}  safe goals {s['safe_goals']}  "
          f"violation missions {s['violation_missions']}  failures {s['failures']}")
    if "comparison" in report:
        c = report["comparison"]
        print(f"Versus recorded: identical outcome {c['identical_outcome']}/{c['compared']}  "
              f"identical time {c['identical_time']}  lost {c['lost_safe']}  gained {c['gained_safe']}  "
              f"added violations {c['added_violations']}  "
              f"{'PASS' if c['passed'] else 'PARTIAL' if c['reference_no_regression'] else 'CHECK'}")
    print(f"Saved {out / 'summary.json'}")
    if missing or errors:
        return 2
    return 0 if report.get("comparison", {}).get("reference_no_regression", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
