#!/usr/bin/env python3
"""Run saved missions with the repaired default profile and save result + trace.

Examples:
  .venv/bin/python scripts/run_mission.py --list
  .venv/bin/python scripts/run_mission.py --mission 0
  .venv/bin/python scripts/run_mission.py --mission 3,17,42 --workers 3 --out results/picked
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import missions as ms
from omr.progress import BatchProgress, TerminalProgress
from omr.runtime import destination, native_logs, workers as cap_workers


def _one(index, suite, config, strategy, out, live):
    entries = ms.load_suite(suite)
    cfg = ms.load_config(config)
    entry = entries[index]
    progress = TerminalProgress(f"mission {index}") if live else None
    result, log = ms.run_saved(entry, cfg, strategy=strategy, progress_cb=progress)
    folder = Path(out) / f"{index:03d}_{ms.case_name(entry['case'])}"
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(configuration=Path(config).stem if config else "repaired_default", strategy=strategy, case=entry["case"], cfg=cfg,
                   physical_sha256=entry["physical_sha256"], result=result)
    (folder / "result.json").write_text(json.dumps(ms.clean(payload), indent=2) + "\n")
    ms.save_trace(folder / "trace.json.gz", log)
    return ms.record(index, entry, result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mission", default="0", help="Index or list such as 0, 3,17 or 10-14")
    p.add_argument("--list", action="store_true", help="List saved missions without running physics")
    p.add_argument("--suite", default=str(ms.DEFAULT_SUITE))
    p.add_argument("--config", default=str(ms.DEFAULT_CONFIG))
    p.add_argument("--strategy", default="omr")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/missions")
    a = p.parse_args(argv)
    entries = ms.load_suite(a.suite)
    if a.list:
        for i, e in enumerate(entries):
            print(i, ms.case_name(e["case"]))
        return 0
    chosen = ms.select(a.mission, len(entries))
    out = destination(a.out)
    n = cap_workers(a.workers, len(chosen))
    rows = []
    with native_logs(out):
        if len(chosen) == 1:
            rows.append(_one(chosen[0], a.suite, a.config, a.strategy, out, True))
        else:
            with BatchProgress("Missions", len(chosen), workers=n) as bar, \
                    ProcessPoolExecutor(max_workers=n, max_tasks_per_child=1) as pool:
                futures = [pool.submit(_one, i, a.suite, a.config, a.strategy, out, False) for i in chosen]
                for f in as_completed(futures):
                    row = f.result()
                    rows.append(row)
                    bar.update(row["case"], "goal" if row["goal"] else "failure")
    for r in sorted(rows, key=lambda r: r["index"]):
        print(f"{r['index']:3d} {r['case']}: {'GOAL' if r['goal'] else 'FAIL ' + str(r['failure'])} "
              f"t={r['time']:.1f}s violations={r['violations']} fallbacks={r['goal_region_fallbacks']} "
              f"hold_retries={r['hold_retries']}")
    print(f"Saved {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
