#!/usr/bin/env python3
"""Per-tick control latency on saved missions: medians, tails and >100 ms spikes.

Each control tick is budgeted at the 10 Hz control period (100 ms). The report
lists every tick over the threshold with the components that owned its time.
The simulator advances synchronously: an overrun is host computation above
the period budget, not evidence of a dropped physical control update.
Use --workers 1 for clean timing; parallel workers share CPU and inflate tails.

Examples:
  .venv/bin/python scripts/profile_ticks.py --missions 0-9
  .venv/bin/python scripts/profile_ticks.py --missions all --workers 4 --set goal_region_search=per_endpoint
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import missions as ms
from omr.instrumentation import Recorder, recording
from omr.progress import BatchProgress
from omr.runtime import destination, native_logs, workers as cap_workers


def parse_set(items):
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def _quantile(values, f):
    a = sorted(values)
    return a[min(len(a) - 1, max(0, int(round(f * (len(a) - 1)))))] if a else None


def _job(index, suite, config, overrides, threshold_ms):
    from omr.parameters import resolve
    entries = ms.load_suite(suite)
    cfg = resolve({**ms.read_json(config), **overrides})
    rec = Recorder("ticks")
    with recording(rec):
        result, _ = ms.run_saved(entries[index], cfg)
    walls = [t["wall_ms"] for t in rec.ticks]
    spikes = []
    for t in rec.ticks:
        if t["wall_ms"] > threshold_ms:
            top = sorted(t["exclusive_ms"].items(), key=lambda kv: -kv[1])[:4]
            spikes.append(dict(tick=t["tick"], simulation_s=round(t["simulation_s"], 2), wall_ms=round(t["wall_ms"], 2),
                               top=[[k, round(v, 2)] for k, v in top],
                               calls={k: v for k, v in t["calls"].items() if "plan" in k},
                               counters=t.get("counters", {}), searches=t.get("searches", [])))
    row = ms.record(index, entries[index], result)
    row.update(ticks=len(walls), median_ms=_quantile(walls, .5), p95_ms=_quantile(walls, .95),
               p99_ms=_quantile(walls, .99), max_ms=max(walls) if walls else None,
               over_threshold=len(spikes), spikes=spikes, operation_counts=dict(rec.counters))
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--missions", default="0-9")
    p.add_argument("--suite", default=str(ms.DEFAULT_SUITE))
    p.add_argument("--config", default=str(ms.DEFAULT_CONFIG))
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="Override one config value (repeatable)")
    p.add_argument("--threshold-ms", type=float, default=100.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/ticks")
    a = p.parse_args(argv)
    overrides = parse_set(a.set)
    entries = ms.load_suite(a.suite)
    chosen = ms.select(a.missions, len(entries))
    out = destination(a.out)
    n = cap_workers(a.workers, len(chosen))
    if n > 1:
        print("Note: parallel workers share CPU; use --workers 1 for clean tail latency.", file=sys.stderr)
    rows = []
    with native_logs(out), BatchProgress("Ticks", len(chosen), workers=n) as bar, \
            ProcessPoolExecutor(max_workers=n, max_tasks_per_child=1) as pool:
        futures = [pool.submit(_job, i, a.suite, a.config, overrides, a.threshold_ms) for i in chosen]
        for f in as_completed(futures):
            row = f.result()
            rows.append(row)
            bar.update(f"{row['case']} max={row['max_ms']:.0f} ms spikes={row['over_threshold']}",
                       "goal" if row["goal"] else "failure")
    rows.sort(key=lambda r: r["index"])
    all_ticks = sum(r["ticks"] for r in rows)
    spikes = sum(r["over_threshold"] for r in rows)
    report = dict(schema=2, overrides=overrides, workers=n, threshold_ms=a.threshold_ms, missions=len(rows), ticks=all_ticks,
                  timing_model="synchronous fixed-step simulation; host period-budget overruns",
                  search_note="All direct and shared-endpoint backend calls are counted. Different starts or avoid masks may share base grid work, not necessarily a route search.",
                  ticks_over_threshold=spikes, missions_with_spikes=sum(r["over_threshold"] > 0 for r in rows),
                  worst_tick_ms=max((r["max_ms"] or 0) for r in rows) if rows else None,
                  median_of_mission_medians_ms=_quantile([r["median_ms"] for r in rows], .5),
                  goals=sum(r["goal"] for r in rows), missions_detail=rows)
    (out / "ticks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{spikes} of {all_ticks} ticks over {a.threshold_ms:.0f} ms in {report['missions_with_spikes']} missions; "
          f"worst {report['worst_tick_ms']:.1f} ms; goals {report['goals']}/{len(rows)}")
    print(f"Saved {out / 'ticks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
