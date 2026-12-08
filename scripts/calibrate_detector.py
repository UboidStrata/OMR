#!/usr/bin/env python
"""Set detector thresholds from a false-alarm budget by offline replay of action logs.

Input
    Schema v1 action logs (docs/specs/actionlog_schema_v1.md), one JSONL file per
    episode. From every lvl "T" monitor record the script rebuilds the residual
    streams z_slip, z_att and z_map. z_map is used only on ticks where it is not
    null. Evaluator onset comes from the first step record with d.eval.soft above
    --onset-soft (0.2), at the post-physics time d.t_post.

Replay
    Three detector families run offline on every channel:
      cusum      S = max(0, S + k (z - k/2)), alarm when S > h
      ewma       E = lam z + (1 - lam) E, alarm when E > L (limit on the EWMA statistic)
      threshold  alarm when z > c
    A false alarm is a crossing event. CUSUM and EWMA restart at zero after each
    crossing. The instantaneous detector has no memory, so a new event needs z to
    fall back to c or below first. Scores also restart at every commit and decide
    record, as the real monitor does. Counted time is eligible nominal driving:
    armed monitor ticks, without the arming window (1 s) after each commitment.

Selection
    Nominal logs (by --nominal-glob or by scenario name, default open) give false
    alarms per hour over a grid of thresholds. For each family and channel the
    script picks the smallest threshold whose rate stays within that channel's share
    of --far-budget (10 per hour in total by default, the CUSP setting), so every
    family runs at a matched false-alarm rate. Hazard logs then give the detection
    delay from evaluator onset to the first alarm at those matched thresholds, per
    channel and for all channels together.

Validity
    Open-loop replay is only valid for streams recorded with alarms disabled (for
    example cfg {"h": 1e9, "h_map": 1e9}), or for the part of a closed-loop run
    through the pre-action sample at the first intervention. Closed-loop streams
    are cut at accepted alarms, decisions, post-initial commitments or mobility
    warnings. Candidate thresholds are offline comparators, not policy swaps.

Residual spread (Stage 1)
    residual_scales.csv reports, per channel and over the eligible nominal samples,
    the mean, the median, the robust standard deviation (1.4826 x MAD) and the
    lag-1 autocorrelation of z. A robust spread near 1 means the residual scale is
    right. For slip and attitude the file also suggests a scale (current scale x
    robust spread). The scales are not exposed through cfg, so using a new one
    needs a code change first.

Outputs (in --out)
    far_grid.csv, matched_thresholds.csv, delays.csv, summary.csv,
    residual_scales.csv, calibration_summary.json, VALIDITY.txt and far_vs_delay.png.

Example (Windows, from the project root)
    python scripts\\calibrate_detector.py --logs "results\\calib\\*.actionlog.jsonl" --far-budget 10 --jobs 8 --out results\\calib_out
    python scripts\\calibrate_detector.py --synthetic-demo --out results\\calib_demo
"""

import argparse
import csv
import glob
import json
import math
import multiprocessing
import os
import random
import sys
import time
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is part of the OMR environment
    np = None

CHANNELS = ("slip", "att", "map")
FAMILIES = ("cusum", "ewma", "threshold")
DEFAULT_HAZARD = ("feshfesh", "soft_field", "mixed", "lee_dune", "dead_end")
VALIDITY_NOTE = (
    "Open-loop replay is only valid for residual streams recorded with alarms disabled "
    "(native monitor_actions_enabled=false and mobility_guard=false), or only through "
    "the pre-action sample at the first intervention. Accepted alarms, decisions, new "
    "commitments and mobility warnings cut the stream. Later residuals cannot show "
    "what another detector would have seen. Short nominal exposure, an unmatched grid "
    "or mock data cannot produce an applicable suggested_cfg. EWMA and instantaneous "
    "comparisons are offline replay only.")

# Colors from the dataviz reference palette (categorical slots 1 to 3, light surface).
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
FAMILY_STYLE = {"cusum": ("#2a78d6", "o", "CUSUM"), "ewma": ("#eb6834", "s", "EWMA"),
                "threshold": ("#1baf7a", "^", "Instantaneous")}


# ---------------------------------------------------------------------------
# Reading logs
# ---------------------------------------------------------------------------

def _num(x):
    """Float from a schema value. The strings "nan", "inf" and "-inf" are allowed."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.strip())
        except ValueError:
            return None
    return None


def _finite(x):
    return x is not None and not math.isnan(x) and not math.isinf(x)


def read_log(path, onset_soft=0.2, truncate=True, arming=1.0):
    """Parse one action log into residual samples and episode facts.

    Returns a dict with meta data and "samples", a list of (t, segment, z_slip,
    z_att, z_map). Only eligible ticks are kept: armed, outside the arming window
    after the latest commitment and, when truncate is on, before the first accepted
    alarm. Unknown events and payload keys are ignored (schema rule 5).
    """
    out = OrderedDict([("file", path), ("scenario", None), ("seed", None), ("strategy", None),
                       ("source", None), ("code_sha256",None), ("cfg", {}), ("onset_t", None), ("cut_t", None), ("unsafe_t",None),
                       ("n_bad_lines", 0), ("n_monitor", 0), ("n_unarmed", 0), ("n_arming_window", 0),
                       ("n_after_cut", 0),("software_error",False),("run_end_seen",False)])
    samples, tick_times = [], []
    seg, last_commit = 0, None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                out["n_bad_lines"] += 1
                continue
            ev, d, t = rec.get("ev"), rec.get("d") or {}, _num(rec.get("t"))
            if ev == "run_start":
                for key in ("scenario", "seed", "strategy", "source","code_sha256"):
                    out[key] = d.get(key)
                out["cfg"] = d.get("cfg") or {}
            elif ev == "run_end":
                out["run_end_seen"]=True
                out["software_error"]=bool(d.get("software_error"))
            elif ev == "commit":
                if last_commit is not None and out["cut_t"] is None:out["cut_t"]=t
                seg += 1
                last_commit = t
            elif ev == "decide":
                if out["cut_t"] is None:out["cut_t"]=t
                seg += 1  # every decision resets the accumulators
            elif isinstance(ev,str) and ev.startswith("mobility_") and out["cut_t"] is None:
                out["cut_t"]=t
            elif ev == "alarm_gate" and d.get("accepted") is True and out["cut_t"] is None:
                out["cut_t"] = t
            elif ev == "step":
                ev_d = d.get("eval") or {}
                soft = _num(ev_d.get("soft"))
                if out["unsafe_t"] is None and (ev_d.get("hazard") or ev_d.get("lethal") or (soft is not None and soft>onset_soft)):
                    t_post=_num(d.get("t_post"))
                    out["unsafe_t"]=t_post if t_post is not None else t
                if out["onset_t"] is None and soft is not None and soft > onset_soft:
                    t_post = _num(d.get("t_post"))
                    out["onset_t"] = t_post if t_post is not None else (None if t is None else t + 0.1)
            elif ev == "monitor" and rec.get("lvl", "T") == "T":
                out["n_monitor"] += 1
                if t is not None:
                    tick_times.append(t)
                if truncate and out["cut_t"] is not None:
                    out["n_after_cut"] += 1
                    continue
                if not d.get("armed"):
                    out["n_unarmed"] += 1
                    continue
                if last_commit is not None and t is not None and t - last_commit < arming:
                    out["n_arming_window"] += 1
                    continue
                updated=d.get("updated")
                values=[_num(d.get("z_"+ch)) if updated is None or updated.get(ch,False) else None for ch in CHANNELS]
                if any(_finite(value) for value in values):samples.append((t, seg, *values))
    if truncate and out["cut_t"] is not None:
        samples=[sample for sample in samples if sample[0] <= out["cut_t"]]
        if out["onset_t"] is not None and out["onset_t"]>out["cut_t"]:
            out["onset_t"]=None
    diffs = sorted(b - a for a, b in zip(tick_times, tick_times[1:]) if b - a > 1e-9)
    out["dt"] = diffs[len(diffs) // 2] if diffs else 0.1
    out["eligible_s"] = len(samples) * out["dt"]
    out["n_samples"] = len(samples)
    cfg = out["cfg"]
    out["open_loop_declared"] = bool((cfg.get("monitor_actions_enabled") is False and not cfg.get("mobility_guard",False)) or (
        (_num(cfg.get("h")) or 0) >= 1e6 and (_num(cfg.get("h_map")) or 0) >= 1e6))
    out["samples"] = samples
    return out


def read_for_kind(path,kind,settings):
    log=read_log(path,settings["onset_soft"],settings["truncate"],settings["arming"])
    if kind=="nominal" and log["unsafe_t"] is not None:
        log["samples"]=[row for row in log["samples"] if row[0]<log["unsafe_t"]]
        log["n_samples"]=len(log["samples"])
        log["eligible_s"]=len(log["samples"])*log["dt"]
    return log


# ---------------------------------------------------------------------------
# Detector replay
# ---------------------------------------------------------------------------

def replay_channel(samples, ch, family, thresholds, k=1.0, lam=0.2, dead_time=0.0):
    """Alarm times for one channel and family, for many thresholds at once.

    Returns a list with one list of alarm times per threshold.
    """
    col = 2 + CHANNELS.index(ch)
    th = np.asarray(thresholds, dtype=float)
    n = len(th)
    stat = np.zeros(n)
    above = np.zeros(n, dtype=bool)
    blocked = np.full(n, -np.inf)
    alarms = [[] for _ in range(n)]
    prev = None
    for rec in samples:
        t, seg, x = rec[0], rec[1], rec[col]
        if seg != prev:
            stat[:] = 0.0
            above[:] = False
            prev = seg
        if not _finite(x):
            continue
        active = t > blocked
        if family == "cusum":
            stat = np.where(active, np.maximum(0.0, stat + k * (x - 0.5 * k)), stat)
            fire = active & (stat > th)
            stat[fire] = 0.0
        elif family == "ewma":
            stat = np.where(active, lam * x + (1.0 - lam) * stat, stat)
            fire = active & (stat > th)
            stat[fire] = 0.0
        else:
            exceed = x > th
            fire = active & exceed & ~above
            above = exceed
        if fire.any():
            for j in np.flatnonzero(fire):
                alarms[j].append(t)
            if dead_time > 0:
                blocked[fire] = t + dead_time + 1e-6
    return alarms


def replay_joint(samples, family, th_by_ch, k=1.0, lam=0.2, dead_time=0.0):
    """Alarm times of all channels together. Any crossing restarts every channel."""
    stat = {c: 0.0 for c in CHANNELS}
    above = {c: False for c in CHANNELS}
    blocked, prev, alarms = -float("inf"), None, []
    for rec in samples:
        t, seg = rec[0], rec[1]
        if seg != prev:
            stat = {c: 0.0 for c in CHANNELS}
            above = {c: False for c in CHANNELS}
            prev = seg
        active, fired = t > blocked, False
        for i, c in enumerate(CHANNELS):
            x, h = rec[2 + i], th_by_ch.get(c)
            if h is None or not _finite(x):
                continue
            if family == "cusum":
                if active:
                    stat[c] = max(0.0, stat[c] + k * (x - 0.5 * k))
                    fired = fired or stat[c] > h
            elif family == "ewma":
                if active:
                    stat[c] = lam * x + (1.0 - lam) * stat[c]
                    fired = fired or stat[c] > h
            else:
                exceed = x > h
                fired = fired or (active and exceed and not above[c])
                above[c] = exceed
        if fired:
            alarms.append(t)
            stat = {c: 0.0 for c in CHANNELS}
            if dead_time > 0:
                blocked = t + dead_time + 1e-6
    return alarms


def _first_after(times, t0):
    for t in times:
        if t >= t0:
            return t
    return None


def _phase1(job):
    """Worker: grid replay of one file. Must stay a top-level function (Windows spawn)."""
    path, kind, s = job
    log = read_for_kind(path,kind,s)
    res = OrderedDict((k, v) for k, v in log.items() if k != "samples")
    res["kind"] = kind
    res["grid"] = {}
    for fam in s["families"]:
        res["grid"][fam] = {}
        for ch in s["channels"]:
            alarms = replay_channel(log["samples"], ch, fam, s["grids"][fam], s["k"], s["lam"], s["dead_time"])
            entry = {"n_alarms": [len(a) for a in alarms]}
            if kind == "hazard" and log["onset_t"] is not None:
                entry["first_after"] = [_first_after(a, log["onset_t"]) for a in alarms]
                entry["n_before"] = [sum(1 for t in a if t < log["onset_t"]) for a in alarms]
            res["grid"][fam][ch] = entry
        res["n_ch_samples"] = {ch: sum(1 for r in log["samples"] if _finite(r[2 + CHANNELS.index(ch)]))
                               for ch in CHANNELS}
    if kind == "nominal":
        res["z_values"], res["lag_pairs"] = _residual_material(log["samples"], log["dt"])
    return res


def _residual_material(samples, dt):
    """Eligible z values per channel and lag-1 pair sums within segments (for Stage 1)."""
    values, pairs = {}, {}
    for i, ch in enumerate(CHANNELS):
        col = 2 + i
        pts = [(r[0], r[1], r[col]) for r in samples if _finite(r[col])]
        values[ch] = [x for _, _, x in pts]
        n = sx = sy = sxx = syy = sxy = 0.0
        gap = (2.5 if ch == "map" else 1.5) * dt  # map updates on every second tick
        for (t0, g0, x0), (t1, g1, x1) in zip(pts, pts[1:]):
            if g0 == g1 and t1 - t0 <= gap:
                n += 1
                sx, sy, sxx, syy, sxy = sx + x0, sy + x1, sxx + x0 * x0, syy + x1 * x1, sxy + x0 * x1
        pairs[ch] = (n, sx, sy, sxx, syy, sxy)
    return values, pairs


def residual_stats(nominal_results, channels):
    """Spread and autocorrelation of z on nominal runs, with a suggested scale."""
    current={}
    for channel,key,unit in (("slip","slip_sigma","slip ratio"),("att","att_sigma_deg","deg")):
        default=.15 if channel=="slip" else 6.0
        scales={r.get("cfg",{}).get(key,default) for r in nominal_results}
        if len(scales)==1:current[channel]=(next(iter(scales)),unit)
    rows = []
    for ch in channels:
        z = sorted(x for r in nominal_results for x in r.get("z_values", {}).get(ch, []))
        n = len(z)
        if n < 2:
            rows.append(OrderedDict([("channel", ch), ("n", n)]))
            continue
        mean = sum(z) / n
        med = _quantile(z, 0.5)
        sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (n - 1))
        rsd = 1.4826 * _quantile(sorted(abs(x - med) for x in z), 0.5)
        tot = [sum(r["lag_pairs"][ch][j] for r in nominal_results if "lag_pairs" in r) for j in range(6)]
        m, sx, sy, sxx, syy, sxy = tot
        lag1 = None
        if m > 2:
            cov = sxy / m - (sx / m) * (sy / m)
            vx, vy = sxx / m - (sx / m) ** 2, syy / m - (sy / m) ** 2
            lag1 = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else None
        cur, unit = current.get(ch, (None, ""))
        rows.append(OrderedDict([
            ("channel", ch), ("n", n), ("mean_z", mean), ("median_z", med), ("sd_z", sd), ("robust_sd_z", rsd),
            ("lag1_autocorr", lag1), ("current_scale", cur),
            ("suggested_scale", cur * rsd if cur is not None else None), ("scale_units", unit),
            ("note", "z_map has no single scale. Check the 1 s floor and the 3 m factor instead." if ch == "map" else
             "Source exposes slip_sigma/att_sigma_deg. Re-record after changing a scale; this spread is diagnostic, not an automatic fit.")]))
    return rows


def _phase2(job):
    """Worker: joint replay of one file at the matched thresholds."""
    path, kind, s, matched = job
    log = read_for_kind(path,kind,s)
    out = {"file": path, "kind": kind, "onset_t": log["onset_t"], "joint": {}}
    for fam in s["families"]:
        alarms = replay_joint(log["samples"], fam, matched[fam], s["k"], s["lam"], s["dead_time"])
        e = {"n_alarms": len(alarms)}
        if kind == "hazard" and log["onset_t"] is not None:
            e["first_after"] = _first_after(alarms, log["onset_t"])
            e["n_before"] = sum(1 for t in alarms if t < log["onset_t"])
        out["joint"][fam] = e
    return out


# ---------------------------------------------------------------------------
# Selection and summaries
# ---------------------------------------------------------------------------

def pick_threshold(grid, far, budget):
    """Smallest grid value whose rate, and the rate of every larger value, is within budget."""
    for j in range(len(grid)):
        if all(f <= budget + 1e-12 for f in far[j:]):
            return j
    return None


def siegmund_arl0(k, h):
    """In-control run length of S = max(0, S + k(z - k/2)), S > h, for iid N(0, 1) residuals.

    Siegmund's approximation on the tabular form with reference k/2 and threshold h/k.
    It is a reference value only, because OMR residuals are filtered and correlated.
    """
    d, b = -0.5 * k, h / k + 1.166
    return (math.exp(-2.0 * d * b) + 2.0 * d * b - 1.0) / (2.0 * d * d)


def _quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    pos = q * (len(xs) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _delay_stats(hazard, getter):
    """Detection statistics over hazard logs. getter(log) gives (first_alarm, n_before) or None."""
    delays, evaluable, before, cut_early = [], 0, 0, 0
    for log in hazard:
        onset = log.get("onset_t")
        if onset is None:
            continue
        if log.get("cut_t") is not None and log["cut_t"] < onset:
            cut_early += 1
            continue
        evaluable += 1
        first, n_before = getter(log)
        before += 1 if n_before else 0
        if first is not None:
            delays.append(first - onset)
    return OrderedDict([
        ("n_hazard_evaluable", evaluable), ("n_cut_before_onset", cut_early),
        ("n_detected", len(delays)),
        ("detection_rate", (len(delays) / evaluable) if evaluable else None),
        ("median_delay_s", _quantile(delays, 0.5)), ("p90_delay_s", _quantile(delays, 0.9)),
        ("mean_delay_s", (sum(delays) / len(delays)) if delays else None),
        ("n_alarm_before_onset", before)])


def parse_grid(text, default):
    """"lo:hi:n" gives n geometric steps, "a,b,c" gives a list."""
    if not text:
        text = default
    if ":" in text:
        lo, hi, n = text.split(":")
        lo, hi, n = float(lo), float(hi), int(n)
        return [round(lo * (hi / lo) ** (i / (n - 1.0)), 6) for i in range(n)] if n > 1 else [lo]
    return sorted(float(x) for x in text.split(",") if x.strip())


def parse_split(text, channels):
    """Share of the total budget per channel. "equal" or "slip=0.5,att=0.25,map=0.25"."""
    if not text or text == "equal":
        return {c: 1.0 / len(channels) for c in channels}
    parts = dict(p.split("=") for p in text.split(","))
    w = {c: float(parts.get(c, 0.0)) for c in channels}
    total = sum(w.values())
    if total <= 0:
        raise SystemExit("--far-split needs positive shares")
    return {c: v / total for c, v in w.items()}


def expand(patterns):
    out = []
    for p in patterns or []:
        hits = glob.glob(p)
        out.extend(sorted(hits) if hits else ([p] if os.path.isfile(p) else []))
    seen, uniq = set(), []
    for p in out:
        a = os.path.abspath(p)
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq


def _scenario_of(path):
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("ev") == "run_start":
                    return (rec.get("d") or {}).get("scenario")
                break
    except Exception:
        return None
    return None


def classify(args):
    """(nominal files, hazard files, ignored files)."""
    nominal, hazard, ignored = expand(args.nominal_glob), expand(args.hazard_glob), []
    nom_s = set(x.strip() for x in args.nominal_scenarios.split(",") if x.strip())
    haz_s = set(x.strip() for x in args.hazard_scenarios.split(",") if x.strip())
    for path in expand(args.logs):
        if path in nominal or path in hazard:
            continue
        sc = _scenario_of(path)
        if not args.nominal_glob and sc in nom_s:
            nominal.append(path)
        elif not args.hazard_glob and sc in haz_s:
            hazard.append(path)
        else:
            ignored.append(path)
    return nominal, hazard, ignored


def _map(fn, jobs, n_jobs):
    if n_jobs <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")  # same behavior on Windows and Linux
    with ctx.Pool(min(n_jobs, len(jobs))) as pool:
        return pool.map(fn, jobs, chunksize=1)


def calibrate(nominal, hazard, settings, jobs=1):
    """Run both phases and return a results dict (also used by the tests)."""
    s = settings
    p1 = _map(_phase1, [(f, "nominal", s) for f in nominal] + [(f, "hazard", s) for f in hazard], jobs)
    nom = [r for r in p1 if r["kind"] == "nominal"]
    haz = [r for r in p1 if r["kind"] == "hazard"]
    scale_rows = residual_stats(nom, s["channels"])
    for r in nom:  # the raw values are no longer needed
        r.pop("z_values", None)
    hours = sum(r["eligible_s"] for r in nom) / 3600.0
    warnings = []
    if hours <= 0:
        raise SystemExit("no eligible nominal driving time found. Check the nominal logs and the armed flag.")
    budget_ch = {c: s["far_budget"] * s["split"][c] for c in s["channels"]}
    if hours * min(budget_ch.values()) < 3.0:
        warnings.append("Only %.2f h of eligible nominal driving. A per-channel budget of %.2f per hour "
                        "expects fewer than 3 alarms in that time, so the matched thresholds are poorly "
                        "resolved. Log more nominal runs." % (hours, min(budget_ch.values())))
    for r in p1:
        if r["cut_t"] is not None and r["kind"] == "nominal":
            warnings.append("%s had an accepted alarm at t=%.1f s and was cut there." % (os.path.basename(r["file"]), r["cut_t"]))
    grid_rows, matched, matched_rows = [], {}, []
    fully_matched=True
    for fam in s["families"]:
        matched[fam] = {}
        for ch in s["channels"]:
            grid = s["grids"][fam]
            counts = [sum(r["grid"][fam][ch]["n_alarms"][j] for r in nom) for j in range(len(grid))]
            far = [c / hours for c in counts]
            j = pick_threshold(grid, far, budget_ch[ch])
            for jj, th in enumerate(grid):
                st = _delay_stats(haz, lambda log, jj=jj: (log["grid"][fam][ch]["first_after"][jj],
                                                            log["grid"][fam][ch]["n_before"][jj]))
                row = OrderedDict([("family", fam), ("channel", ch), ("threshold", th),
                                   ("n_false_alarms", counts[jj]), ("eligible_hours", round(hours, 4)),
                                   ("far_per_h", far[jj]), ("is_matched", jj == j)])
                row.update(st)
                grid_rows.append(row)
            if j is None:
                fully_matched=False
                warnings.append("%s %s: no threshold on the grid meets %.3g per hour. The largest value was used." % (
                    fam, ch, budget_ch[ch]))
                j = len(grid) - 1
            matched[fam][ch] = grid[j]
            n_ch = sum(r["n_ch_samples"][ch] for r in nom)
            rate = n_ch / (hours * 3600.0)
            iid = (rate * 3600.0 / siegmund_arl0(s["k"], grid[j])) if fam == "cusum" else None
            matched_rows.append(OrderedDict([
                ("family", fam), ("channel", ch), ("budget_per_h", budget_ch[ch]), ("threshold", grid[j]),
                ("far_per_h_nominal", far[j]), ("n_false_alarms", counts[j]),
                ("matched_within_budget",far[j]<=budget_ch[ch]),
                ("param", "k=%g" % s["k"] if fam == "cusum" else ("lambda=%g" % s["lam"] if fam == "ewma" else "")),
                ("samples_per_s", round(rate, 3)), ("iid_far_per_h_reference", iid)]))
    p2 = _map(_phase2, [(f, "nominal", s, matched) for f in nominal] + [(f, "hazard", s, matched) for f in hazard], jobs)
    by_file = {r["file"]: r for r in p1}
    delay_rows, summary_rows = [], []
    for fam in s["families"]:
        joint_nom = sum(r["joint"][fam]["n_alarms"] for r in p2 if r["kind"] == "nominal")
        haz_joint = []
        for r in p2:
            if r["kind"] != "hazard":
                continue
            log = dict(by_file[r["file"]])
            log["joint"] = r["joint"][fam]
            haz_joint.append(log)
        st = _delay_stats(haz_joint, lambda log: (log["joint"].get("first_after"), log["joint"].get("n_before")))
        row = OrderedDict([("family", fam), ("channel", "any"), ("budget_per_h", s["far_budget"]),
                           ("far_per_h_nominal", joint_nom / hours)])
        row.update(st)
        summary_rows.append(row)
        for ch in s["channels"]:
            j = s["grids"][fam].index(matched[fam][ch])
            st = _delay_stats(haz, lambda log, j=j, ch=ch: (log["grid"][fam][ch]["first_after"][j],
                                                            log["grid"][fam][ch]["n_before"][j]))
            row = OrderedDict([("family", fam), ("channel", ch), ("budget_per_h", budget_ch[ch]),
                               ("far_per_h_nominal", sum(r["grid"][fam][ch]["n_alarms"][j] for r in nom) / hours)])
            row.update(st)
            summary_rows.append(row)
        for log in haz_joint:
            onset = log["onset_t"]
            for ch in ("any",) + tuple(s["channels"]):
                if ch == "any":
                    first, nb = log["joint"].get("first_after"), log["joint"].get("n_before")
                elif onset is not None:
                    j = s["grids"][fam].index(matched[fam][ch])
                    first, nb = log["grid"][fam][ch]["first_after"][j], log["grid"][fam][ch]["n_before"][j]
                else:
                    first, nb = None, None
                delay_rows.append(OrderedDict([
                    ("file", os.path.basename(log["file"])), ("scenario", log["scenario"]), ("seed", log["seed"]),
                    ("family", fam), ("channel", ch), ("onset_t", onset), ("cut_t", log["cut_t"]),
                    ("first_alarm_t", first), ("delay_s", (first - onset) if (first is not None and onset is not None) else None),
                    ("detected", first is not None), ("alarms_before_onset", nb)]))
    suggested = None
    if "cusum" in matched:
        m = matched["cusum"]
        suggested = OrderedDict([("k", s["k"])])
        for ch in ("slip","att"):
            if ch in m:suggested["h_"+ch]=m[ch]
        if "map" in m:
            suggested["h_map"] = m["map"]
    # This zero-event exposure reference assumes a stationary Poisson event
    # model. Correlation can invalidate it; it is a minimum planning check,
    # not a reliability certificate. Do not export a knob from a tiny log.
    required_hours=-math.log(.05)/min(budget_ch.values())
    from omr.calibration import source_identity
    current_source=source_identity()["sha256"]
    native=all(r.get("source")=="omr" and r.get("code_sha256")==current_source
               and r.get("run_end_seen") and not r.get("software_error") and not r.get("n_bad_lines") for r in p1)
    observed_channels=all(sum(r["n_ch_samples"][ch] for r in nom)>0 for ch in s["channels"])
    eligible=bool(native and s["truncate"] and fully_matched and observed_channels and hours>=required_hours)
    if not eligible:
        suggested=None
        warnings.append("No applicable suggested_cfg: require current-source native logs, truncation, observed channels, a fully matched grid and at least %.3f nominal hours (zero-event Poisson exposure reference; not a guarantee)."%required_hours)
    return OrderedDict([("hours", hours), ("n_nominal", len(nom)), ("n_hazard", len(haz)),
                        ("budget_per_channel", budget_ch), ("matched", matched), ("grid_rows", grid_rows),
                        ("matched_rows", matched_rows), ("summary_rows", summary_rows), ("delay_rows", delay_rows),
                        ("warnings", warnings), ("suggested_cfg", suggested), ("scale_rows", scale_rows),
                        ("nominal_exposure_reference_hours",required_hours),("configuration_suggestion_eligible",eligible),
                        ("files", [OrderedDict((k, r[k]) for k in ("file", "kind", "scenario", "seed", "strategy",
                                                                      "source", "eligible_s", "n_samples", "onset_t",
                                                                      "cut_t", "open_loop_declared", "n_bad_lines"))
                                   for r in p1])])


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot(results, settings, path):
    """False-alarm rate against median delay, one panel per channel."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib is not installed, so no plot was written"
    chans = list(settings["channels"])
    fig, axes = plt.subplots(1, len(chans), figsize=(4.2 * len(chans), 3.8), dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    names = {"slip": "Slip channel", "att": "Attitude channel", "map": "Map channel"}
    # Rates of zero cannot sit on a log axis. They are shown at the resolution floor,
    # half an alarm over the observed hours, with a hollow marker for a matched point.
    floor = 0.5 / max(results["hours"], 1e-9)
    xmax = max([r["far_per_h"] for r in results["grid_rows"]] + [10.0 * floor])
    for ax, ch in zip(axes[0], chans):
        ax.set_facecolor(SURFACE)
        drawn = 0
        for fam in settings["families"]:
            color, marker, label = FAMILY_STYLE[fam]
            # A median delay means something only when at least half the hazard runs are detected.
            rows = [r for r in results["grid_rows"] if r["family"] == fam and r["channel"] == ch
                    and r["median_delay_s"] is not None and (r["detection_rate"] or 0) >= 0.5]
            # Register every family so the shared legend lists all of them.
            ax.plot([], [], color=color, lw=1.5, marker=marker, ms=6, label=label)
            measured = sorted((r for r in rows if r["far_per_h"] > 0), key=lambda r: r["far_per_h"])
            if measured:
                drawn += 1
                ax.plot([r["far_per_h"] for r in measured], [r["median_delay_s"] for r in measured], color=color,
                        lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=2)
            m = [r for r in rows if r["is_matched"]]
            if m:
                drawn += 1
                x = m[0]["far_per_h"] if m[0]["far_per_h"] > 0 else floor
                ax.plot([x], [m[0]["median_delay_s"]], marker=marker, ms=8, ls="none", zorder=3,
                        color=color if m[0]["far_per_h"] > 0 else SURFACE, mec=color if m[0]["far_per_h"] <= 0 else SURFACE,
                        mew=1.5)
        if not drawn:
            ax.text(0.5, 0.5, "No threshold detects half\nof the hazard runs", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color=INK2)
        ax.axvline(results["budget_per_channel"][ch], color=INK2, lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.7, xmax * 1.5)
        ax.set_ylim(bottom=0.0)
        ax.set_title(names.get(ch, ch), fontsize=10, color=INK, loc="left")
        ax.set_xlabel("False alarms per hour of nominal driving", fontsize=8, color=INK2)
        ax.set_ylabel("Median detection delay (s)", fontsize=8, color=INK2)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", ncol=len(handles), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return ""


def write_outputs(results, settings, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "far_grid.csv"), results["grid_rows"])
    _write_csv(os.path.join(out_dir, "matched_thresholds.csv"), results["matched_rows"])
    _write_csv(os.path.join(out_dir, "delays.csv"), results["delay_rows"])
    _write_csv(os.path.join(out_dir, "summary.csv"), results["summary_rows"])
    _write_csv(os.path.join(out_dir, "residual_scales.csv"), results["scale_rows"])
    with open(os.path.join(out_dir, "VALIDITY.txt"), "w", encoding="utf-8") as fh:
        fh.write(VALIDITY_NOTE + "\n")
    doc = OrderedDict([("validity", VALIDITY_NOTE), ("settings", {k: v for k, v in settings.items() if k != "grids"}),
                       ("grids", settings["grids"])])
    for key in ("hours", "n_nominal", "n_hazard", "budget_per_channel", "matched", "suggested_cfg",
                "scale_rows", "warnings", "files","nominal_exposure_reference_hours","configuration_suggestion_eligible"):
        doc[key] = results[key]
    doc["suggested_cfg_note"] = ("The native source exposes h_slip, h_att and h_map separately. A non-null suggestion still needs independently declared validation data and closed-loop tests. Correlation and selection uncertainty remain.")
    with open(os.path.join(out_dir, "calibration_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    note = ""
    if not settings.get("no_plot"):
        note = plot(results, settings, os.path.join(out_dir, "far_vs_delay.png"))
    return note


def print_report(results, settings):
    print("")
    print("VALIDITY: " + VALIDITY_NOTE)
    print("")
    print("Nominal logs %d, hazard logs %d, eligible nominal driving %.2f h" % (
        results["n_nominal"], results["n_hazard"], results["hours"]))
    print("")
    print("Residual spread on nominal runs (robust sd near 1 means the scale fits)")
    print("%-5s %8s %8s %10s %8s %14s" % ("chan", "n", "median", "robust sd", "lag-1", "suggested"))
    for r in results["scale_rows"]:
        if r.get("robust_sd_z") is None:
            print("%-5s %8d" % (r["channel"], r["n"]))
            continue
        sug = "" if r["suggested_scale"] is None else "%.4g %s" % (r["suggested_scale"], r["scale_units"])
        lag = "" if r["lag1_autocorr"] is None else "%.2f" % r["lag1_autocorr"]
        print("%-5s %8d %8.3f %10.3f %8s %14s" % (r["channel"], r["n"], r["median_z"], r["robust_sd_z"], lag, sug))
    print("Budget %.3g false alarms per hour in total, per channel %s" % (
        settings["far_budget"], ", ".join("%s %.3g" % kv for kv in results["budget_per_channel"].items())))
    print("")
    print("%-10s %-5s %10s %10s %9s %9s %9s" % ("family", "chan", "threshold", "FA per h", "detected", "median", "p90"))
    for r in results["summary_rows"]:
        th = "" if r["channel"] == "any" else "%g" % results["matched"][r["family"]][r["channel"]]
        det = "" if r["detection_rate"] is None else "%.0f%%" % (100 * r["detection_rate"])
        med = "" if r["median_delay_s"] is None else "%.2f s" % r["median_delay_s"]
        p90 = "" if r["p90_delay_s"] is None else "%.2f s" % r["p90_delay_s"]
        print("%-10s %-5s %10s %10.3g %9s %9s %9s" % (r["family"], r["channel"], th, r["far_per_h_nominal"], det, med, p90))
    if results["suggested_cfg"]:
        print("")
        print("Suggested native CUSUM cfg: %s" % json.dumps(results["suggested_cfg"]))
    for w in results["warnings"]:
        print("WARNING: " + w)


# ---------------------------------------------------------------------------
# Synthetic logs (demo and tests)
# ---------------------------------------------------------------------------

class _Writer(object):
    """Minimal schema v1 writer so the demo and the tests do not depend on omr.actionlog."""

    def __init__(self, path, run):
        self.fh = open(path, "w", encoding="utf-8", newline="\n")
        self.seq, self.run = 0, run

    def rec(self, ev, comp, lvl, t, k, phase, d):
        line = {"v": 1, "seq": self.seq, "run": self.run, "t": t, "k": k, "wall_ms": float(self.seq),
                "phase": phase, "comp": comp, "ev": ev, "lvl": lvl, "d": d}
        self.fh.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.seq += 1

    def close(self):
        self.fh.close()


def write_synthetic_log(path, scenario, seed, duration_s=160.0, hazard=False, onset_t=None, shift=2.5,
                        rho=0.0, accepted_alarm_t=None, with_steps=True):
    """One synthetic episode with N(0, 1) residuals, AR(1) correlation rho, and a shift after onset."""
    rng = random.Random("%s-%s" % (scenario, seed))
    w = _Writer(path, "%08x" % (abs(hash((scenario, seed))) % (1 << 32)))
    w.rec("run_start", "runner", "E", 0.0, None, "init",
          {"scenario": scenario, "seed": seed, "strategy": "omr", "cfg": {"h": 1e9, "h_map": 1e9},
           "cfg_hash": None, "profile": "synthetic", "profile_hash": None, "source": "mock",
           "code_sha256": None, "python": sys.version.split()[0], "versions": {}, "synthetic": True})
    w.rec("commit", "supervisor", "E", 0.0, None, "init",
          {"kind": "forward", "reason": "initial", "plan_id": 0, "n_points": 0, "cost_mean": 0.0, "path_xy": []})
    sd = math.sqrt(max(0.0, 1.0 - rho * rho))
    e = {c: 0.0 for c in CHANNELS}
    S = {c: 0.0 for c in CHANNELS}
    n = int(round(duration_s / 0.1))
    for k in range(n):
        t = round(k * 0.1, 10)
        after = hazard and onset_t is not None and t + 0.1 > onset_t
        if with_steps:
            w.rec("step", "sim", "T", t, k, "tick",
                  {"x": 0.0, "y": 0.0, "yaw": 0.0, "plan_kind": "forward", "t_post": round(t + 0.1, 10),
                   "eval": {"soft": 0.6 if after else 0.0, "hazard": bool(after), "lethal": False}})
        for c in CHANNELS:
            e[c] = rho * e[c] + sd * rng.gauss(0.0, 1.0)
        armed = t >= 1.0
        z = {"slip": e["slip"] + (shift if after else 0.0), "att": e["att"],
             "map": (e["map"] + (0.5 * shift if after else 0.0)) if k % 2 == 0 else None}
        d = {"armed": armed, "z_slip": z["slip"] if armed else None, "z_att": z["att"] if armed else None,
             "z_map": z["map"] if armed else None, "h_slip": 1e9, "h_att": 1e9, "h_map": 1e9}
        for c in CHANNELS:
            if armed and z[c] is not None:
                S[c] = max(0.0, S[c] + (z[c] - 0.5))
            d["S_" + c] = S[c]
        w.rec("monitor", "monitor", "T", t, k, "tick", d)
        if accepted_alarm_t is not None and abs(t - accepted_alarm_t) < 1e-6:
            w.rec("alarm_raw", "monitor", "E", t, k, "tick", {"channels": ["slip"], "z": {"slip": z["slip"]}, "S": {}})
            w.rec("alarm_gate", "supervisor", "E", t, k, "tick", {"accepted": True, "reason": "cooldown_zero"})
            w.rec("decide", "supervisor", "E", t, k, "tick", {"reason": "alarm", "chosen": "continue"})
    w.rec("run_end", "runner", "E", round(n * 0.1, 10), None, "end", {"success": True, "time": round(n * 0.1, 10)})
    w.close()


def make_synthetic_logs(out_dir, n_nominal=8, n_hazard=8, duration_s=160.0, seed=0, shift=2.5, rho=0.0,
                        hazard_scenario="feshfesh", nominal_scenario="open"):
    """Write nominal and hazard synthetic logs. Returns (nominal paths, hazard paths)."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    nom, haz = [], []
    for i in range(n_nominal):
        p = os.path.join(out_dir, "%s_%d_omr_syn%02d.actionlog.jsonl" % (nominal_scenario, 1000 + i, i))
        write_synthetic_log(p, nominal_scenario, seed * 1000 + i, duration_s, rho=rho, with_steps=False)
        nom.append(p)
    for i in range(n_hazard):
        p = os.path.join(out_dir, "%s_%d_omr_syn%02d.actionlog.jsonl" % (hazard_scenario, 2000 + i, i))
        onset = round(rng.uniform(0.25, 0.5) * duration_s, 1)
        write_synthetic_log(p, hazard_scenario, seed * 1000 + i, duration_s, hazard=True, onset_t=onset,
                            shift=shift, rho=rho)
        haz.append(p)
    return nom, haz


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description="Offline detector calibration from schema v1 action logs.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--logs", nargs="*", default=[], help="log files or glob patterns, sorted by scenario name")
    ap.add_argument("--nominal-glob", nargs="*", default=[], help="logs to treat as nominal (overrides scenario names)")
    ap.add_argument("--hazard-glob", nargs="*", default=[], help="logs to treat as hazard runs")
    ap.add_argument("--nominal-scenarios", default="open", help="scenario names counted as nominal")
    ap.add_argument("--hazard-scenarios", default=",".join(DEFAULT_HAZARD), help="scenario names counted as hazard")
    ap.add_argument("--far-budget", type=float, default=10.0,
                    help="declared engineering budget per nominal hour across all channels")
    ap.add_argument("--far-split", default="equal", help='share per channel, "equal" or "slip=0.5,att=0.2,map=0.3"')
    ap.add_argument("--channels", default="slip,att,map")
    ap.add_argument("--families", default="cusum,ewma,threshold")
    ap.add_argument("--cusum-k", type=float, default=1.0, help="CUSUM k (code default 1)")
    ap.add_argument("--ewma-lambda", type=float, default=0.2, help="EWMA smoothing lambda")
    ap.add_argument("--cusum-grid", default="0.25:60:90", help="h values, lo:hi:n geometric or a,b,c")
    ap.add_argument("--ewma-grid", default="0.02:8:90", help="EWMA limits L on the statistic")
    ap.add_argument("--thr-grid", default="0.25:20:90", help="instantaneous thresholds c")
    ap.add_argument("--dead-time", type=float, default=0.0,
                    help="seconds ignored after each replayed alarm (0 counts every crossing)")
    ap.add_argument("--arming", type=float, default=1.0, help="arming window after each commitment, excluded (s)")
    ap.add_argument("--onset-soft", type=float, default=0.2, help="evaluator onset: first step with eval.soft above this")
    ap.add_argument("--no-truncate", action="store_true",
                    help="keep samples after the first accepted alarm (results are then not valid)")
    ap.add_argument("--jobs", "--workers", dest="jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="worker processes over files")
    ap.add_argument("--out", default=os.path.join("results", "calib"), help="output folder")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--synthetic-demo", action="store_true",
                    help="write synthetic logs into OUT/synthetic_logs and calibrate on them")
    return ap


def settings_from_args(a):
    if not math.isfinite(a.far_budget) or a.far_budget<=0:raise SystemExit("far-budget must be positive")
    if not math.isfinite(a.cusum_k) or a.cusum_k<=0 or not 0<a.ewma_lambda<=1:raise SystemExit("Invalid detector parameters")
    if a.jobs<1 or a.arming<0 or a.dead_time<0:raise SystemExit("Invalid workers or time settings")
    channels = tuple(c for c in a.channels.split(",") if c)
    families = tuple(f for f in a.families.split(",") if f)
    if not channels or not families:raise SystemExit("Select at least one channel and detector family")
    for c in channels:
        if c not in CHANNELS:
            raise SystemExit("unknown channel %r" % c)
    for f in families:
        if f not in FAMILIES:
            raise SystemExit("unknown family %r" % f)
    return OrderedDict([
        ("far_budget", a.far_budget), ("split", parse_split(a.far_split, channels)), ("channels", channels),
        ("families", families), ("k", a.cusum_k), ("lam", a.ewma_lambda), ("dead_time", a.dead_time),
        ("arming", a.arming), ("onset_soft", a.onset_soft), ("truncate", not a.no_truncate),
        ("no_plot", a.no_plot),
        ("grids", {"cusum": parse_grid(a.cusum_grid, "0.25:60:90"), "ewma": parse_grid(a.ewma_grid, "0.02:8:90"),
                   "threshold": parse_grid(a.thr_grid, "0.25:20:90")})])


def main(argv=None):
    a = build_parser().parse_args(argv)
    if np is None:
        raise SystemExit("numpy is required")
    s = settings_from_args(a)
    if a.synthetic_demo:
        nominal, hazard = make_synthetic_logs(os.path.join(a.out, "synthetic_logs"), n_nominal=30, n_hazard=10, rho=0.5)
        ignored = []
    else:
        nominal, hazard, ignored = classify(a)
    if not nominal:
        raise SystemExit("no nominal logs. Pass --logs with open-scenario logs or --nominal-glob.")
    t0 = time.time()
    results = calibrate(nominal, hazard, s, jobs=a.jobs)
    if ignored:
        results["warnings"].append("%d logs matched neither nominal nor hazard scenarios and were ignored." % len(ignored))
    if not s["truncate"]:
        results["warnings"].append("--no-truncate was set. Samples after accepted alarms were used, so the replay is not valid.")
    note = write_outputs(results, s, a.out)
    print_report(results, s)
    if note:
        print("NOTE: " + note)
    print("")
    print("Outputs written to %s in %.1f s" % (os.path.abspath(a.out), time.time() - t0))
    return results


if __name__ == "__main__":
    main()
