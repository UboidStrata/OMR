#!/usr/bin/env python3
"""Render OMR action logs (schema v1) as a 16:9 slide figure and event tables.

    python scripts/render_action_log.py results/actionlog/*.actionlog.jsonl --jobs 4

For each log <stem>.actionlog.jsonl it writes, next to the log (or in --out_dir):
    <stem>_timeline.png (200 dpi), <stem>_timeline.svg (editable text),
    <stem>_timeline.pdf, <stem>_events.md and <stem>_events.csv

Left: top-down map. Right: six lanes on one simulation-time axis (mode,
supervisor, monitor, evidence, command, planner). Colours come from the
validated default palette of the dataviz skill. There is no title and no
caption. Each legend entry appears once.
"""

import argparse
import csv
import json
import math
import multiprocessing
import os
import sys

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager                     # noqa: E402
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.collections import LineCollection       # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import Patch                    # noqa: E402

FIG_W, FIG_H = 13.333, 7.5          # inches, 16:9 slide
DPI = 200

# Validated palette (dataviz skill, light mode on white). Plan kinds use the
# first three categorical slots, which pass the all-pairs check.
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
KIND = {"forward": "#2a78d6", "return": "#eb6834", "alt_forward": "#1baf7a"}
KIND["mobility_return"]="#7957b8"
KIND_OTHER = MUTED
ALARM = "#d03b3b"                    # status: critical
OVERRIDE = "#ec835a"                 # status: serious, used as a light wash
PURPOSE = {"initial": "#2a78d6", "decision_point": MUTED, "revise_candidate": "#6250d6",
           "return_alt": "#eb6834", "alt_forward": "#1baf7a", "periodic": "#008300",
           "threshold": "#e87ba4", "reactive": "#eda100"}
CHANNELS = ("slip", "att", "map")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def num(v):
    """Float from a schema value ("nan", "inf" and "-inf" strings included)."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        return {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")}.get(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(path):
    """Read a JSONL action log. Bad lines are skipped, unknown events kept."""
    recs = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("v") == 1:
                recs.append(r)
    recs.sort(key=lambda r: r.get("seq", 0))
    return recs


def stem_of(path):
    base = os.path.basename(path)
    for suffix in (".actionlog.jsonl", ".jsonl"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return os.path.splitext(base)[0]


class Run(object):
    """The parts of one log that the figure and tables need."""

    def __init__(self, recs):
        self.recs = recs
        self.meta = next((r["d"] for r in recs if r["ev"] == "run_start"), {})
        self.end = next((r for r in recs if r["ev"] == "run_end"), None)
        self.steps = []
        self.pose_by_k = {}
        self.monitor = []
        self.tracker = {}
        self.cmd = []
        self.override_ticks = []
        self.raw_alarms = []
        self.gates = []
        self.badges = []
        self.commits = []
        self.dps = []
        self.requests = []
        self.end_event = None
        pending_req = []
        for r in recs:
            ev, d, t, k = r["ev"], r.get("d") or {}, num(r.get("t")), r.get("k")
            if ev == "step":
                tp = num(d.get("t_post"))
                row = {"t": t, "t_post": tp if tp is not None else (t or 0) + 0.1, "k": k,
                       "x": num(d.get("x")), "y": num(d.get("y")), "kind": d.get("plan_kind"),
                       "slip": num(d.get("slip_ema")),
                       "soft": num((d.get("eval") or {}).get("soft"))}
                self.steps.append(row)
                if k is not None and row["x"] is not None:
                    self.pose_by_k[k] = (row["x"], row["y"])
            elif ev == "monitor":
                self.monitor.append((t, d))
            elif ev == "tracker":
                self.tracker[k] = num(d.get("v"))
            elif ev == "cmd" and r.get("phase") == "tick":
                self.cmd.append((t, num(d.get("v")), k))
            elif ev == "override":
                self.override_ticks.append((t, k, d.get("type")))
            elif ev == "alarm_raw":
                self.raw_alarms.append({"t": t, "seq": r["seq"], "channels": d.get("channels") or [],
                                        "S": d.get("S") or {}})
            elif ev == "alarm_gate":
                self.gates.append({"t": t, "accepted": d.get("accepted")})
            elif ev in ("decide", "commit"):
                self._badge(r)
                if ev == "commit":
                    self.commits.append(d)
            elif ev in ("mobility_warning","mobility_retreat","mobility_anchor_reached","mobility_abort","mobility_forward_resumed"):
                self._badge(r)
            elif ev == "decision_points":
                self.dps.extend([p for p in (d.get("xy") or []) if p and len(p) >= 2])
            elif ev == "plan_request":
                req = {"t": t, "purpose": d.get("purpose"), "dur": None,
                       "start": d.get("start"), "goal": d.get("goal")}
                self.requests.append(req)
                pending_req.append(req)
            elif ev == "plan_result":
                if pending_req:
                    pending_req.pop(0)["dur"] = num(d.get("dur_ms"))
            elif ev in ("goal", "failure", "timeout") and self.end_event is None:
                self.end_event = r
        # Attach each gate outcome to the raw alarm just before it.
        for a, g in zip(self.raw_alarms, self.gates):
            a["accepted"] = g["accepted"]

    def _badge(self, r):
        d = r.get("d") or {}
        if r["ev"] == "commit" and self.badges:
            last = self.badges[-1]
            if last["ev"] == "decide" and last["k"] == r.get("k") and not last.get("merged"):
                last["merged"] = True
                return
        if r["ev"].startswith("mobility_"):
            label=r["ev"].removeprefix("mobility_").replace("_"," ")
        elif r["ev"] == "decide":
            label = d.get("chosen") or d.get("reason") or "decide"
        else:
            # The alt_forward commit follows a completed return. Naming it by that event keeps
            # the badge row from repeating the plan-kind names used in the legend.
            kind_label = {"alt_forward": "return done"}
            label = "initial" if d.get("reason") == "initial" else (
                kind_label.get(d.get("kind")) or d.get("kind") or d.get("reason") or "commit")
        self.badges.append({"ev": r["ev"], "t": num(r.get("t")) or 0.0, "k": r.get("k"),
                            "label": str(label), "d": d})

    # -- derived -------------------------------------------------------------

    def t_end(self):
        if self.end_event is not None:
            tp = num((self.end_event.get("d") or {}).get("t_post"))
            return tp if tp is not None else num(self.end_event.get("t"))
        if self.end is not None and num(self.end["d"].get("time")) is not None:
            return num(self.end["d"]["time"])
        return self.steps[-1]["t_post"] if self.steps else 1.0

    def end_label(self):
        e = self.end_event
        if e is None:
            return "end"
        if e["ev"] == "failure":
            return "failure %s" % (e["d"].get("type") or "")
        return e["ev"]

    def pose_at(self, k):
        """Pre-step pose of tick k (post-step pose of tick k - 1)."""
        if k is None:
            return None
        for kk in (k - 1, k):
            if kk in self.pose_by_k:
                return self.pose_by_k[kk]
        return None

    def kind_intervals(self):
        out = []
        for s in self.steps:
            if s["t"] is None:
                continue
            if out and out[-1][2] == s["kind"] and abs(out[-1][1] - s["t"]) < 0.051:
                out[-1][1] = s["t_post"]
            else:
                out.append([s["t"], s["t_post"], s["kind"]])
        return out

    def override_intervals(self, types=None):
        out = []
        for t, k, typ in self.override_ticks:
            if t is None or typ == "stall_recovery_scheduled":
                continue
            if types is not None and typ not in types:
                continue
            if out and abs(out[-1][1] - t) < 0.051:
                out[-1][1] = t + 0.1
            else:
                out.append([t, t + 0.1])
        return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def pick_font():
    try:
        font_manager.findfont(font_manager.FontProperties(family="Inter"), fallback_to_default=False)
        return "Inter"
    except Exception:
        return "DejaVu Sans"


def style():
    plt.rcParams.update({
        "font.family": pick_font(), "font.size": 8, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "axes.labelsize": 8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def ax_inches(fig, x, y, w, h):
    return fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])


def lane_axes(ax, tmax, ylabel=None, bottom=False):
    ax.set_xlim(-0.008 * tmax, tmax)      # small pad so marks at t = 0 clear the spine
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", labelbottom=bottom, length=2.5 if bottom else 0)
    if ylabel:
        ax.set_ylabel(ylabel, rotation=0, ha="right", va="center", labelpad=6)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def badge(ax, x, y, n, size=7.5, transform=None):
    kw = {} if transform is None else {"transform": transform}
    ax.plot([x], [y], marker="o", markersize=size * 1.9, color=INK, markeredgewidth=0,
            zorder=6, clip_on=False, **kw)
    ax.text(x, y, str(n), color="#ffffff", fontsize=6.5 if len(str(n))<3 else 5.5, fontweight="semibold", ha="center",
            va="center", zorder=7, clip_on=False, **kw)


def draw_map(fig, run, box):
    """Top-down map in the inch box (x, y, w, h). Returns the axes."""
    pts = [(s["x"], s["y"]) for s in run.steps if s["x"] is not None]
    for c in run.commits:
        pts.extend(tuple(p[:2]) for p in (c.get("path_xy") or []) if p and len(p) >= 2)
    pts.extend(tuple(p[:2]) for p in run.dps)
    if not pts:
        pts = [(0.0, 0.0), (1.0, 1.0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 3.0
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad - 3.0, max(ys) + pad + 2.0
    bx, by, bw, bh = box
    aspect = (y1 - y0) / max(1e-6, (x1 - x0))
    w, h = bw, bw * aspect
    if h > bh:
        h, w = bh, bh / aspect
    ax = ax_inches(fig, bx, by + bh - h, w, h)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.6)
    # Committed routes: thin dashed lines in the colour of their kind.
    for c in run.commits:
        xy = [p for p in (c.get("path_xy") or []) if p and len(p) >= 2]
        if len(xy) > 1:
            ax.plot([p[0] for p in xy], [p[1] for p in xy], color=KIND.get(c.get("kind"), KIND_OTHER),
                    linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.9, zorder=2)
    # Trajectory coloured by plan kind.
    segs, cols = [], []
    for a, b in zip(run.steps[:-1], run.steps[1:]):
        if None in (a["x"], a["y"], b["x"], b["y"]):
            continue
        segs.append([(a["x"], a["y"]), (b["x"], b["y"])])
        cols.append(KIND.get(b["kind"], KIND_OTHER))
    if segs:
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=2.2, capstyle="round",
                                         joinstyle="round", zorder=3))
    # Decision points.
    if run.dps:
        uniq = []
        for p in run.dps:
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.6 for q in uniq):
                uniq.append(p)
        ax.plot([p[0] for p in uniq], [p[1] for p in uniq], linestyle="none", marker="D",
                markersize=3.6, color=INK2, markeredgecolor=SURFACE, markeredgewidth=0.6, zorder=4)
    # Start and goal.
    start = pts[0] if not run.steps else (run.steps[0]["x"], run.steps[0]["y"])
    first = next((r for r in run.requests if r.get("start")), None)
    if first is not None:
        start = tuple(first["start"][:2])
    goal = tuple(first["goal"][:2]) if first is not None and first.get("goal") else None
    ax.plot([start[0]], [start[1]], marker="o", markersize=7, color=INK, markeredgecolor=SURFACE,
            markeredgewidth=1.2, zorder=5)
    if goal is not None:
        ax.plot([goal[0]], [goal[1]], marker="*", markersize=11, color=INK, markeredgecolor=SURFACE,
                markeredgewidth=1.0, zorder=5)
    # Numbered badges with short leader lines, placed to avoid each other.
    placed = []
    span = max(x1 - x0, y1 - y0)
    off = 0.075 * span
    for group in map_event_groups(run):
        i=group["group"]
        p=group["xy"]
        if p is None:
            continue
        best = None
        for dx, dy in ((0, 1), (0, -1), (-0.75, 0.75), (0.75, 0.75), (-0.75, -0.75), (0.75, -0.75),
                       (0, 1.7), (0, -1.7)):
            q = (p[0] + dx * off, p[1] + dy * off)
            if not (x0 + 1 < q[0] < x1 - 1 and y0 + 1 < q[1] < y1 - 1):
                continue
            clear = min([math.hypot(q[0] - c[0], q[1] - c[1]) for c in placed] + [1e9])
            if best is None or clear > best[0] + 1e-6:
                best = (clear, q)
            if clear > off * 1.05:
                break
        q = best[1] if best else p
        placed.append(q)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, linewidth=0.6, zorder=5)
        badge(ax, q[0], q[1], i)
    # Scale bar.
    L = 10.0
    scale_candidates=[(x0+1.5,y0+1.6),(max(x0+1.5,x1-21.),y0+1.6),
                      (x0+1.5,y1-1.6),(max(x0+1.5,x1-21.),y1-1.6)]
    sx,sy=max(scale_candidates,key=lambda q:min([math.hypot(q[0]+5.-c[0],q[1]-c[1]) for c in placed]+[1e9]))
    ax.plot([sx, sx + L], [sy, sy], color=INK2, linewidth=1.2, solid_capstyle="butt", zorder=5)
    ax.text(sx + L + 1.0, sy, "10 m", va="center", ha="left", fontsize=8, color=INK2)
    return ax


def dodge(times, width):
    """Spread equal or nearly equal times to the right so stems do not hide
    each other. A stem is never drawn before its real time."""
    out = list(times)
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1] - out[i] < width * 0.5:
            j += 1
        n = j - i + 1
        if n > 1:
            base = out[i]
            for m in range(n):
                out[i + m] = base + m * width
        i = j + 1
    return out


def map_event_groups(run,radius=2.5):
    """Cluster nearby physical event locations; preserve IDs in the sidecar index."""
    groups=[]
    for event_id,b in enumerate(run.badges,1):
        xy=run.pose_at(b["k"]) if b["k"] is not None else None
        if xy is None:
            request=next((r for r in run.requests if r.get("start")),None)
            xy=tuple(request["start"][:2]) if request else (0.,0.)
        group=next((g for g in groups if math.hypot(g["xy"][0]-xy[0],g["xy"][1]-xy[1])<radius),None)
        if group is None:
            group=dict(group="M"+str(len(groups)+1),xy=xy,event_ids=[]);groups.append(group)
        group["event_ids"].append(event_id)
    return groups


def event_groups(badges,tmax):
    """One marker per >=5% plot-width interval; preserve true event times in index."""
    groups=[]
    for event_id,b in sorted(enumerate(badges,1),key=lambda item:item[1]["t"]):
        if not groups or b["t"]-groups[-1]["time_s"] >= tmax*.055:
            groups.append(dict(group="G"+str(len(groups)+1),time_s=b["t"],events=[]))
        groups[-1]["events"].append(dict(event_id=event_id,**b))
    return groups


def render_figure(run, png, svg, pdf):
    style()
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    tmax = max(1.0, run.t_end()) * 1.015
    meta = run.meta
    header = "%s  seed %s  %s  source %s" % (meta.get("scenario"), meta.get("seed"),
                                            meta.get("strategy"), meta.get("source"))
    fig.text(0.35 / FIG_W, (FIG_H - 0.32) / FIG_H, header, fontsize=9, color=INK2,
             ha="left", va="center")

    # ---- left column: map and the single legend ---------------------------
    map_ax = draw_map(fig, run, (0.35, 3.55, 4.75, 3.45))
    map_bottom = map_ax.get_position().y0 * FIG_H

    # ---- right column: lanes ----------------------------------------------
    X0, W = 6.05, 6.95
    lanes = [("mode", 0.34), ("supervisor", 0.62), ("slip", 0.52), ("att", 0.52), ("map", 0.52),
             ("evidence", 0.96), ("command", 0.98), ("planner", 0.84)]
    gaps = {"supervisor": 0.16, "slip": 0.16, "att": 0.07, "map": 0.07, "evidence": 0.2,
            "command": 0.2, "planner": 0.2}
    top = FIG_H - 0.55
    axes = {}
    y = top
    for name, h in lanes:
        y -= gaps.get(name, 0.0)
        y -= h
        axes[name] = ax_inches(fig, X0, y, W, h)
    t_end = run.t_end()

    # (1) mode band: plan kind intervals on top, stall recovery underneath.
    ax = axes["mode"]
    lane_axes(ax, tmax)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    for a, b, kind in run.kind_intervals():
        ax.broken_barh([(a, b - a)], (0.42, 0.58), facecolors=KIND.get(kind, KIND_OTHER),
                       edgecolor="none")
    stall = run.override_intervals(types=("stall_recovery_active",))
    if stall:
        ax.broken_barh([(a, b - a) for a, b in stall], (0.0, 0.3), facecolors=INK2, edgecolor="none")
    ax.text(t_end, 1.18, "%s  %.1f s" % (run.end_label(), t_end), ha="right", va="bottom",
            fontsize=8, color=INK, clip_on=False)

    # (2) supervisor lane: numbered badges and a short label each.
    ax = axes["supervisor"]
    lane_axes(ax, tmax)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.axhline(0.66, color=GRID, linewidth=0.6, zorder=1)
    groups=event_groups(run.badges,tmax)
    for group in groups:
        # Fixed-width group IDs, no labels extending outside the supervisor lane.
        x=group["time_s"]
        anchor=min(tmax*.975,max(tmax*.025,x))
        ax.plot([x,anchor],[.25,.66],color=INK2,lw=.55)
        badge(ax,anchor,.66,group["group"],size=6)
        ax.text(anchor,.10,str(len(group["events"]))+" ev",ha="center",va="center",fontsize=6,clip_on=True)
    for name,a in axes.items():
        if name=="supervisor": continue
        for group in groups:
            a.axvline(group["time_s"],color=INK2,ls=":",lw=.5,alpha=.35,zorder=0)

    # (3) monitor: one row per channel with S/h, the reference line and alarms.
    for c in CHANNELS:
        ax = axes[c]
        lane_axes(ax, tmax, ylabel=c)
        ts, vs = [], []
        for t, d in run.monitor:
            S, h = num(d.get("S_" + c)), num(d.get("h_" + c))
            if t is None or S is None or not h:
                continue
            ts.append(t)
            vs.append(S / h)
        vmax = max([1.4] + [v for v in vs if math.isfinite(v)])
        vmax = min(vmax * 1.05, 4.0)
        glyph_y = vmax * 1.3          # gate outcomes sit in a band above the curve
        ax.set_ylim(0, vmax * 1.48)
        ax.set_yticks([0, 1])
        ax.grid(False)
        ax.axhline(1.0, color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)), zorder=2)
        if ts:
            ax.plot(ts, [min(v, vmax) for v in vs], color=INK2, linewidth=1.2, zorder=3)
        for a in run.raw_alarms:
            if c not in a["channels"]:
                continue
            S = num(a["S"].get(c))
            hval = None
            for t, d in run.monitor:
                if t == a["t"]:
                    hval = num(d.get("h_" + c))
            v = S / hval if S is not None and hval else 1.0
            ax.plot([a["t"]], [min(v, vmax)], marker="o", markersize=4.2, markerfacecolor=SURFACE,
                    markeredgecolor=ALARM, markeredgewidth=0.9, linestyle="none", zorder=5)
            if a.get("accepted") is True:
                ax.plot([a["t"]], [glyph_y], marker="o", markersize=4.6, color=ALARM,
                        markeredgewidth=0, linestyle="none", zorder=5, clip_on=False)
            elif a.get("accepted") is False:
                ax.plot([a["t"]], [glyph_y], marker="x", markersize=4.2, color=ALARM,
                        markeredgewidth=0.9, linestyle="none", zorder=5, clip_on=False)

    # (4) evidence: filtered slip and evaluator-only true softness.
    ax = axes["evidence"]
    lane_axes(ax, tmax, ylabel="evidence")
    st = [s for s in run.steps if s["t"] is not None]
    ax.plot([s["t"] for s in st], [s["slip"] if s["slip"] is not None else float("nan") for s in st],
            color=INK, linewidth=1.2, zorder=3)
    ax.plot([s["t"] for s in st], [s["soft"] if s["soft"] is not None else float("nan") for s in st],
            color=MUTED, linewidth=1.1, linestyle=(0, (4, 2.5)), zorder=2)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])

    # (5) command: final v, tracker v dotted, override intervals shaded.
    ax = axes["command"]
    lane_axes(ax, tmax, ylabel="v  m/s")
    for a, b in run.override_intervals():
        ax.axvspan(a, b, color=OVERRIDE, alpha=0.22, linewidth=0, zorder=1)
    ct = [(t, v, k) for t, v, k in run.cmd if t is not None]
    ax.plot([t for t, _, _ in ct], [run.tracker.get(k, float("nan")) for _, _, k in ct], color=INK2,
            linewidth=1.2, linestyle=(0, (1, 1.6)), zorder=3)
    ax.plot([t for t, _, _ in ct], [v for _, v, _ in ct], color=INK, linewidth=1.2, zorder=4,
            drawstyle="steps-post")
    vals = [v for _, v, _ in ct if v is not None] + [0.0, 1.0]
    ax.set_ylim(min(vals) - 0.2, max(vals) + 0.25)
    ax.axhline(0.0, color=AXIS, linewidth=0.6, zorder=2)

    # (6) planner: one stem per plan_request, height dur_ms, colour by purpose.
    ax = axes["planner"]
    lane_axes(ax, tmax, ylabel="plan  ms", bottom=True)
    ax.set_xlabel("simulation time (s)", color=INK2, labelpad=3)
    reqs = sorted(run.requests, key=lambda r: r["t"] or 0.0)
    has_dur = any(r["dur"] is not None for r in reqs)
    xs = [r["t"] or 0.0 for r in reqs]  # Preserve exact simulation times; full profiles resolve wall ordering.
    for r, x in zip(reqs, xs):
        h = r["dur"] if has_dur and r["dur"] is not None else 1.0
        col = PURPOSE.get(r["purpose"], INK2)
        ax.plot([x, x], [0, h], color=col, linewidth=1.3, solid_capstyle="butt", zorder=3)
        ax.plot([x], [h], marker="o", markersize=3.2, color=col, markeredgewidth=0, zorder=4)
    if reqs:
        top_h = max((r["dur"] or 1.0) if has_dur else 1.0 for r in reqs)
        ax.set_ylim(0, top_h * 1.18)
    if not has_dur:
        ax.set_yticks([])

    # End-of-run marker through every lane.
    for name, a in axes.items():
        a.axvline(t_end, color=INK, linewidth=0.8, zorder=8)

    # ---- the single legend --------------------------------------------------
    present_kinds = [k for k in ("forward", "return", "alt_forward","mobility_return")
                     if any(s["kind"] == k for s in run.steps)]
    H = []
    for k in present_kinds:
        H.append((Line2D([], [], color=KIND[k], linewidth=2.2), k))
    H.append((Line2D([], [], color=INK2, linewidth=0.8, linestyle=(0, (3, 2))), "committed route"))
    if run.dps:
        H.append((Line2D([], [], color=INK2, marker="D", markersize=3.6, linestyle="none"), "decision point"))
    H.append((Line2D([], [], color=INK, marker="o", markersize=6, linestyle="none"), "start"))
    H.append((Line2D([], [], color=INK, marker="*", markersize=9, linestyle="none"), "goal"))
    H.append((Line2D([], [], color=INK, marker="o", markersize=8, linestyle="none"), "M group on map (see index)"))
    if stall:
        H.append((Patch(facecolor=INK2, edgecolor="none"), "stall recovery"))
    H.append((Line2D([], [], color=INK2, linewidth=1.2), "S / h"))
    H.append((Line2D([], [], color=MUTED, linewidth=0.7, linestyle=(0, (4, 3))), "S = h"))
    if run.raw_alarms:
        H.append((Line2D([], [], marker="o", markersize=4.2, markerfacecolor=SURFACE,
                         markeredgecolor=ALARM, markeredgewidth=0.9, linestyle="none"), "raw alarm"))
    if any(a.get("accepted") is True for a in run.raw_alarms):
        H.append((Line2D([], [], marker="o", markersize=4.6, color=ALARM, linestyle="none"), "accepted"))
    if any(a.get("accepted") is False for a in run.raw_alarms):
        H.append((Line2D([], [], marker="x", markersize=4.2, color=ALARM, linestyle="none",
                         markeredgewidth=0.9), "suppressed"))
    H.append((Line2D([], [], color=INK, linewidth=1.2), "filtered slip"))
    H.append((Line2D([], [], color=MUTED, linewidth=1.1, linestyle=(0, (4, 2.5))),
              "true softness, evaluator only"))
    H.append((Line2D([], [], color=INK, linewidth=1.2), "final v"))
    H.append((Line2D([], [], color=INK2, linewidth=1.2, linestyle=(0, (1, 1.6))), "tracker v"))
    if run.override_ticks:
        H.append((Patch(facecolor=OVERRIDE, alpha=0.22, edgecolor="none"), "override"))
    for p in PURPOSE:
        if any(r["purpose"] == p for r in run.requests):
            H.append((Line2D([], [], color=PURPOSE[p], linewidth=1.3, marker="o", markersize=3.2),
                      "search " + p.replace("_", " ")))
    lane_bottom = axes["planner"].get_position().y0 * FIG_H
    leg_ax = ax_inches(fig, 0.35, lane_bottom, 4.75, max(1.0, map_bottom - lane_bottom - 0.45))
    leg_ax.axis("off")
    leg_ax.legend([h for h, _ in H], [l for _, l in H], loc="lower left", ncol=2, frameon=False,
                  fontsize=8, handlelength=2.0, handletextpad=0.6, columnspacing=2.2,
                  labelspacing=1.05, borderaxespad=0.0)

    fig.text(.35/FIG_W,.18/FIG_H,"G groups mark nearby times and M groups mark nearby map positions; exact events and labels are in _badge_index.csv.",fontsize=7,color=INK2)
    fig.savefig(png, dpi=DPI)
    fig.savefig(svg)
    fig.savefig(pdf)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def details(ev, d):
    """Short plain summary of an event payload for the tables."""
    d = dict(d or {})
    for k in ("path_xy", "xy", "cfg", "versions"):
        if k in d and k != "xy":
            d.pop(k)
    if ev == "decision_points":
        return "n=%s" % d.get("n")
    if ev == "run_start":
        keep = ("scenario", "seed", "strategy", "source", "cfg_hash", "code_sha256")
        return ", ".join("%s=%s" % (k, d.get(k)) for k in keep if d.get(k) is not None)
    parts = []
    for k, v in d.items():
        if isinstance(v, float):
            v = "%.3g" % v
        elif isinstance(v, (list, dict)):
            v = json.dumps(v, separators=(",", ":"))
            if len(v) > 60:
                v = v[:57] + "..."
        parts.append("%s=%s" % (k, v))
    return ", ".join(parts)


def write_tables(run, md_path, csv_path):
    rows = []
    for r in run.recs:
        if r.get("lvl") != "E":
            continue
        t = num(r.get("t"))
        rows.append((r["seq"], "" if t is None else "%.2f" % t, "" if r.get("k") is None else r["k"],
                     r.get("phase"), r.get("comp"), r.get("ev"), details(r.get("ev"), r.get("d"))))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "t_s", "k", "phase", "component", "event", "details"])
        w.writerows(rows)
    meta = run.meta
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# Action log events\n\n")
        fh.write("%s, seed %s, strategy %s, source %s, run %s\n\n" % (
            meta.get("scenario"), meta.get("seed"), meta.get("strategy"), meta.get("source"),
            run.recs[0].get("run") if run.recs else ""))
        fh.write("| time (s) | component | event | details |\n| ---: | --- | --- | --- |\n")
        for _, t, _, _, comp, ev, det in rows:
            fh.write("| %s | %s | %s | %s |\n" % (t, comp, ev, det.replace("|", "/")))


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def render_one(path, out_dir=None):
    """Render one log. Returns the list of written file paths."""
    run = Run(load(path))
    folder = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, stem_of(path))
    out = [stem + "_timeline.png", stem + "_timeline.svg", stem + "_timeline.pdf",
           stem + "_events.md", stem + "_events.csv"]
    render_figure(run, out[0], out[1], out[2])
    write_tables(run, out[3], out[4])
    index=stem+"_badge_index.csv"
    with open(index,"w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream);writer.writerow(["time_group","group_marker_s","map_group","event_id","exact_time_s","label"])
        map_groups={event_id:g["group"] for g in map_event_groups(run) for event_id in g["event_ids"]}
        for group in event_groups(run.badges,max(1.,run.t_end())*1.015):
            for event in group["events"]:
                writer.writerow([group["group"],group["time_s"],map_groups[event["event_id"]],event["event_id"],event["t"],event["label"]])
    out.append(index)
    return out


def _job(args):
    path, out_dir = args
    try:
        return path, render_one(path, out_dir), None
    except Exception as exc:          # report and keep going with the other logs
        return path, [], repr(exc)


def render_many(paths, jobs=1, out_dir=None):
    """Render several logs, in parallel worker processes when jobs > 1."""
    tasks = [(p, out_dir) for p in paths]
    if jobs <= 1 or len(tasks) <= 1:
        return [_job(t) for t in tasks]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=min(jobs, len(tasks))) as pool:
        return list(pool.imap_unordered(_job, tasks))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render OMR action logs (schema v1).")
    ap.add_argument("logs", nargs="+", help="one or more .actionlog.jsonl files")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (default 1)")
    ap.add_argument("--out_dir", default=None, help="output folder (default: next to each log)")
    args = ap.parse_args(argv)
    failed = 0
    for path, outs, err in render_many(args.logs, args.jobs, args.out_dir):
        if err:
            failed += 1
            sys.stderr.write("failed %s: %s\n" % (path, err))
        for o in outs:
            print("wrote %s" % o)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
