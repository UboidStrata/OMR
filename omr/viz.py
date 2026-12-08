"""
Figures and video frames: top-down belief map, monitor panel, camera views.
"""
from __future__ import annotations

import io
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from .instrumentation import timed

TERRAIN_CMAP = "YlOrBr"


def belief_rgb(belief, terrain=None):
    """RGB image of the belief: grey = unobserved, tan = firm, orange = soft, red = lethal."""
    belief.refresh()
    N = belief.N
    img = np.full((N, N, 3), 0.80)                     # unobserved: light grey
    obs = belief.observed | (belief.slope_conf > 0.3)
    ps = belief.p_soft
    firm = np.array([0.88, 0.84, 0.74])
    soft = np.array([0.95, 0.60, 0.15])
    col = firm[None, None, :] * (1 - ps[..., None]) + soft[None, None, :] * ps[..., None]
    shade = np.clip(1.0 - belief.slope / 60.0, 0.5, 1.0)
    col = col * shade[..., None]
    img[obs] = col[obs]
    lethal = belief.p_lethal_slope() > 0.5
    img[lethal] = [0.75, 0.10, 0.10]
    return img


def topdown(ax, belief, terrain, plan=None, pose=None, traversed=None, decision_points=None,
            title=None, show_truth=True, goal=None):
    ext = terrain.extent
    ax.imshow(belief_rgb(belief), origin="lower", extent=ext, interpolation="nearest")
    if getattr(belief,"mobility_exclusion",None) is not None and belief.mobility_exclusion.any():
        ax.contour(belief.mobility_exclusion.astype(float),levels=[.5],origin="lower",extent=ext,
                   colors=["#7c3aed"],linewidths=1.0)
    handles=[]
    if getattr(belief,"mobility_exclusion",None) is not None and belief.mobility_exclusion.any():
        handles.append(Line2D([],[],color="#7c3aed",label="Hard mobility exclusion"))
    hypotheses=getattr(belief,"hypotheses",None)
    if hypotheses is not None and hypotheses.grid().max()>.25:
        ax.contour(hypotheses.grid(),levels=[.25],origin="lower",extent=ext,
                   colors=["#2379ad"],linestyles="dashed",linewidths=1.)
        handles.append(Line2D([],[],color="#2379ad",ls="--",label="Revisable traction assumption"))
    if show_truth:
        X, Y = terrain.world_grid()
        if (terrain.soft > 0.4).any():
            ax.contour(X, Y, terrain.soft, levels=[0.4], colors=["#b05000"], linestyles="dashed", linewidths=0.8)
        ax.contour(X, Y, terrain.slope_deg, levels=[32.0], colors=["#800000"], linestyles="dotted", linewidths=0.6)
    if traversed is not None and len(traversed) > 1:
        tr = np.asarray(traversed)
        ax.plot(tr[:, 0], tr[:, 1], color="#202020", lw=1.6, label="driven")
    if plan is not None:
        ax.plot(plan.path_xy[:, 0], plan.path_xy[:, 1], color="#1f5fbf", lw=1.4,
                ls="-" if plan.kind == "forward" else "--", label="committed plan" if plan.kind == "forward" else "revert plan")
        for dp in (decision_points or []):
            ax.plot(dp.xy[0], dp.xy[1], marker="D", color="#1f5fbf", ms=4, mec="white")
    if goal is not None:
        ax.plot(goal[0], goal[1], marker="*", color="#d02020", ms=11, mec="white")
    if pose is not None:
        x, y, yaw = pose
        ax.plot(x, y, marker=(3, 0, math.degrees(yaw) - 90), color="#10a010", ms=11, mec="black")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    if handles:
        ax.legend(handles=handles,fontsize=6,loc="lower left",framealpha=.85)


def monitor_panel(ax, log, h_map=8.0, h=5.0, t_now=None, t_window=None, thresholds=None):
    t = np.asarray(log["t"])
    if len(t) == 0:
        return
    ax.plot(t, log["S_map"], color="#1f5fbf", lw=1.2, label="map residual CUSUM")
    ax.plot(t, log["S_slip"], color="#d26a00", lw=1.2, label="slip residual CUSUM")
    ax.plot(t, log["S_att"], color="#107a3a", lw=1.2, label="attitude residual CUSUM")
    thresholds=thresholds or {"map":h_map,"slip":h,"att":h}
    for channel,color in (("map","#1f5fbf"),("slip","#d26a00"),("att","#107a3a")):
        ax.axhline(thresholds[channel],color=color,lw=.7,ls="--",label=f"{channel} alarm > {thresholds[channel]:g}")
    for ti, ev in zip(t, log["event"]):
        if ev in ("revise", "revert", "blocked", "periodic", "threshold"):
            ax.axvline(ti, color="#aaa", lw=0.5)
    if t_window is not None:
        ax.set_xlim(max(0, (t_now or t[-1]) - t_window), (t_now or t[-1]) + 1)
    ax.set_ylim(0, max(12.0, float(np.max([np.max(log["S_map"]), np.max(log["S_slip"]), np.max(log["S_att"])])) * 1.1))
    ax.set_ylabel("evidence S", fontsize=8); ax.set_xlabel("t [s]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc="upper left", frameon=False)


def telemetry_panel(ax, log, t_window=None, t_now=None):
    t = np.asarray(log["t"])
    ax.plot(t, log["v"], color="#303030", lw=1.0, label="speed [m/s]")
    ax.plot(t, log["slip"], color="#d26a00", lw=1.0, label="wheel slip")
    ax.plot(t, log["soft_gt"], color="#b05000", lw=0.8, ls=":", label="true softness (hidden)")
    if t_window is not None:
        ax.set_xlim(max(0, (t_now or t[-1]) - t_window), (t_now or t[-1]) + 1)
    ax.set_ylim(0, 2.3)
    ax.tick_params(labelsize=7); ax.legend(fontsize=6, loc="upper left", frameon=False)


def fig_to_array(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    from PIL import Image
    img = np.array(Image.open(buf).convert("RGB"))
    plt.close(fig)
    return img


class VideoFrameMaker:
    """frame_cb for runner.run_episode: renders a composite frame every call."""

    def __init__(self, terrain, strategy_name, out_frames, cam_size=(320, 240), with_cams=True):
        self.terrain, self.name, self.frames = terrain, strategy_name, out_frames
        self.cam_size, self.with_cams = cam_size, with_cams
        self.requires_texture=with_cams
        self.last_decision_txt = ""

    @timed("render.composite")
    def __call__(self, sim, belief, strat, log, k):
        W, H = self.cam_size
        fig = plt.figure(figsize=(12.8, 7.2))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.25], height_ratios=[1.0, 0.75])
        ax_chase = fig.add_subplot(gs[0, 0]); ax_on = fig.add_subplot(gs[1, 0])
        ax_map = fig.add_subplot(gs[:, 1]); ax_mon = fig.add_subplot(gs[0, 2]); ax_tel = fig.add_subplot(gs[1, 2])
        if self.with_cams:
            ax_chase.imshow(sim.camera(W, H, "chase")); ax_on.imshow(sim.camera(W, H, "onboard"))
        else:
            for axis in (ax_chase,ax_on):
                axis.text(.5,.5,"Camera rendering disabled",ha="center",va="center",transform=axis.transAxes,fontsize=8)
        ax_chase.set_title("chase camera", fontsize=9); ax_on.set_title("onboard RGB camera", fontsize=9)
        for a in (ax_chase, ax_on):
            a.set_xticks([]); a.set_yticks([])
        pose = sim.state()
        tr = np.column_stack([log["x"], log["y"]]) if len(log["x"]) else None
        dps = strat.plan.decision_points if strat.plan is not None and strat.plan.kind == "forward" else []
        topdown(ax_map, belief, self.terrain, strat.plan, pose, tr, dps, goal=self.terrain.goal,
                title=f"belief map + plan   t = {sim.time:5.1f} s   policy: {self.name}")
        recovery=getattr(strat,"mobility_recovery",None)
        if recovery is not None and recovery.state=="retreating" and recovery.path is not None:
            ax_map.plot(recovery.path[:,0],recovery.path[:,1],color="#d02020",lw=2,label="mobility backtrack")
        monitor_panel(ax_mon, log, t_now=sim.time, t_window=40,thresholds=monitor_thresholds(strat))
        telemetry_panel(ax_tel, log, t_now=sim.time, t_window=40)
        d = strat.last_decision
        if d is not None and strat.events and strat.events[-1][1].startswith("decide"):
            self.last_decision_txt = (f"last decision: {d.action.upper()}  "
                                      f"J(continue)={d.J_cont:5.1f}  J(revise)={d.J_revise:5.1f}  J(revert)={d.J_revert:5.1f}")
        fig.text(0.5, 0.01, self.last_decision_txt, ha="center", fontsize=9, color="#202020")
        state="" if recovery is None or not recovery.enabled else "  mobility: "+recovery.state
        fig.suptitle("Off-road autonomous driving: online monitoring, revising and reverting decisions "
                     f"— scenario: {self.terrain.name}"+state, fontsize=11)
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        self.frames.append(fig_to_array(fig))


def snapshot_figure(belief, terrain, strat, log, pose, path_png):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5), width_ratios=[1.0, 1.1])
    tr = np.column_stack([log["x"], log["y"]]) if len(log["x"]) else None
    dps = strat.plan.decision_points if strat.plan is not None and strat.plan.kind == "forward" else []
    topdown(a1, belief, terrain, strat.plan, pose, tr, dps, goal=terrain.goal, title=f"t={log['t'][-1]:.1f}s")
    monitor_panel(a2, log,thresholds=monitor_thresholds(strat))
    fig.tight_layout(); fig.savefig(path_png, dpi=110); plt.close(fig)


def monitor_thresholds(strategy):
    cfg=getattr(strategy,"cfg",{})
    return {"map":cfg.get("h_map",8.),"slip":cfg.get("h_slip") or cfg.get("h",5.),
            "att":cfg.get("h_att") or cfg.get("h",5.)}
