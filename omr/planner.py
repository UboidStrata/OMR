"""
Global planning on the belief map, alternative routes, decision points, and a local tracker.

Global planner: minimum-cost path on the grid (skimage MCP_Geometric = Dijkstra with proper
diagonal lengths). Per-cell cost = expected traversal time + lam * its standard deviation,
so lam = 0 is the usual risk-neutral planner and lam > 0 pays to avoid uncertain cells.

Decision points: positions along the committed path where a viable alternative route to
the goal exists that avoids the corridor ahead. They are the places a robot can sensibly
"revert" to when the corridor ahead turns out to be a poor decision.

Local tracker: pure pursuit with slope and geometry-horizon speed regulation, producing (v, omega) for a
skid-steer UGV. (A sampling MPPI tracker is provided too; the experiments use pure pursuit
for all strategies so that only the decision policy differs.)
"""
from __future__ import annotations

import math
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
from .instrumentation import timed, span, count, active
from . import actionlog as al

C_FAIL = 90.0     # time-equivalent cost of a mission failure (getting bogged down / rollover)
_SEARCH_PURPOSE = ContextVar("omr_search_purpose", default=None)


@contextmanager
def search_purpose(purpose):
    """Label nested route searches without changing planner inputs or ordering."""
    token = _SEARCH_PURPOSE.set(purpose)
    try:
        yield
    finally:
        _SEARCH_PURPOSE.reset(token)


def _request_purpose(avoid_mask):
    purpose = _SEARCH_PURPOSE.get()
    if purpose is not None:
        return purpose
    # Labels are diagnostic only. Avoid even this small caller lookup in normal runs.
    if active() is None and al.get_logger() is None:
        return "route"
    caller = sys._getframe(2)
    module, name = caller.f_globals.get("__name__", ""), caller.f_code.co_name
    if module.endswith(".monitor"):
        return "supervisor_return_alternative" if avoid_mask is not None else "supervisor_revise"
    if module.endswith(".mobility"):
        return "physical_recovery_replan"
    if module.endswith(".strategies"):
        return "fresh_route" if name == "replan" else "return_completion_replan"
    return "route"


def _mcp_search(cost, start, goals, *, kind, lam, avoid_mask):
    """One backend invocation; count both direct and shared-endpoint searches."""
    from skimage.graph import MCP_Geometric
    count("planner.search.backend_calls")
    recorder = active()
    if recorder is not None and recorder.tick is not None:
        recorder.tick.setdefault("searches", []).append(dict(
            purpose=_SEARCH_PURPOSE.get() or "route", kind=kind,
            start=list(map(int, start)), goals=[list(map(int, g)) for g in goals],
            lam=float(lam), avoid_cells=0 if avoid_mask is None else int(np.count_nonzero(avoid_mask))))
    with span("planner.search.mcp"):
        mcp = MCP_Geometric(cost, fully_connected=True)
        cumulative, _ = mcp.find_costs([start], goals)
    return mcp, cumulative


@dataclass
class DecisionPoint:
    index: int                 # index on the committed path
    xy: tuple
    alt_path_xy: np.ndarray    # alternative route from this point to the goal (at commit time)
    alt_cost: float            # expected time of the alternative
    alt_std: float
    ahead_cost: float          # expected time of the committed path from this point
    ahead_std: float


@dataclass
class Plan:
    path_ij: list
    path_xy: np.ndarray
    cost: float
    std: float
    cell_cost: np.ndarray      # expected time per path cell (len M)
    cell_std: np.ndarray
    t_commit: float = 0.0
    decision_points: list = field(default_factory=list)
    kind: str = "forward"      # forward | revert

    def remaining_from(self, idx):
        return self.path_xy[idx:]


def _path_cost(belief_maps, path_ij, res, cfg=None, path_xy=None):
    t_mean, t_std = belief_maps[0], belief_maps[1]
    iy = np.array([p[0] for p in path_ij]); ix = np.array([p[1] for p in path_ij])
    cm = t_mean[iy, ix].copy()
    cs = t_std[iy, ix].copy()
    if cfg and cfg.get("objective_mode")=="integrated":
        from .risk import vertex_weights,exposure_per_cell
        weights = vertex_weights(np.asarray(path_ij,float)*res if path_xy is None else path_xy,res)
        cm = (cm+cfg.get("failure_cost_s",90.)*exposure_per_cell(belief_maps[3][iy,ix],res,cfg))*weights
        cs *= weights
        return float(cm.sum()),float(cs.sum()),cm,cs
    # step lengths (diagonal steps are longer)
    if len(path_ij) > 1:
        d = np.hypot(np.diff(iy), np.diff(ix)) if path_xy is None else np.linalg.norm(np.diff(path_xy,axis=0),axis=1)/res
        steps = np.concatenate([[1.0], d])
    else:
        steps = np.ones(1)
    cm *= steps
    cs *= steps
    corr = math.sqrt(3.0 / res)   # ~3 m spatial correlation of terrain, see paper
    return float(cm.sum()), float(np.sqrt((cs ** 2).sum()) * corr), cm, cs


def plan_path(belief, start_xy, goal_xy, lam=0.0, avoid_mask=None, avoid_penalty=4.0, t_now=0.0,
              clear_radius=1.5, *, allow_start_exit=False):
    """Minimum-cost path from start to goal, with the optional goal-region fallback.

    With cfg goal_region_fallback, a failed direct route is retried to nonlethal
    cells near the goal (see goal_region_plan). Returns Plan or None.
    """
    with search_purpose(_request_purpose(avoid_mask)):
        plan = plan_direct(belief, start_xy, goal_xy, lam=lam, avoid_mask=avoid_mask,
                           avoid_penalty=avoid_penalty, t_now=t_now, clear_radius=clear_radius, allow_start_exit=allow_start_exit)
        cfg = getattr(belief, "cfg", None) or {}
        if cfg.get("shared_admissibility",False):
            from .feasibility import admissible
            if admissible(belief,plan,start_xy,goal_xy,allow_start_exit=allow_start_exit).ok:return plan
            if not cfg.get("goal_region_fallback",False):return None
            return goal_region_plan(belief,start_xy,goal_xy,lam=lam,avoid_mask=avoid_mask,
                                    avoid_penalty=avoid_penalty,t_now=t_now,clear_radius=clear_radius, allow_start_exit=allow_start_exit)
        if cfg.get("checked_route_dispatch",False) and plan is not None:
            if path_blocked(belief,plan.path_xy,skip_block_m=cfg.get("goal_region_skip_block_m",1.6)):
                # A terminal-only rejection can have an accepted prefix already
                # inside the unchanged mission tolerance; no extra graph search.
                radius=min(cfg.get("goal_region_radius_m",1.5),1.5)
                distances=np.linalg.norm(plan.path_xy-np.asarray(goal_xy),axis=1)
                for j in (np.flatnonzero(distances<radius) if cfg.get("goal_region_fallback",False) else []):
                    prefix=plan.path_xy[:j+1]
                    if not path_blocked(belief,prefix,skip_block_m=cfg.get("goal_region_skip_block_m",1.6)):
                        mean,std,_,_=evaluate_path(belief,prefix)
                        belief.goal_region_fallbacks=getattr(belief,"goal_region_fallbacks",0)+1
                        return Plan(plan.path_ij[:j+1],prefix,mean,std,plan.cell_cost[:j+1],plan.cell_std[:j+1],t_commit=t_now)
                plan=None
        if plan is not None or not cfg.get("goal_region_fallback", False):
            return plan
        return goal_region_plan(belief, start_xy, goal_xy, lam=lam, avoid_mask=avoid_mask,
                                avoid_penalty=avoid_penalty, t_now=t_now, clear_radius=clear_radius, allow_start_exit=allow_start_exit)


def _goal_region_cells(belief, goal_xy, radius):
    # Access the map before looking up planner entries: evidence writers and a
    # dirty refresh invalidate the same read-cycle dictionary.
    blocked = belief.lethal_mask()
    cache = getattr(belief, "_read_cache", None)
    key = ("planner.goal_region_cells", tuple(goal_xy), radius)
    if cache is not None and key in cache:
        count("planner.goal_region_cells.hit")
        return cache[key]
    half = (belief.N - 1) * belief.res / 2
    coords = np.arange(belief.N) * belief.res - half
    X, Y = np.meshgrid(coords, coords)
    distance = np.hypot(X - goal_xy[0], Y - goal_xy[1])
    cells = np.argwhere((distance < radius) & ~blocked)
    count("planner.goal_region_cells.built")
    if cache is not None:
        cache[key] = cells
    return cells


@timed("planner.goal_region_fallback")
def goal_region_plan(belief, start_xy, goal_xy, lam=0.0, avoid_mask=None, avoid_penalty=4.0, t_now=0.0,
                     clear_radius=1.5, shared_search=None, *, allow_start_exit=False):
    """Cheapest unblocked route to a nonlethal cell within the goal region.

    Candidates are scored by cost + lam * std; the first minimum in row-major
    cell order wins. shared_search=True runs one search for all endpoints and
    preserves the original endpoint order and strict minimum selection. Native
    backend traceback parity must also be checked on the target environment;
    False repeats the original one-search-per-endpoint loop.
    """
    cfg = getattr(belief, "cfg", None) or {}
    radius = cfg.get("goal_region_radius_m", 1.5)
    if cfg.get("shared_admissibility",False):radius=min(radius,1.5-cfg.get("goal_acceptance_margin_m",.1))
    skip = cfg.get("goal_region_skip_block_m", 1.6)
    if shared_search is None:
        shared_search = cfg.get("goal_region_search", "shared") == "shared"
    cells = _goal_region_cells(belief, goal_xy, radius)
    endpoints = [belief.ij_to_xy(int(iy), int(ix)) for iy, ix in cells]
    kw = dict(lam=lam, avoid_mask=avoid_mask, avoid_penalty=avoid_penalty, t_now=t_now, clear_radius=clear_radius, allow_start_exit=allow_start_exit)
    if shared_search:
        candidates = plan_many(belief, start_xy, endpoints, **kw)
    else:
        candidates = [plan_direct(belief, start_xy, e, **kw) for e in endpoints]
    best, best_score = None, float("inf")
    for candidate in candidates:
        if candidate is None:
            continue
        if cfg.get("shared_admissibility",False):
            from .feasibility import admissible
            if not admissible(belief,candidate,start_xy,goal_xy,allow_start_exit=allow_start_exit).ok:continue
        elif path_blocked(belief, candidate.path_xy, skip_block_m=skip):
            continue
        score = candidate.cost + lam * candidate.std
        if np.isfinite(score) and score < best_score:
            best, best_score = candidate, score
    if best is not None:
        belief.goal_region_fallbacks = getattr(belief, "goal_region_fallbacks", 0) + 1
    return best


def _cost_grid(belief, lam, avoid_mask, avoid_penalty):
    """Reuse additive map work, never start/goal relaxation or route searches.

    The cache lives only in BeliefMap.read_cycle and is invalidated by its
    evidence writers. Each caller receives its own mutable grid. In particular,
    different starts and avoidance corridors still get their original graphs.
    """
    maps = belief.cost_maps()
    t_mean, t_std, lethal, p_stuck = maps
    cache = getattr(belief, "_read_cache", None)
    key = ("planner.base_cost_grid", lam)
    if cache is not None and key in cache:
        cost = cache[key]
        count("planner.base_cost_grid.hit")
    else:
        # Preserve the legacy arithmetic order, including the failure charge.
        if belief.cfg.get("objective_mode")=="integrated":
            from .risk import exposure_per_cell
            cost = t_mean + belief.cfg.get("failure_cost_s",90.)*exposure_per_cell(p_stuck,belief.res,belief.cfg) + lam*t_std
        else:
            cost = t_mean + C_FAIL * p_stuck * 0.1 + lam * t_std
        cost = np.where(lethal, -1.0, cost)
        count("planner.base_cost_grid.built")
        if cache is not None:
            cache[key] = cost
    if avoid_mask is not None:
        cost = np.where(avoid_mask & (cost > 0), cost * avoid_penalty, cost)
        count("planner.avoid_cost_grid.built")
    else:
        cost = cost.copy()
    return maps, cost


def _search_grid(belief, start_xy, lam, avoid_mask, avoid_penalty, clear_radius, allow_start_exit=False):
    """Endpoint-independent part of plan_direct's grid; None for an excluded start."""
    layered=belief.cfg.get("route_contract")=="layered"
    if layered:
        origin=np.asarray(start_xy,float)
        half=(belief.N-1)*belief.res/2
        if origin.shape!=(2,) or not np.isfinite(origin).all() or (np.abs(origin)>half-2.).any():
            belief.last_search=dict(reason="invalid_or_border_start",start=list(start_xy))
            return None
    with span("planner.search.cost_grid"):
        maps, cost = _cost_grid(belief, lam, avoid_mask, avoid_penalty)
    t_mean = maps[0]
    s = belief.xy_to_ij(*start_xy)
    if layered:
        from .feasibility import layers
        physical,_,_=layers(belief)
        if physical[s]:
            belief.last_search=dict(reason="start_raw_geometry",cell=s)
            return None
    exclusion = getattr(belief, "mobility_exclusion", None)
    if exclusion is not None and exclusion[s] and not belief.cfg.get("route_contract")=="layered":
        return None
    rc = int(math.ceil(clear_radius / belief.res))
    y0, y1 = max(0, s[0] - rc), min(belief.N, s[0] + rc + 1)
    x0, x1 = max(0, s[1] - rc), min(belief.N, s[1] + rc + 1)
    sub = cost[y0:y1, x0:x1]
    relax=sub<0
    if belief.cfg.get("circular_start_relaxation",False):
        yy,xx=np.mgrid[y0:y1,x0:x1]
        relax &= np.hypot(yy-s[0],xx-s[1])*belief.res<=clear_radius
    if belief.cfg.get("shared_admissibility",False):
        from .feasibility import relax_search_start
        half=(belief.N-1)*belief.res/2
        if np.any(np.abs(start_xy)>half-2.):return None
        relax_search_start(belief,cost,t_mean,start_xy,allow_start_exit=allow_start_exit)
        if cost[s]<0:
            belief.last_search=dict(reason="start_planning_hazard",cell=s,allow_start_exit=allow_start_exit)
            return None
    else:
        cost[y0:y1, x0:x1] = np.where(relax,t_mean[y0:y1,x0:x1]*3.,sub)
    return maps, cost, s, exclusion


def _finish_grid(belief, cost, exclusion, start=None, allow_start_exit=False):
    start_cost=None if start is None else cost[start]
    if exclusion is not None:
        cost[exclusion] = -1.0
    if belief.cfg.get("route_contract")=="layered" and allow_start_exit and start_cost is not None and start_cost>=0:
        cost[start]=start_cost
    b = int(math.ceil(2.0 / belief.res))
    cost[:b, :] = -1.0; cost[-b:, :] = -1.0; cost[:, :b] = -1.0; cost[:, -b:] = -1.0
    return cost


@timed("planner.plan_many")
def plan_many(belief, start_xy, goals_xy, lam=0.0, avoid_mask=None, avoid_penalty=4.0, t_now=0.0,
              clear_radius=1.5, *, allow_start_exit=False):
    """plan_direct to many goals from one start with a single Dijkstra search.

    Every goal that leaves the shared cost grid unchanged is answered from one
    search; Dijkstra settles nodes in the same order whatever the stopping set,
    so costs and tracebacks equal the individual searches. Goals whose own
    endpoint relaxation would change the grid fall back to plan_direct.
    """
    goals_xy = list(goals_xy)
    if not goals_xy:
        return []
    if belief.cfg.get("geometry_contract",False):
        return [plan_direct(belief,start_xy,goal,lam,avoid_mask,avoid_penalty,t_now,clear_radius,allow_start_exit=allow_start_exit) for goal in goals_xy]
    prepared = _search_grid(belief, start_xy, lam, avoid_mask, avoid_penalty, clear_radius, allow_start_exit)
    if prepared is None:
        return [None] * len(goals_xy)
    maps, cost, s, exclusion = prepared
    out = [None] * len(goals_xy)
    shared, own = [], []
    for k, g_xy in enumerate(goals_xy):
        g = belief.xy_to_ij(*g_xy)
        if exclusion is not None and exclusion[g] and not (g==s and allow_start_exit and belief.cfg.get("route_contract")=="layered"):
            continue
        (own if cost[g] < 0 else shared).append((k, g))
    if shared:
        grid = _finish_grid(belief, cost, exclusion, s, allow_start_exit)
        mcp, cum = _mcp_search(grid, s, [g for _, g in shared], kind="goal_region_batch",
                               lam=lam, avoid_mask=avoid_mask)
        for k, g in shared:
            if not np.isfinite(cum[g]):
                continue
            path_ij = mcp.traceback(g)
            cm_tot, cs_tot, cm, cs = _path_cost(maps, path_ij, belief.res,belief.cfg)
            xy = np.array([belief.ij_to_xy(iy, ix) for iy, ix in path_ij])
            out[k] = Plan(path_ij=path_ij, path_xy=xy, cost=cm_tot, std=cs_tot, cell_cost=cm, cell_std=cs, t_commit=t_now)
    for k, _ in own:
        out[k] = plan_direct(belief, start_xy, goals_xy[k], lam=lam, avoid_mask=avoid_mask,
                             avoid_penalty=avoid_penalty, t_now=t_now, clear_radius=clear_radius, allow_start_exit=allow_start_exit)
    return out


@timed("planner.plan_path")
def plan_direct(belief, start_xy, goal_xy, lam=0.0, avoid_mask=None, avoid_penalty=4.0, t_now=0.0,
                clear_radius=1.5, *, allow_start_exit=False):
    """Minimum-cost path from start to goal on the belief map. Returns Plan or None."""
    belief.last_search=dict(reason="pending",start=list(start_xy),goal=list(goal_xy))
    log=al.get_logger()
    started=time.perf_counter() if log is not None else None
    if log is not None:
        log.event("plan_request","planner",start=list(start_xy),goal=list(goal_xy),
                  purpose=_SEARCH_PURPOSE.get() or "route",lam=lam)
    def finish(result):
        if belief.last_search.get("reason")=="pending":
            belief.last_search["reason"]="endpoint_or_border_rejected" if result is None else "found"
        if log is not None:
            log.event("plan_result","planner",found=result is not None,
                dur_ms=(time.perf_counter()-started)*1000,
                n_points=0 if result is None else len(result.path_xy),
                search=getattr(belief,"last_search",None))
        return result
    if belief.cfg.get("geometry_contract",False):
        return finish(_plan_connected(belief,start_xy,goal_xy,lam,avoid_mask,avoid_penalty,t_now,allow_start_exit))
    if belief.cfg.get("route_contract")=="layered":
        prepared=_search_grid(belief,start_xy,lam,avoid_mask,avoid_penalty,clear_radius,allow_start_exit)
        if prepared is None:
            return finish(None)
        maps,cost,s,exclusion=prepared
        g=belief.xy_to_ij(*goal_xy)
        if cost[g]<0:
            belief.last_search=dict(reason="goal_blocked",goal=list(goal_xy))
            return finish(None)
        _finish_grid(belief,cost,exclusion,s,allow_start_exit)
    else:
        with span('planner.search.cost_grid'):
            maps, cost = _cost_grid(belief, lam, avoid_mask, avoid_penalty)
        t_mean = maps[0]
        s = belief.xy_to_ij(*start_xy)
        g = belief.xy_to_ij(*goal_xy)
        exclusion = getattr(belief, "mobility_exclusion", None)
        if exclusion is not None and (exclusion[s] or exclusion[g]):
            return finish(None)  # Do not erase learned mobility exclusions at either endpoint.
        # the robot is standing on the start cell, so it is traversable whatever the map says
        rc = int(math.ceil(clear_radius / belief.res))
        y0, y1 = max(0, s[0] - rc), min(belief.N, s[0] + rc + 1)
        x0, x1 = max(0, s[1] - rc), min(belief.N, s[1] + rc + 1)
        sub = cost[y0:y1, x0:x1]
        relax=sub<0
        if belief.cfg.get("circular_start_relaxation",False):
            yy,xx=np.mgrid[y0:y1,x0:x1]
            relax &= np.hypot(yy-s[0],xx-s[1])*belief.res<=clear_radius
        if belief.cfg.get("shared_admissibility",False):
            from .feasibility import relax_search_start
            half=(belief.N-1)*belief.res/2
            if np.any(np.abs(start_xy)>half-2.):return finish(None)
            relax_search_start(belief,cost,t_mean,start_xy,allow_start_exit=allow_start_exit)
            if cost[s]<0 or cost[g]<0:return finish(None)
        else:
            cost[y0:y1, x0:x1] = np.where(relax,t_mean[y0:y1,x0:x1]*3.,sub)
        if cost[g] < 0 and not belief.cfg.get("shared_admissibility",False):
            cost[g] = t_mean[g] * 3.0
        if exclusion is not None:
            cost[exclusion] = -1.0  # Endpoint relaxation must never reopen this memory.
        # the outer two metres of the map are out of bounds for the mission
        b = int(math.ceil(2.0 / belief.res))
        cost[:b, :] = -1.0; cost[-b:, :] = -1.0; cost[:, :b] = -1.0; cost[:, -b:] = -1.0
    mcp, cum = _mcp_search(cost, s, [g], kind="direct", lam=lam, avoid_mask=avoid_mask)
    if not np.isfinite(cum[g]):
        belief.last_search=dict(reason="no_graph_route",start=list(start_xy),goal=list(goal_xy))
        return finish(None)
    belief.last_search=dict(reason="found",start=list(start_xy),goal=list(goal_xy))
    with span('planner.search.traceback_moments'):
        path_ij = mcp.traceback(g)
        cm_tot, cs_tot, cm, cs = _path_cost(maps, path_ij, belief.res,belief.cfg)
        xy = np.array([belief.ij_to_xy(iy, ix) for iy, ix in path_ij])
    return finish(Plan(path_ij=path_ij, path_xy=xy, cost=cm_tot, std=cs_tot, cell_cost=cm, cell_std=cs, t_commit=t_now))


def stuck_term(p_soft_cells, p_level_high, window=5):
    """Path-level probability of bogging down: soft sand comes in patches, so we use the
    largest *windowed mean* of P(soft) along the path (not the max of single cells, which a
    single noisy classifier report would dominate) times P(the patch is soft enough to bog)."""
    if len(p_soft_cells) == 0:
        return 0.0
    from scipy.ndimage import uniform_filter1d
    sm = uniform_filter1d(np.asarray(p_soft_cells, float), size=window, mode="nearest")
    return float(sm.max() * p_level_high)


def local_stuck_term(probability, window=5):
    """Legacy window surrogate with local severity, avoiding map-wide coupling."""
    return stuck_term(probability,1.,window)


def integrated_path_components(belief,path_xy):
    from .risk import vertex_weights,components
    maps = belief.cost_maps()
    iy,ix,_,_ = _path_projection(belief,path_xy)
    return components(maps[0][iy,ix],maps[1][iy,ix],maps[3][iy,ix],
                      vertex_weights(path_xy,belief.res),belief.res,belief.cfg)


def record_blocking_detail(belief,path_xy,iy,ix,dist,lethal,skip_m):
    if not getattr(belief,"diagnostics",False):
        return
    with span("diagnostics.block_provenance"):
        blocked = lethal[iy,ix] & (dist > max(skip_m,1e-9))
        if not blocked.any():
            belief.last_path_screen = dict(blocked=False,skip_m=skip_m)
            return
        j = int(np.flatnonzero(blocked)[0]); y,x = int(iy[j]),int(ix[j])
        pl = belief.p_lethal_slope()
        obstacles = belief.measured_obstacles()
        sources = set()
        for dy in range(-2,3):
            for dx in range(-2,3):
                if abs(dx)+abs(dy)>2: continue
                yy,xx=y+dy,x+dx
                if not (0<=yy<belief.N and 0<=xx<belief.N): continue
                if pl[yy,xx]>.5: sources.add("slope_or_negative_obstacle")
                if obstacles[yy,xx]: sources.add("measured_positive_relief")
                if belief.mobility_exclusion[yy,xx]: sources.add("inferred_mobility_exclusion")
        belief.last_path_screen = dict(blocked=True,index=j,cell=[y,x],xy=path_xy[j].tolist(),
            distance_m=float(dist[j]),skip_m=skip_m,sources=sorted(sources),
            raw_slope_probability=float(pl[y,x]),observed=bool(belief.n_obs[y,x]>0),
            note="First blocked centreline cell after inflation; no evaluator truth or swept-footprint proof.")


def _path_projection(belief, path_xy):
    """Exact reusable cell sampling and segment lengths for one read cycle.

    Keys include array contents, so reused views and in-place path edits cannot
    accidentally select a stale projection. No scored costs or diagnostic side
    effects are cached. Call a belief map read first to observe invalidation.
    """
    cache = getattr(belief, "_read_cache", None)
    key = None
    if cache is not None:
        key = ("planner.path_projection", path_xy.shape, path_xy.dtype.str, path_xy.tobytes())
        if key in cache:
            count("planner.path_projection.hit")
            return cache[key]
    half = (belief.N - 1) * belief.res / 2
    ix = np.clip(np.round((path_xy[:, 0] + half) / belief.res).astype(int), 0, belief.N - 1)
    iy = np.clip(np.round((path_xy[:, 1] + half) / belief.res).astype(int), 0, belief.N - 1)
    if len(path_xy) > 1:
        seg = np.hypot(np.diff(path_xy[:, 0]), np.diff(path_xy[:, 1]))
        steps = np.concatenate([[0.0], seg / belief.res])
        dist = np.concatenate([[0.0], np.cumsum(seg)])
    else:
        steps = np.zeros(1); dist = np.zeros(1)
    result = iy, ix, steps, dist
    count("planner.path_projection.built")
    if cache is not None:
        cache[key] = result
    return result


@timed("planner.evaluate_path")
def evaluate_path(belief, path_xy, skip_block_m=0.0, stuck=True):
    """Expected cost, std and stuck probability of following path_xy under the current belief.
    Stuck probability is treated as one common cause along the path (windowed max of P(soft)
    times P(level > 0.85)), which avoids over-counting correlated cells; its Bernoulli variance
    is included in the std. Impassable cells within the first `skip_block_m` metres are not
    counted as blocking (the robot is already there; planning clears the same radius).
    Returns (mean, std, p_stuck, blocked)."""
    if path_xy is None or len(path_xy) == 0:
        return 0.0, 0.0, 0.0, False
    with span("planner.evaluate.map_access"):
        t_mean, t_std, lethal, p_stuck = belief.cost_maps()
    with span('planner.evaluate.moments_risk'):
        iy, ix, steps, dist = _path_projection(belief, path_xy)
        cm = (t_mean[iy, ix] * steps).sum()
        var = ((t_std[iy, ix] * steps) ** 2).sum() * (3.0 / belief.res)
        ps = stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85)) if stuck else 0.0
        blocked = bool((lethal[iy, ix] & (dist > max(skip_block_m, 1e-9))).any())
        record_blocking_detail(belief,path_xy,iy,ix,dist,lethal,skip_block_m)
        mean = cm + ps * C_FAIL
        std = math.sqrt(var + ps * (1 - ps) * C_FAIL ** 2)
        if getattr(belief,"adaptive",None) is not None or belief.cfg.get("omr_local_revision_cost",False):
            ps = local_stuck_term(p_stuck[iy,ix]) if stuck else 0.
            mean = cm + ps*C_FAIL
            std = math.sqrt(var+ps*(1-ps)*C_FAIL**2)
        if belief.cfg.get("objective_mode")=="integrated":
            from .risk import vertex_weights,components
            prob = p_stuck[iy,ix] if stuck else np.zeros(len(ix))
            value = components(t_mean[iy,ix],t_std[iy,ix],prob,vertex_weights(path_xy,belief.res),belief.res,belief.cfg)
            mean,std,ps = value["mean"],value["std"],value["risk"]
        return float(mean), float(std), ps, blocked


@timed("planner.path_blocked")
def path_blocked(belief,path_xy,skip_block_m=0.0):
    """Same boolean as evaluate_path, without computing unused time moments."""
    if path_xy is None or len(path_xy)==0:return False
    with span("planner.blocked.map_access"):
        lethal=belief.lethal_mask()
    with span('planner.blocked.sample_check'):
        iy, ix, _, dist = _path_projection(belief, path_xy)
        record_blocking_detail(belief,path_xy,iy,ix,dist,lethal,skip_block_m)
        return bool((lethal[iy,ix] & (dist>max(skip_block_m,1e-9))).any())


def corridor_mask(belief, path_xy, radius=3.0):
    N = belief.N
    m = np.zeros((N, N), dtype=bool)
    half = (N - 1) * belief.res / 2
    for x, y in path_xy:
        iy, ix = belief.xy_to_ij(x, y)
        rc = int(math.ceil(radius / belief.res))
        m[max(0, iy - rc):iy + rc + 1, max(0, ix - rc):ix + rc + 1] = True
    return m


def alternative_from(belief, plan, idx, goal_xy, lam=0.0, radius=3.0, t_now=0.0):
    """Best route to the goal from path point idx that stays out of the committed corridor ahead."""
    ahead = plan.path_xy[idx + 4:]          # allow leaving the corridor over the first 2 m
    if len(ahead) < 4:
        return None
    avoid = corridor_mask(belief, ahead, radius)
    with search_purpose(_SEARCH_PURPOSE.get() or "supervisor_return_alternative"):
        alt = plan_path(belief, tuple(plan.path_xy[idx]), goal_xy, lam=lam, avoid_mask=avoid, t_now=t_now)
    return alt


@timed("planner.compute_decision_points")
def compute_decision_points(belief, plan, goal_xy, lam=0.0, spacing_m=8.0, max_ratio=2.5, t_now=0.0):
    """Decision points every `spacing_m` along the path where an alternative exists whose
    expected cost is at most `max_ratio` x the committed cost from that point."""
    pts = []
    step = max(1, int(spacing_m / belief.res))      # 8 m axial; more physical distance on diagonals
    M = len(plan.path_ij)
    for idx in range(0, M - 2 * step, step):
        with search_purpose("decision_point_discovery"):
            alt = alternative_from(belief, plan, idx, goal_xy, lam=lam, t_now=t_now)
        if alt is None:
            continue
        ahead_cost = float(plan.cell_cost[idx:].sum())
        ahead_std = float(np.sqrt((plan.cell_std[idx:] ** 2).sum()) * math.sqrt(3.0 / belief.res))
        if belief.cfg.get("objective_mode")=="integrated":
            ahead_cost,ahead_std,_,_=evaluate_path(belief,plan.path_xy[idx:])
        if alt.cost <= max_ratio * ahead_cost:
            pts.append(DecisionPoint(index=idx, xy=tuple(plan.path_xy[idx]), alt_path_xy=alt.path_xy,
                                     alt_cost=alt.cost, alt_std=alt.std, ahead_cost=ahead_cost, ahead_std=ahead_std))
    plan.decision_points = pts
    return pts


# ----------------------------------------------------------------------------- local tracker
class PurePursuit:
    def __init__(self, lookahead=2.2, v_max=2.0, w_max=1.3, goal_tol=1.5, a_brake=1.2):
        self.L, self.v_max, self.w_max, self.goal_tol = lookahead, v_max, w_max, goal_tol
        self.a_brake = a_brake
        self.idx = 0
        self.last_stop_reason = None
        self.turn_tilt_deg = math.inf
        self.turn_no_progress_s = 0.

    def reset(self):
        self.idx = 0
        self.last_stop_reason = None

    def observe_turn(self, proprio, previous_command, dt):
        """Track measured rotation of ordinary pivots in the near-field mode."""
        self.turn_tilt_deg = math.degrees(np.max(np.abs((proprio["roll"], proprio["pitch"]))))
        v, w = previous_command
        if abs(v) <= 1e-6 and abs(w) > .1:
            rate = math.copysign(1., w)*proprio["yaw_rate"]
            self.turn_no_progress_s = 0. if rate >= .08 else self.turn_no_progress_s+dt
        elif abs(v) > .1 and math.copysign(1., v)*proprio["v"] >= .05:
            self.turn_no_progress_s = 0.
        # Waiting and recommitting a route do not count as measured progress.

    @timed("tracker.step")
    def step(self, pose, path_xy, belief=None, speed_scale=1.0, reverse_ok=False):
        self.last_stop_reason = None
        x, y, yaw = pose
        if path_xy is None or len(path_xy) == 0:
            self.last_stop_reason = "no_path"
            return 0.0, 0.0, 0
        # nearest point, searching forward from the last index (with a little backtracking)
        lo = max(0, self.idx - 5)
        hi = min(len(path_xy), self.idx + 40)
        d = np.hypot(path_xy[lo:hi, 0] - x, path_xy[lo:hi, 1] - y)
        self.idx = lo + int(np.argmin(d))
        # lookahead target; pull it back toward the path when the straight line to it (which is
        # what pure pursuit actually drives) crosses likely-lethal cells (corner cutting at a gap)
        tgt = self.idx
        while tgt < len(path_xy) - 1 and np.hypot(path_xy[tgt, 0] - x, path_xy[tgt, 1] - y) < self.L:
            tgt += 1
        if belief is not None and belief.cfg.get("route_contract")!="layered":
            pleth = belief.p_lethal_slope()
            obstacle = belief.measured_obstacles() if hasattr(belief,"measured_obstacles") else np.zeros_like(pleth,dtype=bool)
            exclusion = getattr(belief,"mobility_exclusion",np.zeros_like(pleth,dtype=bool))
            half = (belief.N - 1) * belief.res / 2
            while tgt > self.idx + 1:
                tx, ty = path_xy[tgt]
                n = max(2, int(np.hypot(tx - x, ty - y) / (0.5 * belief.res)))
                sx = np.linspace(x, tx, n); sy = np.linspace(y, ty, n)
                ix = np.clip(np.round((sx + half) / belief.res).astype(int), 0, belief.N - 1)
                iy = np.clip(np.round((sy + half) / belief.res).astype(int), 0, belief.N - 1)
                if pleth[iy, ix].max() < 0.3 and not (exclusion[iy,ix] | obstacle[iy,ix]).any():
                    break
                tgt -= 1
            # Check the actual pursuit chord, not only the discrete route.
            # The origin is excluded because a vehicle must be able to leave
            # a cell that changed belief underneath it.
            tx,ty=path_xy[tgt]
            n=max(2,int(np.hypot(tx-x,ty-y)/(.5*belief.res))+1)
            sx=np.linspace(x,tx,n)[1:];sy=np.linspace(y,ty,n)[1:]
            ix=np.clip(np.round((sx+half)/belief.res).astype(int),0,belief.N-1)
            iy=np.clip(np.round((sy+half)/belief.res).astype(int),0,belief.N-1)
            if (exclusion[iy,ix] | obstacle[iy,ix]).any():
                self.last_stop_reason = "avoidance_chord" if exclusion[iy,ix].any() else "obstacle_chord"
                return 0.0,0.0,self.idx
        if belief is not None and belief.cfg.get("shared_admissibility",False):
            from .feasibility import screen_path
            while tgt>self.idx and not screen_path(belief,path_xy[tgt:tgt+1],pose,allow_start_exit=True).ok:tgt-=1
            screen=screen_path(belief,path_xy[tgt:tgt+1],pose,allow_start_exit=True)
            if not screen.ok:
                self.last_stop_reason="shared_"+screen.reason
                return 0.,0.,self.idx
        tx, ty = path_xy[tgt]
        dist_goal = np.hypot(path_xy[-1, 0] - x, path_xy[-1, 1] - y)
        err = math.atan2(ty - y, tx - x) - yaw
        err = (err + math.pi) % (2 * math.pi) - math.pi
        if reverse_ok and abs(err) > 2.0:     # target is behind us: back up along the driven path
            err_rev = (err + math.pi + math.pi) % (2 * math.pi) - math.pi
            Ld = max(0.5, math.hypot(tx - x, ty - y))
            v = -0.8 * speed_scale                 # reverse along the driven (known) path
            w = float(np.clip(abs(v) * 2.0 * math.sin(err_rev) / Ld, -self.w_max, self.w_max))
            return v, w, self.idx
        if abs(err) > 1.0:                    # turn in place first
            from .configuration import enabled
            if belief is not None and enabled(belief.cfg,"checked_turns"):
                from .control import FootprintValidator
                nearfield_turn = not reverse_ok and belief.cfg.get("turn_unknown_policy")=="nearfield_prior"
                if nearfield_turn and self.turn_no_progress_s+1e-9>=belief.cfg.get("decision_interval_s",1.):
                    self.last_stop_reason = "turn_no_progress"
                    return 0.0, 0.0, self.idx
                validator=FootprintValidator(belief,dict(belief.cfg,footprint_margin_m=0.) if belief.cfg.get("geometry_contract",False) else belief.cfg,include_exclusion=False)
                states=validator.rollout(pose,np.tile([0.,np.clip(2*err,-self.w_max,self.w_max)],(10,1)),.1)
                if not validator.valid(states,observed_rotation=True,
                                       allow_nearfield_prior=nearfield_turn and self.turn_tilt_deg<8.)[0]:
                    self.last_stop_reason="rotation_unverified_or_blocked"
                    return 0.,0.,self.idx
                return 0.,float(np.clip(2*err,-self.w_max,self.w_max)),self.idx
            return 0.05, float(np.clip(2.0 * err, -self.w_max, self.w_max)), self.idx
        Ld = max(0.5, math.hypot(tx - x, ty - y))
        curv = 2.0 * math.sin(err) / Ld
        v = self.v_max * speed_scale * (1.0 - 0.6 * abs(err))
        if belief is not None:
            iy, ix = belief.xy_to_ij(tx, ty)
            belief.refresh()
            slope = belief.slope[iy, ix]
            v *= float(np.clip(1.0 - (slope - 15.0) / 25.0, 0.45, 1.0))
            # never outdrive the verified map: be able to stop before unobserved / likely-lethal cells
            d_u, d_l = belief.horizon_along(path_xy[self.idx:self.idx + 40],start_xy=pose[:2])
            if d_l < 2.2:
                v = 0.0                           # hard stop: do not drive onto likely-lethal ground
                self.last_stop_reason = "lethal_horizon"
            else:
                v = min(v, max(0.3, math.sqrt(2.0 * self.a_brake * max(d_l - 2.0, 0.0))))
                v = min(v, max(0.3, 0.5 * (d_u - 1.5)))      # creep toward a sensor shadow (blind crest / dip)
        v = min(v, max(0.4, 0.8 * dist_goal))
        w = float(np.clip(v * curv, -self.w_max, self.w_max))
        return float(v), w, self.idx


class MPPITracker:
    """Sampling-based MPC (MPPI, Williams et al. 2017) on a unicycle model with map costs.
    Numpy implementation; kept as an alternative local planner."""

    def __init__(self, K=256, T=20, dt=0.1, v_max=2.0, w_max=1.3, lam=1.0, sigma=(0.5, 0.8), seed=0):
        self.K, self.T, self.dt, self.v_max, self.w_max, self.lam = K, T, dt, v_max, w_max, lam
        self.sigma = np.array(sigma)
        self.rng = np.random.default_rng(seed)
        self.u = np.zeros((T, 2))
        self.u[:, 0] = 0.5 * v_max
        self.idx = 0

    def reset(self):
        self.u[:] = 0
        self.u[:, 0] = 0.5 * self.v_max
        self.idx = 0

    def step(self, pose, path_xy, belief, speed_scale=1.0):
        x, y, yaw = pose
        d = np.hypot(path_xy[:, 0] - x, path_xy[:, 1] - y)
        self.idx = int(np.argmin(d))
        look = min(len(path_xy) - 1, self.idx + int(3.0 / 0.5))
        tgt = path_xy[look]
        eps = self.rng.normal(size=(self.K, self.T, 2)) * self.sigma
        U = np.clip(self.u[None] + eps, [-0.3 * self.v_max, -self.w_max], [self.v_max * speed_scale, self.w_max])
        X = np.zeros((self.K, self.T + 1, 3)); X[:, 0] = pose
        cost = np.zeros(self.K)
        t_mean, t_std, lethal, _ = belief.cost_maps()
        for t in range(self.T):
            v, w = U[:, t, 0], U[:, t, 1]
            X[:, t + 1, 0] = X[:, t, 0] + v * np.cos(X[:, t, 2]) * self.dt
            X[:, t + 1, 1] = X[:, t, 1] + v * np.sin(X[:, t, 2]) * self.dt
            X[:, t + 1, 2] = X[:, t, 2] + w * self.dt
            half = (belief.N - 1) * belief.res / 2
            ix = np.clip(np.round((X[:, t + 1, 0] + half) / belief.res).astype(int), 0, belief.N - 1)
            iy = np.clip(np.round((X[:, t + 1, 1] + half) / belief.res).astype(int), 0, belief.N - 1)
            cost += 2.0 * (t_mean[iy, ix] + 0.5 * t_std[iy, ix]) + 50.0 * lethal[iy, ix]
            # stay near the path
            dd = np.min(np.hypot(path_xy[None, self.idx:look + 1, 0] - X[:, t + 1, 0:1],
                                 path_xy[None, self.idx:look + 1, 1] - X[:, t + 1, 1:2]), axis=1)
            cost += 0.5 * dd ** 2
        cost += 2.0 * np.hypot(X[:, -1, 0] - tgt[0], X[:, -1, 1] - tgt[1])
        cost += 0.1 * np.sum((U[:, :, 1]) ** 2, axis=1)
        wts = np.exp(-(cost - cost.min()) / self.lam)
        wts /= wts.sum()
        self.u = np.einsum("k,ktj->tj", wts, U)
        v, w = self.u[0]
        self.u = np.roll(self.u, -1, axis=0); self.u[-1] = self.u[-2]
        return float(v), float(w), self.idx


def _plan_connected(belief,start_xy,goal_xy,lam,avoid_mask,avoid_penalty,t_now,allow_start_exit):
    """Plan from the continuous pose through exact, never-reopened grid nodes."""
    from .feasibility import connector_options,screen_path
    maps,cost=_cost_grid(belief,lam,avoid_mask,avoid_penalty)
    border=int(math.ceil(2./belief.res));cost[:border]=-1.;cost[-border:]=-1.;cost[:,:border]=-1.;cost[:,-border:]=-1.
    actual=getattr(belief,"execution_pose",None)
    yaw=(actual[2] if actual is not None and allow_start_exit and np.linalg.norm(np.asarray(actual[:2])-start_xy)<.05 else None)
    starts=connector_options(belief,start_xy,cost,incoming_yaw=yaw,allow_start_exit=allow_start_exit)
    goals=connector_options(belief,goal_xy,cost,goal=True)
    if not starts or not goals:
        belief.last_search=dict(reason="no_start_connector" if not starts else "no_goal_connector",start=list(start_xy),goal=list(goal_xy))
        return None
    # Prefer the cheapest validated local connection. Retry another component
    # only if that connection cannot reach any validated goal connector.
    for _,start,prefix in starts:
        mcp,cumulative=_mcp_search(cost,start,[x[1] for x in goals],kind="continuous_connector",lam=lam,avoid_mask=avoid_mask)
        ranked=sorted((float(cumulative[g])+length/belief.v_max,j,g,suffix)
                      for j,(length,g,suffix) in enumerate(goals) if np.isfinite(cumulative[g]))
        for _,_,goal,suffix in ranked:
            ij=mcp.traceback(goal);grid=np.array([belief.ij_to_xy(*cell) for cell in ij])
            xy=np.vstack([prefix[:1],grid,suffix[-1:]])
            xy=xy[np.r_[True,np.linalg.norm(np.diff(xy,axis=0),axis=1)>1e-10]]
            if not screen_path(belief,xy,start_xy,allow_start_exit=allow_start_exit,goal_xy=goal_xy).ok:continue
            path_ij=[belief.xy_to_ij(*point) for point in xy]
            mean,std,cm,cs=_path_cost(maps,path_ij,belief.res,belief.cfg,path_xy=xy)
            belief.last_search=dict(reason="found_connected",start=list(start_xy),goal=list(goal_xy),connector_node=list(start))
            return Plan(path_ij,xy,mean,std,cm,cs,t_commit=t_now)
    belief.last_search=dict(reason="no_connected_route",start=list(start_xy),goal=list(goal_xy))
    return None
