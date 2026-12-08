"""Bounded, passive failure-query evidence; not a physics/RNG checkpoint.

Copies at most two belief states (first critical tick and terminal failure).
No sensor method is called. Files are written only for an unsuccessful or
unsafe mission. Loading NPZ uses allow_pickle=False.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import numpy as np

_ACTIVE = ContextVar("failure_capture", default=None)
FIELDS = ("failed_exclusion","failed_cost","failed_written","local_revision_slip","local_revision_weight","local_revision_time","w_sum", "wh_sum", "wh2_sum", "n_obs", "a_soft", "a_firm", "L_grid", "L_post",
          "h_mean", "h_std", "h_upper", "slope", "slope_std", "slope_conf", "slope_floor",
          "geometry_slope", "rough", "neg_obstacle", "mobility_exclusion", "mobility_extent", "slope_floor_time")


class FailureCapture:
    def __init__(self, prefix, raw_lidar_cells=()):
        self.prefix = Path(prefix)
        self.slots = {}
        if len(raw_lidar_cells)>8 or any(len(cell)!=2 or any(type(x) is not int or x<0 for x in cell) for cell in raw_lidar_cells):
            raise ValueError("Use at most eight nonnegative IY,IX raw LiDAR target cells")
        self.raw_lidar = {tuple(cell):[] for cell in raw_lidar_cells}
        self.raw_drops = {tuple(cell):0 for cell in raw_lidar_cells}

    def observe_lidar(self, points, origin, now, belief):
        """Copy selected existing sensor returns only; never request another scan.

        Each target keeps at most 65,536 (time,z,weight) rows. Weights match
        BeliefMap.update_lidar, allowing exact accumulated-statistics checks.
        """
        if not self.raw_lidar or not len(points):return
        half=(belief.N-1)*belief.res/2
        ij=np.rint((points[:,:2]+half)/belief.res).astype(int)
        for (iy,ix),rows in self.raw_lidar.items():
            hits=points[(ij[:,0]==ix)&(ij[:,1]==iy)]
            weights=1/(.03+.006*np.linalg.norm(hits-origin,axis=1))**2
            room=max(0,65536-len(rows))
            rows.extend((float(now),float(p[2]),float(w)) for p,w in zip(hits[:room],weights[:room]))
            self.raw_drops[(iy,ix)]+=max(0,len(hits)-room)

    def capture(self, reason, belief, strategy, recovery, **tick):
        if reason not in ("first_critical","terminal"):raise ValueError("Unknown failure capture slot")
        if reason == "first_critical" and reason in self.slots:
            return
        from .actionlog import to_jsonable
        arrays = {k: getattr(belief, k).copy() for k in FIELDS
                  if isinstance(getattr(belief, k, None), np.ndarray)}
        for (iy,ix),rows in self.raw_lidar.items():
            arrays[f"lidar.{iy}.{ix}"]=np.asarray(rows,float).reshape(-1,3)
        # Derived reads are deliberately absent: preserve the actual cache and
        # refresh timing, including a dirty derived layer at the failing tick.
        for name in ("adaptive", "hypotheses"):
            obj = getattr(belief, name, None)
            if obj is not None:
                for key, value in vars(obj).items():
                    if isinstance(value, np.ndarray):arrays[f"{name}.{key}"] = value.copy()
        patches=[]
        if belief.hypotheses is not None:
            for i,patch in enumerate(belief.hypotheses.patches):
                key=f"patch.{i}"
                arrays[key]=patch.support.copy()
                patches.append(dict(source=patch.source,time_s=patch.time_s,pose=patch.pose,
                                    bounds=patch.bounds,target=patch.target,key=key))
        plan = strategy.plan
        if plan is not None:arrays["path_xy"] = plan.path_xy.copy()
        monitor=getattr(strategy,"monitor",None)
        if monitor is not None and monitor.assump is not None:
            for name,value in vars(monitor.assump).items():
                if isinstance(value,np.ndarray):arrays["assumptions."+name]=value.copy()
        meta = dict(schema=1, reason=reason, N=belief.N, res=belief.res, cfg=belief.cfg,v_max=belief.v_max,
                    map_type=type(belief).__name__,
                    dirty=belief._dirty, evidence_time=getattr(belief,"evidence_time",None),
                    level_n=belief.level_n,patches=patches,goal_xy=list(strategy.goal),
                    mechanisms=belief.mechanism_counts,failed_departures=belief.failed_departures,
                    tick=tick, mobility=recovery.snapshot(), history=recovery.history,
                    decision=getattr(strategy.last_decision,"detail",None),
                    search=getattr(belief,"last_search",None),
                    admission=getattr(belief,"last_path_screen",None),
                    plan_kind=None if plan is None else plan.kind,
                    monitor=None if monitor is None else dict(last=monitor.last,
                        updated=monitor.updated_this_tick,commit_epoch=monitor.commit_count,
                        qualified_slip_ema=monitor.qualified_slip_ema,own_write_pairs=len(monitor.own_writes)),
                    scope="frozen belief query; not simulator restoration")
        meta["raw_lidar"]={"columns":["time_s","z_m","weight"],
            "targets":[dict(cell=list(cell),retained=len(rows),dropped=self.raw_drops[cell])
                       for cell,rows in self.raw_lidar.items()]}
        self.slots[reason] = (arrays, to_jsonable(meta))

    def finish(self, result):
        if result["safe_success"]:return []
        from .calibration import write_json
        files = []
        for reason, (arrays, meta) in self.slots.items():
            path = Path(f"{self.prefix}_{reason}.npz")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            write_json(path.with_suffix(".json"), meta)
            files.append(str(path))
        return files


@contextmanager
def capturing(prefix=None, raw_lidar_cells=()):
    capture = None if prefix is None else FailureCapture(prefix,raw_lidar_cells)
    token = _ACTIVE.set(capture)
    try:yield capture
    finally:_ACTIVE.reset(token)


def current():
    return _ACTIVE.get()


def load_query(path):
    """Restore a sensor belief for offline admission/search queries only."""
    from .mapping import BeliefMap
    from .traction import PatchHypothesis
    path=Path(path)
    meta=json.loads(path.with_suffix(".json").read_text())
    if meta["schema"]!=1:raise ValueError("Unsupported failure snapshot")
    if meta.get("map_type")!="BeliefMap":
        raise ValueError("Offline restoration currently supports ordinary sensor BeliefMap only; inspect this privileged-map NPZ directly")
    cfg=meta["cfg"]
    kwargs={k:cfg[k] for k in ("prior_soft","prior_strength","soft_prior_level") if k in cfg}
    kwargs.update(prior_slope_deg=cfg.get("prior_slope_deg",6.),prior_slope_std=cfg.get("prior_slope_std",12.))
    b=BeliefMap(meta["N"],meta["res"],v_max=meta["v_max"],cfg=cfg,**kwargs)
    with np.load(path,allow_pickle=False) as arrays:
        for key in arrays.files:
            if key in FIELDS:setattr(b,key,arrays[key].copy())
            elif key.startswith("adaptive.") and b.adaptive is not None:
                setattr(b.adaptive,key.split(".",1)[1],arrays[key].copy())
        if b.adaptive is not None:
            b.adaptive.a,b.adaptive.b=b.a_soft,b.a_firm
            b.adaptive._distribution_cache=None;b.adaptive._distribution_token=None
        if b.hypotheses is not None:
            b.hypotheses.patches=[PatchHypothesis(p["source"],p["time_s"],tuple(p["pose"]),
                tuple(p["bounds"]),arrays[p["key"]].copy(),p["target"]) for p in meta["patches"]]
            b.hypotheses._grid=None;b.hypotheses._target_grids={}
        path_xy=arrays["path_xy"].copy() if "path_xy" in arrays else None
    b.mechanism_counts=meta.get("mechanisms",{})
    b.failed_departures=meta.get("failed_departures",[])
    b._nearest_observed_height=None
    b._dirty=meta["dirty"];b.evidence_time=meta["evidence_time"];b.level_n=meta["level_n"]
    return b,meta,path_xy


def main(argv=None):
    import argparse
    from dataclasses import asdict
    from .feasibility import screen_path
    from .planner import plan_path
    from .calibration import write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",help="Saved *_terminal.npz or *_first_critical.npz")
    parser.add_argument("--out",required=True)
    args=parser.parse_args(argv)
    belief,meta,path=load_query(args.snapshot)
    start=meta["tick"]["pre_pose"][:2];goal=meta["goal_xy"]
    screen=None if path is None else asdict(screen_path(belief,path,start,allow_start_exit=True,goal_xy=goal))
    plan=plan_path(belief,start,goal,allow_start_exit=True)
    write_json(args.out,dict(snapshot=args.snapshot,start=start,goal=goal,stored_path_screen=screen,
                            search=getattr(belief,"last_search",None),found=plan is not None,
                            scope=meta["scope"]))
    return 0


if __name__=="__main__":raise SystemExit(main())
