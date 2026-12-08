"""Explicit bindings to the teammate's schema-v1 writer; no guessed hooks.

The schema is extended with mobility events, an exact policy_called flag,
per-channel freshness, and an evaluator-only truth payload. Source attribution
is recorded in docs/INTEGRATION.md and docs/INTEGRATION_MANIFEST.json.
"""
from contextlib import contextmanager
from . import actionlog as al


@contextmanager
def logging(path=None,meta=None,levels=("E","T","P")):
    if path is None:
        yield None
        return
    previous=al.get_logger()
    log=al.ActionLog(path,meta,levels=levels)
    if log.n_errors:
        log.close()
        raise OSError(f"Could not create action log: {path}")
    al.set_logger(log)
    try:
        yield log
    except BaseException as error:
        log.close(software_error=type(error).__name__,message=str(error))
        raise
    finally:
        log.close()
        al.set_logger(previous)
    if log.n_errors:
        raise OSError(f"Action log reported {log.n_errors} errors: {path}")


def monitor_sample(m,t,armed):
    log=al.get_logger()
    if log is None:return
    fresh=m.updated_this_tick
    log.event("monitor","monitor",lvl="T",armed=armed,
        **{f"z_{c}":m.last[f"z_{c}"] if fresh[c] else None for c in ("slip","att","map")},
        **{f"S_{c}":getattr(m,"c_"+c).S for c in ("slip","att","map")},
        **{f"h_{c}":getattr(m,"c_"+c).h for c in ("slip","att","map")},
        updated=dict(fresh),commit_epoch=m.commit_count,
        map_reference_t=getattr(m,"map_reference_time",None),
        t_commit=None if m.assump is None else m.assump.t_commit)


def commit(plan,reason,version):
    log=al.get_logger()
    if log is None:return
    path=plan.path_xy
    detail=dict(path_start=path[0].tolist(),path_end=path[-1].tolist()) if len(path) else {}
    if log.wants("T"):
        detail["path_xy"]=path.tolist()
    log.event("commit","supervisor",kind=plan.kind,reason=reason,plan_id=version,
        n_points=len(plan.path_xy),cost_mean=plan.cost,cost_std=plan.std,
        **detail)
