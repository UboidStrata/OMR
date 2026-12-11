"""Deterministic finite-pool design and Gaussian-process expected improvement.

This is a small development search, not a new optimizer or a reliability proof.
All candidates receive the same complete cases and full mission deadline.
"""
import itertools
import math
from collections import defaultdict
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr
from .calibration import digest
from .energy import KNOWN_WORK_MODELS

GRID = {"lam_plan": [0.,.35,.7,1.4], "lam": [0.,.35,.7,1.4],
        "turn_cost_s": [3.,6.,9.], "cooldown_s": [1.,2.,4.],
        "switch_margin_s": [1.5,3.,6.]}


def pool(grid=None):
    grid = GRID if grid is None else grid
    if not grid or any(not values or len(set(values))!=len(values) for values in grid.values()):
        raise ValueError("Grid dimensions must be nonempty and unique")
    keys = sorted(grid)
    return [dict(id=digest(values)[:16], values=values)
            for values in (dict(zip(keys,items)) for items in itertools.product(*(grid[k] for k in keys)))]


def features(candidates):
    if not candidates:
        raise ValueError("Empty candidate pool")
    keys=sorted(candidates[0]["values"])
    matrix=np.array([[x["values"][k] for k in keys] for x in candidates],float)
    if not np.isfinite(matrix).all():raise ValueError("Nonfinite candidate")
    return (matrix-matrix.min(axis=0))/np.maximum(np.ptp(matrix,axis=0),1e-12)


def covering_order(candidates, controls=(), limit=None):
    """Farthest-point design; ties follow canonical candidate ID order."""
    x=features(candidates)
    chosen=[]
    for values in controls:
        if values in [c["values"] for c in candidates]:
            index=next(i for i,c in enumerate(candidates) if c["values"]==values)
            if index not in chosen:chosen.append(index)
    if not chosen:
        chosen=[int(np.argmin(np.sum((x-.5)**2,axis=1)))]
    remaining=set(range(len(candidates)))-set(chosen)
    while remaining:
        if limit is not None and len(chosen)>=limit:break
        ordered=sorted(remaining,key=lambda i:candidates[i]["id"])
        dist=np.min(np.sum((x[ordered,None,:]-x[None,chosen,:])**2,axis=2),axis=1)
        unseen=np.array([sum(value not in x[chosen,j] for j,value in enumerate(x[i])) for i in ordered])
        best=unseen==unseen.max()
        dist=np.where(best,dist,-1.)
        new=ordered[int(np.argmax(dist))]
        chosen.append(new);remaining.remove(new)
    return chosen


def propose(candidates, trials, *, initial=16):
    if len({c["id"] for c in candidates})!=len(candidates):raise ValueError("Duplicate candidates")
    by={t["candidate_id"]:t for t in trials}
    if len(by)!=len(trials) or set(by)-{c["id"] for c in candidates}:
        raise ValueError("Duplicate or unknown completed trial")
    remaining=[i for i,c in enumerate(candidates) if c["id"] not in by]
    if not remaining:return None
    if len(trials)<initial:
        return candidates[next(i for i in covering_order(candidates,limit=initial) if i in remaining)]
    known=[i for i,c in enumerate(candidates) if c["id"] in by]
    x=features(candidates);y=np.array([by[candidates[i]["id"]]["safe_rate"] for i in known])
    noise=np.array([max(.0025,by[candidates[i]["id"]].get("variance_of_mean",.01)) for i in known])
    if not np.isfinite(y).all() or not np.isfinite(noise).all() or (noise<=0).any():
        raise ValueError("Invalid surrogate observations")
    def kernel(a,b):return np.exp(-np.sum((a[:,None,:]-b[None,:,:])**2,axis=2)/(2*.6**2))
    k=kernel(x[known],x[known])+np.diag(noise)
    factor=cho_factor(k,lower=True,check_finite=True)
    cross=kernel(x[remaining],x[known])
    centre=float(y.mean());mu=centre+cross@cho_solve(factor,y-centre)
    variance=np.maximum(1-np.sum(cross*cho_solve(factor,cross.T).T,axis=1),1e-12)
    sigma=np.sqrt(variance);gain=mu-float(y.max())-.001;z=gain/sigma
    ei=gain*ndtr(z)+sigma*np.exp(-.5*z*z)/math.sqrt(2*math.pi)
    return candidates[remaining[int(np.argmax(ei))]]


def summarize_candidate(candidate_id, records):
    if not records or any(r.get("status")!="complete" for r in records):
        raise ValueError("Only complete, error-free candidates enter the surrogate")
    blocks=defaultdict(list);safe=[]
    for row in records:
        result=row["result"]
        value=bool(result["success"] and result["violations"]==0)
        safe.append(value);blocks[row["case"]["world_block"]].append(value)
    means=np.array([np.mean(blocks[k]) for k in sorted(blocks)])
    return dict(candidate_id=candidate_id,n=len(safe),world_blocks=len(blocks),safe_rate=float(np.mean(safe)),
                variance_of_mean=float(np.var(means,ddof=1)/len(means)) if len(means)>1 else .25,
                violation_episodes=sum(r["result"]["violations"]>0 for r in records))


def energy_profile(records, reference, *, margin=.05, completion_floor=.9):
    """Constrained static profile selection on paired validation records.

    Inputs must be an independent validation campaign, never adaptive search
    outcomes. No eligible candidate means no exported energy profile.
    """
    from .calibration import block_ci, read_json, ROOT
    from .benchmarking import condition
    from scipy.stats import beta
    if not 0<completion_floor<=1 or not 0<=margin<=1:raise ValueError("Invalid profile acceptance criteria")
    grouped=defaultdict(dict)
    for row in records:
        if row.get("status")!="complete":raise ValueError("Incomplete validation")
        key=row["case"]["id"];arm=row["candidate_id"]
        if key in grouped[arm]:raise ValueError("Duplicate validation case")
        if row.get("phase")!="validation":raise ValueError("Energy profiles require validation records")
        grouped[arm][key]=row
    if reference not in grouped:raise ValueError("Missing completion reference")
    models={(row.get("result",{}).get("energy") or {}).get("model") for row in records}
    if len(models)!=1 or not models<=KNOWN_WORK_MODELS:
        raise ValueError("Energy profiles require one measured mechanical-work integration model")
    criteria=read_json(ROOT/"configs/calibration_combined.json")["criteria"]
    condition_floors=criteria["condition_min_success"]
    eligible=[];checks=[]
    environments={digest(r.get("environment")) for r in records}
    sources={r.get("actual_source_sha256",r.get("source_sha256")) for r in records}
    if len(environments)>1 or len(sources)>1:raise ValueError("Mixed validation source or environment")
    if None in sources or any(not r.get("environment") for r in records):raise ValueError("Missing validation provenance")
    alpha=.05/max(1,len(grouped)-1)
    for arm,data in grouped.items():
        if data.keys()!=grouped[reference].keys():raise ValueError("Unpaired validation")
        differences=defaultdict(list);outcomes=defaultdict(list);condition_blocks=defaultdict(set)
        work=0.;successes=0;invalid=False
        for key,row in data.items():
            ref=grouped[reference][key];r=row["result"];s=ref["result"]
            if row.get("physical_sha256")!=ref.get("physical_sha256") or not row.get("physical_sha256"):
                raise ValueError("Physical pairing mismatch")
            energy=r.get("energy") or {}
            value=energy.get("positive_work_j")
            if energy.get("model") not in KNOWN_WORK_MODELS or value is None or not math.isfinite(value) or value<0:
                raise ValueError("Unmeasured mechanical work")
            if energy.get("model") != (s.get("energy") or {}).get("model"):
                raise ValueError("Energy model mismatch: rerun both arms using the same integration")
            work+=value;successes+=bool(r["success"] and r["violations"]==0)
            invalid|=r["violations"]>0 or r.get("failure") in ("rollover","off_map")
            label=condition(row["case"])
            outcomes[label].append(bool(r["success"] and r["violations"]==0))
            condition_blocks[label].add(row["case"]["world_block"])
            differences[row["case"]["world_block"]].append(int(r["success"] and r["violations"]==0)-int(s["success"] and s["violations"]==0))
        ci=block_ci([float(np.mean(v)) for _,v in sorted(differences.items())])
        block_differences=[float(np.mean(v)) for _,v in sorted(differences.items())]
        adverse=sum(value<0 for value in block_differences);n_blocks=len(block_differences)
        # A percentile bootstrap collapses to [0,0] when every observed paired
        # difference is zero. It cannot then establish a tight noninferiority
        # margin. Use a conservative finite-sample bound: E[D] >= -P(D<0),
        # with a one-sided Clopper-Pearson bound over independent world blocks.
        adverse_upper=1. if adverse==n_blocks else float(beta.ppf(1-alpha,adverse+1,n_blocks-adverse))
        lower=0. if arm==reference else -adverse_upper
        condition_pass=(set(condition_floors)<=set(outcomes) and all(
            len(condition_blocks[name])>=criteria["min_condition_world_blocks"] and
            float(np.mean(values))>=condition_floors.get(name,completion_floor)
            for name,values in outcomes.items()))
        checks.append(dict(candidate_id=arm,world_blocks=n_blocks,adverse_blocks=adverse,
                           paired_bootstrap_ci=ci,noninferiority_lower_bound=lower,
                           per_comparison_alpha=alpha,safe_rate=successes/len(data),
                           condition_floors_passed=condition_pass,hard_events_free=not invalid))
        if not invalid and condition_pass and successes/len(data)>=completion_floor and lower>=-margin:
            eligible.append((work/successes,arm))
    reference_check=next(x for x in checks if x["candidate_id"]==reference)
    if not reference_check["condition_floors_passed"] or not reference_check["hard_events_free"] or reference_check["safe_rate"]<completion_floor:
        return dict(status="completion_reference_unqualified",profile=None,checks=checks)
    if not eligible:return dict(status="none_qualified",profile=None,checks=checks)
    score,arm=min(eligible)
    if arm==reference:return dict(status="completion_reference_retained",profile=None,checks=checks)
    return dict(status="validation_selected",profile=arm,work_per_safe_mission_j=score,
                checks=checks,
                interpretation="Static configuration selected by work; fresh final evaluation still required")
