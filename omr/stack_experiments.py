"""Selectable component profiles and physically paired development comparisons."""
from collections import Counter
import math
from pathlib import Path

from . import calibration as c,configuration,missions
from .terrain_experiments import FAMILIES,RECIPE_VERSION
from . import return_layout

PROTOCOL="omr_stack_comparison_v1"
CASE_PROTOCOL="omr_stack_case_v1"
PROFILE_ROOT=Path(__file__).resolve().parents[1]/"configs"/"experiments"
GROUPS={"screen":("reference","terrain","control","combined"),
        "evidence":("terrain_beta","terrain_log_odds","terrain"),
        "controllers":("reference","regulated","control"),
        "risk":("combined","balanced"),
        "combined_controllers":("combined_regulated","combined"),
        "turn_observability":("combined","combined_observed_turns"),
        "mobility_prediction":("reference","forecast_observer","current_mobility","predictive_mobility"),
        "mobility_recovery":("reference","selective_continuation","adaptive_recovery"),
        "mobility_probe":("reference","forecast_observer","matched_probe_cap","active_probe")}


def profile(name, base=None):
    if name not in {p.stem for p in PROFILE_ROOT.glob("*.json")}:
        raise ValueError(f"Unknown stack profile: {name}")
    return configuration.load(overrides={**(base or {}),**c.read_json(PROFILE_ROOT/(name+".json"))})


def world(case):
    """Evaluator-owned recipe; only normal sensor reports reach navigation."""
    if case.get("protocol")!=CASE_PROTOCOL:
        raise ValueError("Unsupported stack case")
    if case["recipe"]=="saved_suite":
        terrain,physical=c.make_world(case["entry"]["case"])
    elif case["recipe"]==return_layout.RECIPE:
        terrain,details=return_layout.make(case["seed"],case["condition"])
        physical=c.physical_identity(terrain)
        appearance=c.digest(terrain.hidden.tolist())
        if (c.digest(case["geometry"])!=c.digest(details)
                or appearance!=case["appearance_sha256"]):
            raise ValueError("Fork inputs no longer match the frozen design")
    elif case["recipe"]==RECIPE_VERSION:
        from .terrain_experiments import make
        terrain=make(case["family"],case["seed"])
        physical=c.physical_identity(terrain)
    else:
        raise ValueError("Unknown terrain recipe")
    if case.get("physical_sha256") and physical!=case["physical_sha256"]:
        raise ValueError("Case recipe no longer reproduces its saved terrain")
    return terrain,physical


def cases(families, seed):
    result=[]
    for i,family in enumerate(families):
        value=dict(protocol=CASE_PROTOCOL,recipe=RECIPE_VERSION,family=family,seed=seed+i,
                   sensor_seed=seed+100003+i)
        _,physical=world(value)
        value.update(physical_sha256=physical,id=c.digest(value)[:16])
        result.append(value)
    return result


def saved_cases(suite, selected):
    entries=missions.load_suite(suite)
    return [dict(protocol=CASE_PROTOCOL,recipe="saved_suite",entry=entries[i],
                 seed=entries[i]["case"]["layout"]["seed"],sensor_seed=entries[i]["case"]["sensor_seed"],
                 physical_sha256=entries[i]["physical_sha256"],family=f"saved_{i:03d}",
                 id=c.digest(["saved_suite",entries[i]])[:16]) for i in missions.select(selected,len(entries))]


def design(case_list, names, *, strategies=("omr",), horizon=160., contact_mode="center"):
    from .strategies import REGISTRY
    if not case_list or len({x["id"] for x in case_list})!=len(case_list):
        raise ValueError("Cases must be nonempty and unique")
    if not names or len(set(names))!=len(names) or len(set(strategies))!=len(strategies):
        raise ValueError("Profiles/policies must be nonempty and unique")
    if not strategies or set(strategies)-(set(REGISTRY)|{"slip_relative","slip_absolute"}):
        raise ValueError("Unknown or empty strategy selection")
    if not math.isfinite(horizon) or horizon<=0 or not math.isclose(horizon/.1,round(horizon/.1)):
        raise ValueError("Horizon must contain a positive whole number of control ticks")
    profiles={name:c.resolve({**profile(name),"terrain_contact_mode":contact_mode}) for name in names}
    if set(strategies)&{"slip_relative","slip_absolute"}:
        if any(cfg["patch_update"]!="none" or cfg["alarm_propagation"] for cfg in profiles.values()):
            raise ValueError("Slip-only policies require every selected profile to use local evidence without alarm propagation")
    result=dict(protocol=PROTOCOL,cases=case_list,profiles=profiles,strategies=list(strategies),
                horizon_s=horizon,source=c.source_identity(),source_v2=c.source_identity(version=2),environment=c.environment(),
                evaluation_phase="development",native_qualified=False)
    result["id"]=c.digest(result)[:20]
    return result


def jobs(plan):
    values=[];names=list(plan["profiles"])
    for i,case in enumerate(plan["cases"]):
        offset=i%len(names)
        for strategy in plan["strategies"]:
            for name in names[offset:]+names[:offset]:
                values.append(dict(case=case,profile=name,strategy=strategy,
                    job_key=c.digest([plan["id"],case["id"],name,strategy])[:24]))
    return values


def validate(plan):
    if plan.get("protocol")!=PROTOCOL or plan.get("id")!=c.digest({k:v for k,v in plan.items() if k!="id"})[:20]:
        raise ValueError("Invalid stack design")
    for cfg in plan["profiles"].values():
        if not configuration.compatible_resolved(cfg):
            raise ValueError("Unresolved profile")


def summarize(plan, rows):
    validate(plan)
    expected={j["job_key"]:j for j in jobs(plan)}
    found={}
    for row in rows:
        key=row.get("job_key")
        if key not in expected or row.get("design_id")!=plan["id"]:
            raise ValueError("Foreign episode in comparison")
        if any(row.get(k)!=expected[key][k] for k in ("case","profile","strategy")):
            raise ValueError("Episode inputs differ from design")
        if row.get("status") not in ("complete","error"):
            raise ValueError("Unknown episode status")
        found[key]=row
    groups=[];paired=[]
    reference="reference" if "reference" in plan["profiles"] else next(iter(plan["profiles"]))
    lookup={(r["case"]["id"],r["profile"],r["strategy"]):r for r in found.values() if r["status"]=="complete"}
    for strategy in plan["strategies"]:
        for name in plan["profiles"]:
            selected=[r for r in found.values() if r["profile"]==name and r["strategy"]==strategy]
            complete=[r["result"] for r in selected if r["status"]=="complete"]
            n=len(complete)
            groups.append(dict(profile=name,strategy=strategy,completed=n,errors=len(selected)-n,
                missing=len(plan["cases"])-len(selected),goals=sum(bool(r["success"]) for r in complete),
                safe_goals=sum(bool(r["success"] and r["violations"]==0) for r in complete),
                capped_time_s=None if not n else sum(min(r["time"],plan["horizon_s"]) if r["success"] and r["violations"]==0 else plan["horizon_s"] for r in complete)/n,
                hazard_time_s=None if not n else sum(r["hazard_time"] for r in complete)/n,
                failures=dict(Counter(r["failure"] for r in complete if not r["success"])) ))
            if name==reference:continue
            wins=losses=ties=mixed_source_pairs=0
            for case in plan["cases"]:
                a=lookup.get((case["id"],reference,strategy));b=lookup.get((case["id"],name,strategy))
                if a is None or b is None:continue
                mixed_source_pairs+=a.get("actual_source_sha256")!=b.get("actual_source_sha256")
                delta=int(b["result"]["success"] and b["result"]["violations"]==0)-int(a["result"]["success"] and a["result"]["violations"]==0)
                wins+=delta>0;losses+=delta<0;ties+=delta==0
            paired.append(dict(profile=name,reference=reference,strategy=strategy,safe_wins=wins,safe_losses=losses,ties=ties,
                               paired_cases=wins+losses+ties,mixed_source_pairs=mixed_source_pairs))
    mechanisms={}
    for row in found.values():
        if row["status"]!="complete":continue
        arm=row["strategy"]+":"+row["profile"]
        dest=mechanisms.setdefault(arm,{})
        for key,value in (row["result"].get("mechanisms") or {}).items():
            # Score extrema and prior/posterior tails are not event counts.
            if key.startswith("minimum_") or key.endswith("_tail"):continue
            if isinstance(value,(int,float)) and not isinstance(value,bool):dest[key]=dest.get(key,0)+value
    return dict(design_id=plan["id"],mission_cost=len(expected),recorded=len(found),groups=groups,paired=paired,mechanisms=mechanisms,
                native_qualified=False,execution_sources=sorted({r["actual_source_sha256"] for r in found.values() if r.get("actual_source_sha256")}),
                interpretation="Development comparison; inspect source mixtures; no automatic operational winner or holdout claim")
