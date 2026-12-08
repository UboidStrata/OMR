#!/usr/bin/env python3
"""Select a static energy profile from matched independent validation campaigns."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c,selection
from scripts.benchmark_baselines import validated_rows
from scripts.configure import validated_search_rows
from omr.learning import require_disjoint_worlds


def matching_candidate(search, design):
    """A validation treatment must preserve the declared development task."""
    if design["strategies"]!=[search["strategy"]] or design["horizon_s"]!=search["horizon_s"]:
        raise ValueError("Validation policy or deadline differs from development")
    differences={k for k in set(search["cfg"])|set(design["cfg"])
                 if search["cfg"].get(k)!=design["cfg"].get(k)}
    if differences-set(selection.GRID):
        raise ValueError("Validation changed settings outside the declared preference space")
    candidate=next((x for x in search["candidates"]
                    if all(design["cfg"][k]==v for k,v in x["values"].items())),None)
    if candidate is None:raise ValueError("Validation configuration is outside the development pool")
    return candidate["id"]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--designs",nargs="+",required=True);p.add_argument("--reference",required=True)
    p.add_argument("--search",required=True);p.add_argument("--out",required=True)
    p.add_argument("--completion-floor",type=float,default=.9);p.add_argument("--margin",type=float,default=.05)
    a=p.parse_args(argv)
    if not 0<=a.margin<=1 or not 0<a.completion_floor<=1:p.error("Invalid acceptance thresholds")
    paths=[Path(x).resolve() for x in a.designs];reference_path=Path(a.reference).resolve()
    if reference_path not in paths or len(set(paths))!=len(paths):raise ValueError("Missing reference or duplicate design")
    search=c.read_json(a.search)
    if search["id"]!=c.digest({k:v for k,v in search.items() if k!="id"})[:16]:raise ValueError("Search design changed")
    trials=validated_search_rows(search,c.read_attempts(Path(a.search).parent/"search_episodes.jsonl"))
    completed={key for key,rows in trials.items() if len(rows)==len(search["cases"])
               and all(row["status"]=="complete" for row in rows.values())}
    records=[];configs={};reference=None;base=None
    for path in paths:
        design=c.read_json(path)
        if design.get("evaluation_phase")!="validation":raise ValueError("Only declared validation campaigns are eligible")
        selected=matching_candidate(search,design)
        if selected not in completed:raise ValueError("Validation candidate has no complete development trial")
        require_disjoint_worlds(search["cases"],design["cases"])
        if len(design["strategies"])!=1:raise ValueError("One matched policy per candidate campaign required")
        if base is None:base=design
        else:
            for key in ("cases","strategies","horizon_s"):
                if c.digest(base[key])!=c.digest(design[key]):raise ValueError("Unmatched validation: "+key)
            differences={k for k in base["cfg"] if base["cfg"][k]!=design["cfg"][k]}
            if differences-set(selection.GRID):raise ValueError("Candidates differ outside the declared preference space")
        candidate_id=c.digest(design["cfg"])[:16]
        if candidate_id in configs:raise ValueError("Duplicate candidate configuration")
        configs[candidate_id]=design["cfg"]
        if path==reference_path:reference=candidate_id
        rows,_=validated_rows(design,path.parent)
        for row in rows:
            row=dict(row,candidate_id=candidate_id,phase="validation");records.append(row)
    result=selection.energy_profile(records,reference,margin=a.margin,completion_floor=a.completion_floor)
    result.update(reference=reference,completion_floor=a.completion_floor,noninferiority_margin=a.margin,
                  source_sha256=search["source"]["sha256"],validation_designs=[c.read_json(x)["id"] for x in paths])
    from omr.runtime import result_file
    target=result_file(a.out,'profile.json')
    c.write_json(target,result)
    if result["profile"] is not None:
        c.write_json(target.with_name("energy_configuration.json"),configs[result["profile"]])
    print(result["status"]);return 0 if result["profile"] is not None else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        print(str(error),file=sys.stderr);raise SystemExit(2)
