#!/usr/bin/env python3
"""Finite-pool development search: deterministic coverage, then expected improvement."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import configuration
from omr import calibration as c,benchmarking as b,selection
from omr import runtime
from omr.progress import BatchProgress


def validated_search_rows(state, rows):
    """Validate every recorded attempt before resuming or fitting a surrogate."""
    candidates={x["id"]:x for x in state["candidates"]}
    expected={};grouped={};physical={}
    for row in rows:
        candidate_id=row.get("candidate_id")
        if candidate_id not in candidates or row.get("search_id")!=state["id"]:
            raise ValueError("Unknown configuration or different search records")
        if candidate_id not in expected:
            cfg=c.resolve({**state["cfg"],**candidates[candidate_id]["values"]})
            design=b.make_design(cases=state["cases"],cfg=cfg,
                                 strategies=[state["strategy"]],horizon=state["horizon_s"],source=state["source"])
            expected[candidate_id]=(design,{j["job_key"]:j for j in b.jobs(design)})
        design,jobs=expected[candidate_id]
        job=jobs.get(row.get("job_key"))
        if (job is None or row.get("design_id")!=design["id"] or
                row.get("design_source_sha256",state["source"]["sha256"])!=state["source"]["sha256"] or
                row.get("phase")!="development" or row.get("case")!=job["case"] or
                row.get("strategy")!=job["strategy"] or row.get("status") not in ("complete","error")):
            raise ValueError("Search row identity mismatch")
        if row["status"]=="complete":
            if not isinstance(row.get("result"),dict) or not row.get("physical_sha256"):
                raise ValueError("Missing completed search evidence")
            key=row["case"].get("layout_id",row["case"]["id"])
            if key in physical and physical[key]!=row["physical_sha256"]:
                raise ValueError("Physical pairing mismatch")
            physical[key]=row["physical_sha256"]
        grouped.setdefault(candidate_id,{})[row["job_key"]]=row
    return grouped


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("design");d.add_argument("--out",required=True)
    d.add_argument("--cfg-file",default=str(ROOT/"configs/repaired_default.json"))
    d.add_argument("--worlds",type=int,default=6);d.add_argument("--seed0",type=int,default=910000)
    d.add_argument("--strategy",choices=c.STRATEGIES,default="omr")
    r=sub.add_parser("run");r.add_argument("--design",required=True)
    r.add_argument("--budget",type=int,default=16);r.add_argument("--initial",type=int,default=16)
    r.add_argument("--workers",type=int,default=1)
    q=sub.add_parser("next");q.add_argument("--design",required=True)
    q.add_argument("--initial",type=int,default=16)
    e=sub.add_parser("config");e.add_argument("--design",required=True)
    e.add_argument("--candidate-id",required=True);e.add_argument("--out",required=True)
    e=sub.add_parser("rank");e.add_argument("--design",required=True)
    e=sub.add_parser("shortlist");e.add_argument("--design",required=True);e.add_argument("--out",required=True)
    a=p.parse_args(argv)
    if a.command=="design":
        if a.worlds<1:p.error("worlds must be positive")
        requested=Path(a.out)
        directory=runtime.destination(requested.parent if requested.suffix=='.json' else requested)
        target=directory/(requested.name if requested.suffix=='.json' else 'search.json')
        cfg=configuration.load(a.cfg_file)
        for key in selection.GRID:
            if key not in c.active_search_keys(a.strategy,cfg,selection.GRID):
                raise ValueError("Inactive search parameter: "+key)
        state=dict(schema=1,purpose="adaptive_development_search",source=c.source_identity(),
                   environment=c.environment(),cfg=cfg,strategy=a.strategy,
                   candidates=selection.pool(),cases=b.canonical_cases(a.seed0,a.worlds),horizon_s=160.,
                   interpretation="Development evidence; no validation, final result or profile qualification")
        state["id"]=c.digest(state)[:16];c.write_json(target,state)
        print(f"Designed {len(state['candidates'])} configurations; {target}")
        return 0
    state=c.read_json(a.design)
    if state["id"]!=c.digest({k:v for k,v in state.items() if k!="id"})[:16]:raise ValueError("Design changed")
    directory=Path(a.design).parent
    if a.command=="config":
        candidate=next((x for x in state["candidates"] if x["id"]==a.candidate_id),None)
        if candidate is None:raise ValueError("Unknown candidate ID")
        target=runtime.output_file(a.out)
        # Output belongs with experiment records, not in the source configuration
        # directory: generating a candidate must not change the search's source ID.
        c.write_json(target,c.resolve({**state["cfg"],**candidate["values"]}));print(candidate["id"]);return 0
    episodes=directory/"search_episodes.jsonl"
    with c.run_lock(directory):
        # Retain a torn final record before the strict reader; interior errors
        # remain errors. This lock ends before the execution lock below.
        with runtime.record_stream(episodes):pass
        rows=c.read_attempts(episodes)
    grouped=validated_search_rows(state,rows)
    trials=[]
    for candidate_id,values in grouped.items():
        if len(values)==len(state["cases"]) and all(x["status"]=="complete" for x in values.values()):
            trials.append(selection.summarize_candidate(candidate_id,list(values.values())))
    if a.command=="rank":
        print(json.dumps(sorted(trials,key=lambda t:(t["violation_episodes"]>0,-t["safe_rate"],t["candidate_id"])),indent=2));return 0
    if a.command=='shortlist':
        if not trials:raise ValueError('No complete development configurations')
        ranking=sorted(trials,key=lambda t:(t['violation_episodes']>0,-t['safe_rate'],t['candidate_id']))
        completion=ranking[0];other=None;best_work=float('inf')
        for trial in ranking[1:]:
            if trial['violation_episodes'] or trial['safe_rate']<completion['safe_rate']-.05:continue
            records=list(grouped[trial['candidate_id']].values())
            values=[(r['result'].get('energy') or {}).get('positive_work_j') for r in records]
            if any(v is None for v in values) or not trial['safe_rate']:continue
            score=sum(values)/(trial['safe_rate']*trial['n'])
            if score<best_work:best_work=score;other=trial
        target=runtime.destination(a.out)
        for label,trial in [('completion',completion),('energy_candidate',other)]:
            if trial is None:continue
            candidate=next(x for x in state['candidates'] if x['id']==trial['candidate_id'])
            c.write_json(target/(label+'_configuration.json'),c.resolve({**state['cfg'],**candidate['values']}))
        c.write_json(target/'selection.json',dict(completion_id=completion['candidate_id'],
            energy_candidate_id=other['candidate_id'] if other else None,
            completion=completion,energy_candidate=other,
            interpretation='Development shortlist only. Energy candidate is not a qualified profile.'))
        print(f"Output {target}; completion ID {completion['candidate_id']}")
        return 0
    if a.initial<1:raise ValueError("Initial design budget must be positive")
    candidate=selection.propose(state["candidates"],trials,initial=a.initial)
    if a.command=="next":
        print(json.dumps(dict(completed=len(trials),next=candidate),indent=2));return 0
    if a.budget<1 or a.workers<1 or a.initial<1:p.error("budgets and workers must be positive")
    if not c.doctor()["ready_for_physics"]:raise RuntimeError("Install the locked native environment first")
    from scripts.benchmark_baselines import one
    target_trials=max(len(trials),min(a.budget,len(state["candidates"])))
    complete_ids={trial["candidate_id"] for trial in trials}
    partial=[x for x in state["candidates"] if x["id"] in grouped and x["id"] not in complete_ids]
    # Count successful episode records already belonging to this command's
    # target. A candidate with an interrupted/error row is finished first.
    done=len(trials)*len(state["cases"])
    done+=sum(sum(row["status"]=="complete" for row in grouped[x["id"]].values())
              for x in partial[:max(0,target_trials-len(trials))])
    total=target_trials*len(state["cases"])
    count=runtime.workers(a.workers,len(state["cases"]))
    with c.run_lock(directory),runtime.native_logs(directory),BatchProgress(
            "Static search",total,done=done,workers=count) as progress:
        # Preserve the original sequential candidate/surrogate schedule.
        while len(trials)<min(a.budget,len(state["candidates"])):
            partial=[x for x in state["candidates"] if x["id"] in grouped and x["id"] not in {t["candidate_id"] for t in trials}]
            candidate=partial[0] if partial else selection.propose(state["candidates"],trials,initial=a.initial)
            cfg=c.resolve({**state["cfg"],**candidate["values"]})
            design=b.make_design(cases=state["cases"],cfg=cfg,strategies=[state["strategy"]],horizon=state["horizon_s"],source=state["source"])
            previous=grouped.setdefault(candidate["id"],{})
            jobs=[j for j in b.jobs(design) if j["job_key"] not in previous or previous[j["job_key"]]["status"]!="complete"]
            args=[(design,j,str(directory),False,True) for j in jobs]
            count=runtime.workers(a.workers,len(args));progress.workers=count
            progress.update(f"Configuration {len(trials)+1}/{target_trials}: {candidate['id']}",advance=0)
            with mp.get_context("spawn").Pool(count) as pool,runtime.record_stream(episodes) as stream:
                for row in pool.imap_unordered(one,args):
                    row.pop("timings",None)
                    row.update(candidate_id=candidate["id"],search_id=state["id"],phase="development")
                    stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush();previous[row["job_key"]]=row
                    progress.update(f"Configuration {len(trials)+1}/{target_trials}: {candidate['id']}",
                        'error' if row['status']!='complete' else 'goal' if row['result']['safe_success'] else 'failed')
                    if row["status"]!="complete":raise RuntimeError("Software error recorded; repair before resuming")
            trials.append(selection.summarize_candidate(candidate["id"],list(previous.values())))
            progress.update(f"Completed {len(trials)}/{target_trials} configurations; last safe {trials[-1]['safe_rate']:.3f}",advance=0)
    print(f"Done {len(trials)}/{target_trials} configurations; {total} episode slots; {directory}")
    return 0


if __name__=="__main__":
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        print(str(error),file=sys.stderr);raise SystemExit(2)
