#!/usr/bin/env python3
"""Plot study, fixed-benchmark or historical data without mixing their denominators."""
import argparse
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr import benchmarking as b


def stack_rows(path):
    """Validate complete latest attempts and adapt stack recipes for reporting."""
    from omr import stack_experiments as s
    path=Path(path);design=c.read_json(path)
    records=c.read_attempts(path.parent/'episodes.jsonl')
    state=s.summarize(design,records)
    if any(g['missing'] or g['errors'] for g in state['groups']):
        raise ValueError('Complete the stack campaign before plotting')
    latest={r['job_key']:r for r in records};rows=[]
    for row in latest.values():
        case=row['case']
        if case['recipe']=='saved_suite':case=case['entry']['case']
        else:
            case=dict(id=case['id'],world_block=str(case['seed']),
                      layout=dict(seed=case['seed'],variant=case['family']),appearance='stress')
        rows.append(b.flatten(dict(row,case=case,horizon_s=design['horizon_s']),
                              arm=row['profile']+'/'+row['strategy']))
    return rows,dict(design_id=design['id'],source=design['source'],completion=state,
                     execution_sources=sorted({r.get('actual_source_sha256') or 'unrecorded' for r in latest.values()}),
                     execution_environments=sorted({c.digest(r['environment']) if r.get('environment') else 'unrecorded' for r in latest.values()}),
                     caveat='Complete development stack comparison; profiles are settings on one implementation, not code versions or qualification.')


def saved_rows(directory):
    """Read a complete saved-suite run without inventing an energy-model ID."""
    from omr import missions as ms
    directory=Path(directory);spec=c.read_json(directory/'run.json')
    records=ms.validate_records(c.read_attempts(directory/'episodes.jsonl'),
                               spec['suite_cases'],spec['indices'],require_complete=True)
    rows=[]
    for index,row in records.items():
        result=dict(success=row['goal'],safe_success=row['safe'],violations=row['violations'],
                    time=row['time'],hazard_time=row['hazard_time'],failure=row['failure'],
                    energy=dict(positive_work_j=row.get('positive_work_j')))
        rows.append(b.flatten(dict(result=result,case=spec['suite_cases'][index]['case'],
                         strategy=spec['strategy'],horizon_s=spec['horizon_s'],
                         wall_s=row.get('wall_s',0),physical_sha256=row.get('physical_sha256')),
                         arm=directory.name))
    return rows,dict(run=str(directory.resolve()),source=spec['source'],
                     execution_sources=sorted({r.get('actual_source_sha256') or 'unrecorded' for r in records.values()}),
                     execution_environments=sorted({c.digest(r['environment']) if r.get('environment') else 'unrecorded' for r in records.values()}),
                     expected=len(spec['indices']),completed=len(records),configuration=spec['resolved_config'],
                     caveat='Complete declared saved-suite subset; no qualification implied. Raw shaft work is retained without an unrecorded work-model ID.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    study=sub.add_parser('study');study.add_argument('--study',required=True)
    study.add_argument('--phase',choices=('tuning','validation'),default='validation')
    study.add_argument('--candidate-ids',nargs='+');study.add_argument('--out',required=True)
    benchmark=sub.add_parser('benchmark');benchmark.add_argument('--design',required=True)
    benchmark.add_argument('--allow-partial',action='store_true');benchmark.add_argument('--out',required=True)
    stack=sub.add_parser('stack');stack.add_argument('--design',required=True);stack.add_argument('--out',required=True)
    saved=sub.add_parser('saved');saved.add_argument('--run',required=True);saved.add_argument('--out',required=True)
    old=sub.add_parser('legacy');old.add_argument('--input',required=True);old.add_argument('--out',required=True)
    a=p.parse_args(argv);rows=[]
    if a.mode=='study':
        design=c.read_json(a.study);c.validate_design(design)
        records,_=c.checked_rows(design,a.phase,Path(a.study).parent)
        ids=set(a.candidate_ids or [r['candidate_id'] for r in records])
        if ids-{r['candidate_id'] for r in records}:raise ValueError('Requested candidate has no complete phase data')
        rows=[b.flatten(r) for r in records if r['candidate_id'] in ids]
        title=f"{a.phase.title()} configurations on {len({r['block'] for r in rows})} world blocks"
        provenance=dict(study_id=design['id'],phase=a.phase,source=design['source'],
                        caveat='Configurations share worlds; each candidate has its own denominator. No new baseline results are implied.')
    elif a.mode=='benchmark':
        from scripts.benchmark_baselines import validated_rows
        design=c.read_json(a.design);b.validate(design)
        records,state=validated_rows(design,Path(a.design).parent,a.allow_partial)
        rows=[b.flatten(r,arm=r['strategy']) for r in records]
        title=('INCOMPLETE ' if state['missing'] or state['software_errors'] else '')+'Matched native policies'
        provenance=dict(design_id=design['id'],source=design['source'],completion=state,config_label=design['config_label'],
                        caveat=design['comparison']+' Diagnostic results do not qualify a profile.')
    elif a.mode=='stack':
        rows,provenance=stack_rows(a.design);title='Complete native stack treatments'
    elif a.mode=='saved':
        rows,provenance=saved_rows(a.run);title='Saved-suite native outcomes'
    else:
        seen=set()
        for row in c.read_attempts(a.input):
            if 'error' in row:raise ValueError('Historical input contains software errors')
            key=(row['kind'],row['seed'],row['strategy'])
            if key in seen:raise ValueError('Duplicate legacy case/policy or mixed configurations')
            seen.add(key)
            rows.append(b.flatten(dict(result=row,strategy=row['strategy'],
                  case=dict(legacy_kind=row['kind'],id=c.digest([row['kind'],row['seed']])[:16],world_block=str(row['seed']))),arm=row['strategy']))
        title='Historical results with original configuration'
        provenance=dict(input_name=Path(a.input).name,source='Historical uploaded result records',
                        caveat='Different terrain recipes and execution contracts from the new canonical study. No cross-era paired test.')
    if not rows:raise ValueError('No completed episodes to plot')
    complete=(a.mode=='benchmark' and not provenance['completion']['missing']
              and not provenance['completion']['software_errors'] and not provenance['completion']['mixed_execution_sources']
              and 'unrecorded' not in provenance['completion']['execution_sources'])
    summary=b.plots(rows,a.out,title=title,reference='omr' if complete and 'omr' in design['strategies'] else None)
    c.write_json(Path(a.out)/'provenance.json',provenance)
    counts=Counter(r['arm'] for r in rows)
    print(f"Plotted {len(rows)} recorded episodes across {len(counts)} arms. {Path(a.out)/'success_by_condition.png'}")
    print('Counts and denominators:',dict(counts))
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,FileNotFoundError) as error:
        print('ERROR:',error,file=sys.stderr);raise SystemExit(2)
