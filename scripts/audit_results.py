#!/usr/bin/env python3
"""Compare matched archived study outcomes and every saved validation trace."""
import argparse
import json
from itertools import zip_longest
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c


def locate(archive):
    names=set(archive.namelist())
    roots=[n[:-len('study.json')] for n in names if n.endswith('/study.json') and
           n[:-len('study.json')]+'tuning.jsonl' in names and n[:-len('study.json')]+'validation.jsonl' in names]
    if len(roots)!=1:raise ValueError('Expected one completed tuning/validation study per archive')
    return roots[0]


def records(archive,path):
    return [json.loads(line) for line in archive.read(path).decode().splitlines() if line.strip()]


def match(rows):
    if not rows:raise ValueError('Archive has no completed episode evidence')
    result={}
    for row in rows:
        key=(row['candidate_id'],row['case']['id'])
        if key in result:raise ValueError('Duplicate case/candidate attempts; resolve latest attempts explicitly first')
        if row['status']!='complete':raise ValueError('Archive contains software errors')
        result[key]=row
    return result


def compare(before,after,traces=True):
    result=dict(purpose='archived_performance_and_behavior_audit',phases={},validation_traces=None)
    with zipfile.ZipFile(before) as old,zipfile.ZipFile(after) as new:
        op,np=locate(old),locate(new)
        os=json.loads(old.read(op+'study.json'));ns=json.loads(new.read(np+'study.json'))
        oc={x['id']:x for x in os['candidates']};nc={x['id']:x for x in ns['candidates']}
        if oc.keys()!=nc.keys() or any(oc[k]['cfg']!=nc[k]['cfg'] for k in oc):
            raise ValueError('Candidate configurations differ')
        for phase in ('tuning','validation'):
            a=match(records(old,op+phase+'.jsonl'));b=match(records(new,np+phase+'.jsonl'))
            if a.keys()!=b.keys():raise ValueError('Unmatched candidate/case sets')
            expected_old=c.expected_jobs(os,phase,Path('.')) if phase=='tuning' else None
            if expected_old is not None and len(expected_old)!=len(a):raise ValueError('Incomplete tuning archive')
            for study,archive,prefix,rows in ((os,old,op,a),(ns,new,np,b)):
                ids=[x['id'] for x in study['candidates']] if phase=='tuning' else json.loads(archive.read(prefix+'shortlist.json'))['candidate_ids']
                expected={(cid,case['id']) for cid in ids for case in study['cases'][phase]}
                if expected!=set(rows):raise ValueError('Incomplete or mixed archived phase')
            differences=[]
            for key in sorted(a):
                for field in ('case','strategy','status','physical_sha256'):
                    if a[key].get(field)!=b[key].get(field):differences.append(dict(pair=key,field=field))
                x={k:v for k,v in a[key]['result'].items() if k!='wall'}
                y={k:v for k,v in b[key]['result'].items() if k!='wall'}
                if x!=y:differences.append(dict(pair=key,field='non_timing_result'))
            ow=sum(r['wall_s'] for r in a.values());nw=sum(r['wall_s'] for r in b.values())
            result['phases'][phase]=dict(episodes=len(a),all_exact=not differences,differences=differences,
                                         old_worker_wall_s=ow,new_worker_wall_s=nw,speedup=ow/nw,
                                         time_reduction_fraction=1-nw/ow)
            if phase=='validation' and traces:
                count=0;matched=0;mismatches=[]
                for key in sorted(a):
                    exact=True
                    with old.open(op+a[key]['trace_path']) as of,new.open(np+b[key]['trace_path']) as nf:
                        for tick,(x,y) in enumerate(zip_longest(of,nf)):
                            count+=1
                            if x!=y and (x is None or y is None or json.loads(x)!=json.loads(y)):
                                exact=False
                                if len(mismatches)<20:mismatches.append(dict(pair=key,tick=tick))
                    matched+=int(exact)
                result['validation_traces']=dict(episodes=len(a),exact_episodes=matched,ticks=count,mismatches=mismatches)
        result['all_exact']=all(p['all_exact'] for p in result['phases'].values()) and (
            result['validation_traces'] is None or result['validation_traces']['exact_episodes']==result['validation_traces']['episodes'])
        result['timing_note']='Summed worker time is not parallel batch elapsed time. Separate run timings are observational.'
        result['old_environment']=json.loads(old.read(op+'run_environment.json'))
        result['new_environment']=json.loads(new.read(np+'run_environment.json'))
        proof_paths=[n for n in new.namelist() if n.endswith('/runtime_equivalence.json')]
        if len(proof_paths)==1:
            proof=json.loads(new.read(proof_paths[0]))
            if not proof.get('rows'):raise ValueError('Native proof has no paired episodes')
            result['native_proof']=dict(digest_valid=proof['proof_id']==c.digest({k:v for k,v in proof.items() if k!='proof_id'}),
                all_exact=proof['all_exact'] and all(r['exact_match'] and r['reference']['fingerprint']==r['optimized']['fingerprint'] and
                                                  r['reference']['physical_sha256']==r['optimized']['physical_sha256'] for r in proof['rows']),
                pairs=len(proof['rows']),reference_wall_s=proof['reference_wall_s'],optimized_wall_s=proof['optimized_wall_s'],speedup=proof['reference_wall_s']/proof['optimized_wall_s'])
            result['all_exact'] &= result['native_proof']['digest_valid'] and result['native_proof']['all_exact']
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--before',required=True)
    p.add_argument('--after',required=True);p.add_argument('--out',required=True)
    p.add_argument('--skip-traces',action='store_true');a=p.parse_args(argv)
    result=compare(a.before,a.after,not a.skip_traces);c.write_json(a.out,result)
    print(f"Behavior matches exactly: {result['all_exact']}. Full audit: {a.out}")
    for phase,row in result['phases'].items():print(f"{phase}: {row['episodes']} episodes, worker-time speed ratio {row['speedup']:.3f}x")
    return 0 if result['all_exact'] else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,FileNotFoundError,zipfile.BadZipFile) as error:
        print('ERROR:',error,file=sys.stderr);raise SystemExit(2)
