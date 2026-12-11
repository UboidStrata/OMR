#!/usr/bin/env python3
"""Compact terminal report + optional baseline equivalence against prior screen."""
import argparse,csv,json,math
from pathlib import Path
P=Path

def rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def yes(row,key):return row[key]=='True'

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=P);p.add_argument('--previous',type=P,default=P.home()/'omr_pair_compare/results/selective_omr/screen/comparison.csv');a=p.parse_args()
    status=json.loads((a.out/'status.json').read_text());sel=json.loads((a.out/'selection.json').read_text());rr=rows(a.out/'comparison.csv')
    print('Status:',status,'Selected:',sel['selected'])
    for q in rows(a.out/'summary.csv'):
        if q['condition']!='overall':continue
        print(f"{q['profile']:17s} safe {q['safe']}/{q['n']} | critical violations {q['violations']} | retreats {q['retreats']} | mild full crossings {q['mild_complete_crossings']}/{q['mild_n']} | safe full crossing without any mission return {q['mild_safe_crossings_no_mission_return']}/{q['mild_n']} | deferred ticks {q['guard_deferred_ticks']}")
    by={(r['case'],r['profile']):r for r in rr};names=sorted({r['profile'] for r in rr if r['profile']!='compact'});print('\nMild missions (case indices for rendering):')
    for r in rr:
        if r['profile']!='compact' or not yes(r,'mild_target'):continue
        def fmt(q):
            if not q:return 'missing'
            action='full-crossing/no-return' if yes(q,'mild_safe_crossing_no_mission_return') else 'full-crossing' if yes(q,'mild_complete_crossing') else 'partial-entry' if yes(q,'mild_entered') else 'bypass/no-entry'
            return f"{'safe' if yes(q,'safe') else 'failed'}, {action}, {q['retreats']} retreats, {q['reverse_command_ticks']} reverse-command ticks"
        print(f"{int(r['case']):04d} {r['condition']} seed={r['seed']}: compact: {fmt(r)}")
        for n in names: print(f'     {n}: {fmt(by.get((r["case"],n)))}')
    if a.previous.is_file():
        prev={r['case_id']:r for r in rows(a.previous) if r['profile']=='compact'};matched=0;diff=[]
        for r in rr:
            if r['profile']!='compact' or r['case_id'] not in prev:continue
            old=prev[r['case_id']];matched+=1
            for k in ('safe','success','failure','violations','retreats','replans','strategic_reverts'):
                if r[k]!=old[k]:diff.append(dict(case_id=r['case_id'],field=k,previous=old[k],current=r[k]))
            for k,tol in [('time_s',1e-6),('distance_m',1e-5),('hazard_s',1e-6),('work_j',.01)]:
                if not math.isclose(float(r[k]),float(old[k]),abs_tol=tol,rel_tol=0):diff.append(dict(case_id=r['case_id'],field=k,previous=old[k],current=r[k]))
        print(f'\nPrevious Compact baseline overlap: {matched} missions; {len(diff)} metric differences.')
        (a.out/'baseline_reproduction.json').write_text(json.dumps(dict(matched=matched,differences=diff,pass_if_matched=matched>0 and not diff),indent=2))
        if diff:print('Investigate baseline differences before interpreting pilot improvement; see baseline_reproduction.json')
    else:print('\nPrevious screen CSV not found; baseline replication check skipped.')
    print('\nSelection requires safety non-regression AND at least one new full mild crossing without any mission return; null means not qualified.')
if __name__=='__main__':main()
