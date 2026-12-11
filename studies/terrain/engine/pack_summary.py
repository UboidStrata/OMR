#!/usr/bin/env python3
"""Pack small, portable reports; do not include videos, map arrays or raw traces."""
import argparse,zipfile
from pathlib import Path
from run_study import read
from report_campaign import folder

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True);p.add_argument('--details',action='store_true',help='Include individual action/cost/recovery CSVs for selected historical profiles and all their failures');a=p.parse_args();out=a.out.resolve();target=a.zip.expanduser().resolve();target.parent.mkdir(parents=True,exist_ok=True)
    files=['comparison.csv','summary.csv','ranking.csv','paired.csv','case_pairs.csv','first_divergences.csv','failure_cases.csv','failure_breakdown.csv','case_best_observed.csv','factorial_effects.csv','factorial_contrasts.csv','factorial_interactions.csv','fairness_audit.csv','selection.json','status.json','errors.json','manifest.json','design.json','diagnostic_report.md']
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in files:
            f=out/name
            if f.is_file():z.write(f,name)
        if a.details:
            d=read(out/'design.json');m=read(out/'manifest.json');core=['compact','guard_balanced','local_direct','local_direct_narrow','reactive_compact','reactive_guard_balanced']
            core+=list(m.get('aliases',{}).values()) if m['family']=='validate' else []
            for i,c in enumerate(d['cases']):
                for n in set(core)&set(m['profiles']):
                    f=folder(out,i,c,n)
                    if not (f/'metrics.json').exists():continue
                    q=read(f/'metrics.json')
                    if q['safe'] and c['label'] not in ('stress:heterogeneous','stress:mild_shortcut','ladder:mild_hidden'):continue
                    for name in ['explanation.md','actions.csv','commit_costs.csv','decision_candidates.csv','recovery_events.csv','policy_checks.csv','policy_steps.csv','belief_regions.csv','replay_check.json']:
                        path=f/name
                        if path.is_file():z.write(path,str(path.relative_to(out)))
    print(f'{target}: {target.stat().st_size/1024/1024:.2f} MiB')
if __name__=='__main__':main()
