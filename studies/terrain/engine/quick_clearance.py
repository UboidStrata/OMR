#!/usr/bin/env python3
"""20 geometry-only matched reruns, using exact archived pilot model and outcomes."""
import argparse,ast,csv,fcntl
from study_runtime import recorded
from pathlib import Path
import benchmark as b
import literature_mechanisms as lm
from run_study import read,write,require,csvout,sha
from benchmark_metrics import audit_pair,summary
from report_campaign import folder
E=Path(__file__).resolve().parent/'protocols'

def archived():
    rows=list(csv.DictReader(recorded('pilot_comparison.csv').open()))
    for q in rows:
        for k in ('safe','unsafe','success','sensor_schedule','distinct_mild_patch_present','distinct_mild_safe_crossing_no_reverse','sensor_contract'):
            q[k]=ast.literal_eval(q[k])
        for k in ('case','seed','sensor_seed','violations'):q[k]=int(q[k])
        for k in ('time_s','capped_time_s','work_j','distance_m','hazard_s','critical_exposure_s','rock_contact_s','soft_above_085_s'):q[k]=float(q[k])
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--zip',required=True);a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r,env=b.doctor(root);oldenv=read(E/'pilot_environment.json')
        for key in ('runtime','assets','ros_packages','base_yaml'):require(env[key]==oldenv[key],f'Previous pilot environment differs: {key}')
        model=E/'pilot_model.json';require(sha(model)=='0415f8cd65c61acbc6b536ae24abbae15118e60575464927cce0dd8d71e1f035','Pilot model mismatch')
        old=archived();lookup={(q['case'],q['method']):q for q in old};require(len(lookup)==40,'Unexpected archived pilot count')
        cases=read(E/'seen_cases.json')['development'];names=list(lm.PROFILES);inds=sorted({q['case'] for q in old});require(len(inds)==2,'Expected two pilot cases')
        out=root/'clearance';d,m=lm.prepare(out,r,env,cases,names,model);rows=[];pairs=[];audits=[]
        for i in inds:
            for n in names:
                before=lookup[i,n];after=lm.adapted_task(out,d,m,i,n,model)
                for ref in (before,lookup[i,'omr_b']):
                    audit=audit_pair(ref,after);require(all(v for k,v in audit.items() if k not in ('case_id','reference','candidate')),repr(audit));audits.append(audit)
                rows.append(after)
                pair=dict(case=i,condition=after['condition'],method=n)
                for key in ('safe','unsafe','violations','rock_contact_s','soft_above_085_s','time_s','capped_time_s','work_j','distance_m','terminal_mechanism'):
                    pair['before_'+key]=before[key];pair['after_'+key]=after[key]
                pairs.append(pair)
                f=folder(out,i,d['cases'][i],n);tr=read(f/'trace.json');ticks=tr['log']['diagnostics'];critical=[q for q in ticks if q['rock'] or q['soft']>.85 or q['slope']>32]
                if critical:
                    t=critical[0]['post_t'];write(f/'clearance_context.json',dict(first_critical_t=t,ticks=[q for q in ticks if abs(q['post_t']-t)<=1.5]))
                print(f'[{len(rows)}/20] {i:04} {n}: safe {before["safe"]}->{after["safe"]}; rock seconds {before["rock_contact_s"]:.1f}->{after["rock_contact_s"]:.1f}',flush=True)
        csvout(out/'comparison.csv',rows);csvout(out/'before_after.csv',pairs);csvout(out/'fairness_audit.csv',audits)
        sums=[]
        for n in names:
            pp=[q for q in pairs if q['method']==n]
            sums.append(dict(method=n,**{f'{side}_{key}':sum(q[f'{side}_{key}'] for q in pp) for side in ('before','after') for key in ('safe','unsafe','violations','rock_contact_s','soft_above_085_s','capped_time_s','work_j')}))
        csvout(out/'before_after_summary.csv',sums)
        write(root/'status.json',dict(complete=True,episodes=len(rows),fairness_checks=len(audits),old_model_sha=sha(model),old_comparison_sha=sharecorded('pilot_comparison.csv'),purpose='Geometry-only diagnostic; not independent performance validation'))
        lm.packaging(root,a.zip)
        import zipfile
        with zipfile.ZipFile(a.zip,'a',zipfile.ZIP_DEFLATED) as z:
            for p in out.glob('cases/*/*/clearance_context.json'):z.write(p,p.relative_to(root))
        print('Complete. Upload',a.zip,flush=True)
if __name__=='__main__':main()
