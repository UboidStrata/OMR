#!/usr/bin/env python3
"""Frozen, resumable native OMR / real ROS2 Nav2 comparison. No literature proxies."""
import argparse,copy,csv,os,sys,json,subprocess,zipfile,itertools,fcntl
from collections import Counter,defaultdict
from pathlib import Path
from focused_study import source_contract,execute,locked
from run_study import read,write,sha,require,csvout,new_cases
from run_campaign import safe_out,make_design,write_manifest,package_sources,digest
from report_campaign import folder
from benchmark_metrics import normalize,summary,compare_pairs,audit_pair
from nav2_profiles import BANK,dump_params
HERE=Path(__file__).resolve().parent
E=HERE/'protocols'
OMR=read(E/'omr_b.json');NATIVE={'omr_b':OMR,'reactive_matched':{**copy.deepcopy(OMR),'strategy':'reactive'}}
PAPERS=['TravSUITE','EVORA','WayFAST','SALON','STEP']

def doctor(out):
    r,prior,runtime=source_contract();safe_out(out,r)
    require(os.environ.get('ROS_DISTRO')=='jazzy','Source /opt/ros/jazzy/setup.bash first')
    subprocess.run(['/usr/bin/python3','-c','import rclpy,numpy,nav2_msgs,geometry_msgs,nav_msgs,sensor_msgs,tf2_ros'],check=True)
    import yaml
    versions=subprocess.check_output(['dpkg-query','-W','-f=${Package} ${Version}\n','ros-jazzy-*'],text=True)
    from study_runtime import REPO
    assets={str(p.relative_to(REPO)):sha(p) for p in (REPO/'assets/husky').rglob('*') if p.is_file()}
    require(bool(assets),'Missing Husky assets')
    env=dict(runtime=runtime,ros_packages=sorted(versions.splitlines()),assets=assets,source_hashes=package_sources(),evidence={str(p.relative_to(HERE)):sha(p) for p in E.glob('*.json')},base_yaml=sha(HERE/'nav2/archived_jazzy.yaml'))
    locked(out/'environment.json',env);return r,env

def prepare(out,r,env,cases,names,*,native_profiles=None,nav_profiles=None):
    native = NATIVE if native_profiles is None else native_profiles
    nav = BANK if nav_profiles is None else nav_profiles
    d=make_design(r,cases,'Frozen native OMR; real Nav2 with observation-only terrain input')
    m=dict(family='literature_core',maps=False,profiles={n:native[n] for n in names if n in native},nav_profiles={n:nav[n] for n in names if n in nav},methods=names,environment=digest(env))
    write_manifest(out,d,m)
    for n,p in m['nav_profiles'].items():
        locked(out/'profiles'/f'{n}.json',p);path=out/'profiles'/f'{n}.yaml';dump_params(p,path)
    return d,m

def probe(root,dev,domain):
    for n in BANK:
        o=root/'positive_controls'/n;marker=o/'costmap_probe.json';cfg=dev/'profiles'/f'{n}.yaml'
        if marker.exists() and read(marker).get('passed'):continue
        subprocess.run([sys.executable,str(HERE/'nav2/costmap_check.py'),'--params',str(cfg),'--out',str(o),'--domain',str(domain)],check=True,timeout=240)

def task(out,d,m,i,n,domain):
    c=d['cases'][i];f=folder(out,i,c,n);f.mkdir(parents=True,exist_ok=True);target=f/'result.json';trpath=f/'trace.json'
    if n in m['profiles']:
        metric,mode=execute(out,d,m,i,n,600);z=read(target);a=z['result']
        raw=dict(success=a['success'],failure=a.get('failure'),time_s=a['time'],distance_m=a['distance'],work_j=a['energy']['positive_work_j'],hazard_s=a['hazard_time'],violations=a['violations'],max_roll_deg=a.get('max_roll',0.),terminal_mechanism=metric['terminal_mechanism']);source=digest(m['profiles'][n]);sim_sha=z['simulator_sha256']
    else:
        path=out/'profiles'/f'{n}.yaml';casefile=f/'case.json';locked(casefile,c)
        if not(target.exists() and trpath.exists()):
            for q in f.glob('*.npz'):q.unlink()
            for q in ('paths.jsonl','result.json','trace.json'):
                if (f/q).exists():(f/q).unlink()
            env={**os.environ,'NAV2_TERRAIN_PROFILE':str(out/'profiles'/f'{n}.json'),'OMR_B_PROFILE':str(E/'omr_b.json'),'ROS_LOCALHOST_ONLY':'1','ROS_DOMAIN_ID':str(domain)}
            with (f/'worker.log').open('w') as w:
                subprocess.run([d['python'],str(HERE/'nav2/nav2_episode.py'),'--case-file',str(casefile),'--result',str(target),'--old-root',d['old_root'],'--new-root',d['new_root'],'--params',str(path),'--bridge-log',str(f/'bridge.log'),'--nav-log',str(f/'nav2.log'),'--domain',str(domain)],env=env,cwd=d['old_root'],stdout=w,stderr=subprocess.STDOUT,check=True,timeout=900)
        z=read(target);require(z['case']==c and z['terrain_profile']==m['nav_profiles'][n] and z['params_sha256']==sha(path),'Cached Nav2 configuration mismatch')
        require(z['map_messages']>0 and z['lidar_cloud_messages']>0 and z['sensor_counts_match_schedule'],'Missing Nav2 observation traffic')
        require(all(z['costmap_counts'].get(k,0)>0 for k in ('global','local')),'Missing internal Nav2 costmap traffic')
        raw={**z,'work_j':z['positive_work_j']};source=digest(dict(profile=m['nav_profiles'][n],params=sha(path)));sim_sha=z['physics_sha256']
    require(sim_sha==d['source_hashes']['new:omr/sim.py'],'Simulator identity mismatch')
    row=normalize(read(trpath),raw,c,n,case_index=i,source=source,simulation_sha=sim_sha)
    require(row['safe']==bool(z['safe']),'Safe outcome mismatch')
    if n in m['nav_profiles']:row.update(nav2_error=z.get('nav2_error_msg'),nav2_costmap_counts=z['costmap_counts'],nav2_graded_counts=z.get('costmap_graded_counts'),nav2_stale_command_ticks=z['stale_command_ticks'],nav2_map_evidence=z['map_evidence'])
    locked(f/'common_metrics.json',row);return row

def report(out,rows,names,expected):
    csvout(out/'comparison.csv',rows);groups={n:[x for x in rows if x['method']==n] for n in names};s=[]
    for n,rr in groups.items():
        if not rr:continue
        s.append(dict(method=n,condition='ALL',**summary(rr)))
        for label in sorted({x['condition'] for x in rr}):s.append(dict(method=n,condition=label,**summary([x for x in rr if x['condition']==label])))
    csvout(out/'summary.csv',s);csvout(out/'failure_cases.csv',[x for x in rows if not x['safe']]);csvout(out/'failure_breakdown.csv',[dict(method=n,reason=k,n=v) for n,rr in groups.items() for k,v in Counter(x['terminal_mechanism'] for x in rr if not x['safe']).items()]);pairs=[];aud=[]
    for a,b in itertools.combinations(names,2):
        if groups[a] and groups[b] and {q['case_id'] for q in groups[a]}=={q['case_id'] for q in groups[b]}:
            pairs.append(compare_pairs(groups[a],groups[b]))
    for i in sorted({x['case'] for x in rows}):
        rr=[x for x in rows if x['case']==i];ref=next(x for x in rr if x['method']=='omr_b')
        aud.extend(audit_pair(ref,x) for x in rr if x is not ref)
    csvout(out/'paired.csv',pairs);csvout(out/'fairness_audit.csv',aud)
    passed=all(all(v for k,v in q.items() if k not in ('case_id','reference','candidate')) for q in aud)
    write(out/'status.json',dict(completed=len(rows),expected=expected,complete=len(rows)==expected,fairness_passed=passed))
    require(passed,'Matched observation/physics contract failed')
    return {q['method']:q for q in s if q['condition']=='ALL'}

def run_bank(out,d,m,indices,domain):
    rows=[];names=m['methods'];expected=len(indices)*len(names)
    for i in indices:
        rr=[]
        for n in names:
            row=task(out,d,m,i,n,domain);rr.append(row);rows.append(row)
            print(f'[{len(rows)}/{expected}] {i:04} {n} safe={row["safe"]} reason={row["terminal_mechanism"]}',flush=True)
        for q in rr[1:]:
            audit=audit_pair(rr[0],q)
            if not all(v for k,v in audit.items() if k not in ('case_id','reference','candidate')):
                write(out/'fairness_failure.json',audit);raise RuntimeError(repr(audit))
    return report(out,rows,names,expected)

def pack(root,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file() and 'cases' not in p.relative_to(root).parts and p.suffix in ('.csv','.json','.yaml','.log') and p!=target:z.write(p,p.relative_to(root))
    print('Packed',target,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['doctor','pilot','seen','core','full','pack'],default='core');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--worlds',type=int,default=25);ap.add_argument('--domain',type=int,default=97);ap.add_argument('--zip');a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.stage=='full':raise SystemExit('BLOCKED: no verified native adapters/checkpoints for '+', '.join(PAPERS)+'. See adapters/INTEGRATION.md. No proxy results will be generated.')
    if a.stage=='pack':require(a.zip,'--zip required');pack(root,a.zip);return
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);r,env=doctor(root)
        if a.stage=='doctor':print('Environment checks passed. Live ROS costmap tests still required.');return
        seen=read(E/'seen_cases.json');dev=root/'seen_development';d,m=prepare(dev,r,env,seen['development'],list(NATIVE)+list(BANK));probe(root,dev,a.domain)
        if not (root/'pilot_pass.json').exists():
            inds=[next(i for i,c in enumerate(d['cases']) if c['label']==label) for label in ('nominal:visible','large_patch:visible')];run_bank(dev,d,m,inds,a.domain)
            for n in m['methods']:
                z=read(folder(dev,inds[0],d['cases'][inds[0]],n)/'result.json');require(type(z.get('safe')) is bool,'Missing nominal outcome: '+n)
                if not z['safe']:print('Nominal navigation failure retained: '+n,flush=True)
            locked(root/'pilot_pass.json',dict(passed=True,manifest=m['manifest_id'],cases=inds));print('Pilot passed. These episodes will be reused.')
        require(read(root/'pilot_pass.json')['manifest']==m['manifest_id'],'Pilot identity differs')
        if a.stage=='pilot':return
        scores=run_bank(dev,d,m,list(range(len(d['cases']))),a.domain)
        chosen=[]
        for frontend in ('independent','shared'):
            options=[n for n,p in BANK.items() if p['frontend']==frontend];chosen.append(min(options,key=lambda n:(scores[n]['balanced_loss'] if scores[n]['balanced_loss'] is not None else float('inf'),n)))
        frozen=dict(chosen=chosen,development_manifest=m['manifest_id'],development_summary_sha256=sha(dev/'summary.csv'),selection_rule='balanced loss on seen development only');locked(root/'frozen_nav2.json',frozen)
        names=list(NATIVE)+chosen;cal=root/'seen_calibration';d,m=prepare(cal,r,env,seen['calibration'],names);run_bank(cal,d,m,list(range(len(d['cases']))),a.domain)
        if a.stage=='core':
            require(a.worlds>=1,'Positive world count required');cases=new_cases(r,18081000,a.worlds);old=read(E/'excluded_worlds.json');require(not {c['seed'] for c in cases}&set(old['seeds']),'Seen seed overlap');require(not {c['physical_sha256'] for c in cases}&set(old['physical_sha256']),'Seen physical terrain overlap')
            o=root/'unseen_core';d,m=prepare(o,r,env,cases,names);run_bank(o,d,m,list(range(len(cases))),a.domain)
        if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
