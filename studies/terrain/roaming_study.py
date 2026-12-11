#!/usr/bin/env python3
"""Persistent roaming study: frozen maps, sequential learning, held-out frozen-route missions."""
import argparse, concurrent.futures as cf, fcntl, gzip, hashlib, json, math, os, secrets, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
import terrain_bank as tb
import terrain_study as ts
import roaming_memory as rm
from next_study import profiles
from run_campaign import make_design
from focused_study import cmd_env
ROOT=Path(__file__).resolve().parent;HOME=Path.home()/'omr_pair_compare';PROFILE='combined_escape';P=profiles()[PROFILE]
GRADED=ts.read(ROOT/'graded_continue_profile.json')

def log(*a):print(*a,flush=True)
def req(ok,msg):ts.require(ok,msg)
def case_for(m,a,seed,start,goal,rule,tag):
    rng=np.random.default_rng(seed);dx,dy=np.subtract(goal,start);d=float(np.hypot(dx,dy));yaw=math.atan2(dy,dx)+float(rng.uniform(-.35,.35));yaw=math.atan2(math.sin(yaw),math.cos(yaw));st=list(map(float,start))+[yaw];goal=list(map(float,goal));q=np.linspace(st[:2],goal,max(2,int(d/.25)+1));s=a['soft'][rm.ij(q)];c=dict(recipe='frozen_sand_bank',family=m['id'],label=m['id'],map_id=m['id'],level=m['level'],endpoint_rule=rule,seed=m['map_seed'],sensor_seed=int(rng.integers(0,2**32,dtype=np.uint64)),start=st,goal=goal,bank_id=tb.manifest()['bank_id'],map_sha=m['sha256'],physical_sha256=tb.physical_hash(a,st,goal),hidden_sha256=tb.field_hash(a['hidden']),straight_m=d,direct_max_soft=float(s.max()),direct_intersects=bool((s>.15).any()),direct_critical=bool((s>.85).any()),roam_tag=tag);c['id']=tb.stable(c)[:20];return c

def pool_points(a):
    # Evaluator-only spawn and final endpoint admissibility. No soft field is
    # passed to memory, exploration scoring or the final route planner.
    clear=(distance_transform_edt(a['soft']<=.08)*tb.RES>=2.5)&(abs(tb.X)<=33)&(abs(tb.Y)<=32);return np.c_[tb.X[clear],tb.Y[clear]]

def final_cases(m,a,seed,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,m['map_seed'],719]));points=pool_points(a);left=points[points[:,0]<=-23];right=points[points[:,0]>=23];out=[]
    req(len(left)>0 and len(right)>0,'No opposite-side firm endpoints')
    for j in range(n):
        for _ in range(10000):
            st=left[rng.integers(len(left))];go=right[rng.integers(len(right))];
            if np.linalg.norm(st-go)>=50 and all(np.linalg.norm(st-np.asarray(c['start'][:2]))>=5 and np.linalg.norm(go-np.asarray(c['goal']))>=5 for c in out):break
        else:raise RuntimeError('No distinct opposite-side final endpoint pair')
        out.append(case_for(m,a,int(rng.integers(2**32)),st,go,'heldout_opposite_sides',f'final_{j+1:02d}'))
    return out

def explore_case(m,a,seed,j,mem,used):
    rng=np.random.default_rng(np.random.SeedSequence([seed,m['map_seed'],j,177]));points=pool_points(a);f=rm.fields(mem);candidates=[]
    # Vary starting side and y band systematically. Roaming goals may be
    # on unverified sand; this is a deliberate exploration challenge, not oracle navigation.
    side=j%4;band=(j//4)%3
    masks=[points[:,0]<-18,points[:,0]>18,points[:,1]<-18,points[:,1]>18];p=points[masks[side]]
    if not len(p):p=points
    if side<2:
        b=p[(p[:,1]>=-33+22*band)&(p[:,1]<-33+22*(band+1))]
    else:b=p[(p[:,0]>=-33+22*band)&(p[:,0]<-33+22*(band+1))]
    if len(b):p=b
    for _ in range(180):
        st=p[rng.integers(len(p))];go=np.round(rng.uniform(-32,32,2)*2)/2;dist=float(np.linalg.norm(go-st));
        if dist<30 or f['bad'][rm.ij(go)] or any(np.linalg.norm(st-np.asarray(c['start'][:2]))<3 and np.linalg.norm(go-np.asarray(c['goal']))<5 for c in used):continue
        line=np.linspace(st,go,max(2,int(dist)+1));cells=rm.ij(line);unknown=~f['known'][cells];untested=f['known'][cells]&(f['p'][cells]>.32)&~f['contact'][cells];bad=f['bad'][cells];
        # Near-route acquisition proxy only; actual OMR remains free to detour.
        score=float(1.5*unknown.mean()+1.3*untested.mean()-.9*bad.mean()+.25*(not f['known'][rm.ij(go)])+.12*rng.random())
        if j%4==3:score=float(rng.random()-.8*bad.mean()) # independent roaming coverage control
        candidates.append((score,st,go))
    req(candidates,'No exploration endpoint candidate');_,st,go=max(candidates,key=lambda x:x[0]);return case_for(m,a,int(rng.integers(2**32)),st,go,'adaptive_roaming',f'explore_{j+1:02d}')

def read_trace(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def gzip_trace(src,dst):
    tmp=dst.with_name(dst.name+'.tmp');
    with src.open('rb') as a,gzip.open(tmp,'wb',compresslevel=3) as b:shutil.copyfileobj(a,b)
    tmp.replace(dst)

def episode(root,c,mode,mem,r,a,route_spec=None, *, strict=False):
    name, profile = ("graded_continue", GRADED) if strict else (PROFILE, P)
    root.mkdir(parents=True,exist_ok=True);d=make_design(r,[c],'roaming: '+mode);ts.frozen(root/'design.json',d);ts.frozen(root/'profiles'/f'{name}.json',profile);ts.frozen(root/'case.json',c)
    key=dict(evidence='direct' if strict else 'local_inference',mode=mode,memory_sha=rm.digest(mem) if mode!='baseline' else None,route=route_spec,camera=bool(a.camera and mode=='final'))
    ts.frozen(root/'contract.json',key);receipt=root/'receipt.json';rp=root/'result.json';tp=root/'trace.json';gz=root/'trace.json.gz';obs=root/'observations.npz';mp=root/'input_memory.npz'
    if mode!='baseline':
        if mp.exists():req(rm.digest(rm.load(mp))==key['memory_sha'],'Input map mismatch')
        else:rm.save(mp,mem)
    if route_spec is not None:ts.frozen(root/'route.json',route_spec)
    if receipt.exists():
        rec=ts.read(receipt);req(all((root/k).is_file() and tb.sha(root/k)==v for k,v in rec.items()),'Cached episode checksum mismatch '+str(root));z=ts.read(rp);tr=read_trace(gz)
    else:
        for p in (rp,tp,gz,obs):p.unlink(missing_ok=True)
        if (root/'camera_frames').exists():shutil.rmtree(root/'camera_frames')
        env=cmd_env(root,name,tp)
        for k in ('ROAM_MODE','ROAM_MEMORY','ROAM_ROUTE','ROAM_OBSERVATIONS','ROAM_LIVE','ROAM_EVIDENCE','SAND_CAMERA_DIR'):env.pop(k,None)
        if mode!='baseline':env.update(ROAM_MODE=mode,ROAM_MEMORY=str(mp),ROAM_OBSERVATIONS=str(obs))
        if strict and mode!='baseline':env.update(ROAM_EVIDENCE='direct',ROAM_LIVE=str(root/'live_evidence.npz'))
        if mode=='final':env['ROAM_ROUTE']=str(root/'route.json')
        if key['camera']:env['SAND_CAMERA_DIR']=str(root/'camera_frames')
        with (root/'worker.log').open('w') as w:subprocess.run(ts.command(d,root,0,profile,rp),cwd=d['old_root'],env=env,stdout=w,stderr=subprocess.STDOUT,check=True,timeout=a.timeout)
        z,tr=ts.read(rp),ts.read(tp);ts.trace_valid(z,tr,d,0,profile)
        if mode!='baseline':req(tr['audit']['roaming']['memory_sha']==key['memory_sha'] and tr['audit']['roaming']['mode']==mode,'Wrong worker memory');
        if mode=='explore':rm.load(obs,rm.OBS)
        gzip_trace(tp,gz);files=[rp,gz]+(([obs,root/'live_evidence.npz'] if strict else [obs]) if mode=='explore' else []);tb.dump(receipt,{p.name:tb.sha(p) for p in files});tp.unlink()
    ts.trace_valid(z,tr,d,0,profile)
    if mode!='baseline':req(tr['audit']['roaming']['memory_sha']==key['memory_sha'] and tr['audit']['roaming']['mode']==mode,'Cached wrong map/mode')
    diag=tr['log']['diagnostics'];r0=z['result'];v=np.asarray([q['final_command'][0] for q in diag]);p=np.asarray([q['pre_pose'][:2] for q in diag]);last=np.asarray([q['post_xy'] for q in diag]);dy=np.linalg.norm(last-p,axis=1);neg=int((v<-.00001).sum());replans=int(r0.get('n_replans',0));safe=bool(z['safe']);planned=None if route_spec is None else route_spec['route'];
    if mode=='final':
        req(z.get('controller_stats',{}).get('rescue_commands',0)==0,'Unexpected hybrid rescue command')
        req(neg==0,'Final mode dispatched reverse command');req(not tr['audit'].get('replan_requests'),'Unexpected online replan in final');req(r0.get('n_reverts',0)==0 and r0.get('n_mobility_returns',0)==0,'Unexpected final recovery');req(replans<=1,'Multiple final route commits');req(tr['audit']['roaming']['route']==route_spec,'Route identity mismatch')
    camera=ts.encode_camera(root,a.playback) if key['camera'] else 'disabled'
    row=dict(map=c['map_id'],level=c['level'],trial=c['roam_tag'],mode=mode,case_id=c['id'],map_sha=c['map_sha'],physical_sha=c['physical_sha256'],sensor_seed=c['sensor_seed'],memory_sha=key['memory_sha'],safe=safe,goal=bool(r0['success']),critical_ticks=int(r0['violations']),failure=r0.get('failure') or '',abort=tr['audit'].get('roaming',{}).get('abort') or '',time_s=float(r0['time']),distance_m=float(r0['distance']),work_j=float(r0['energy']['positive_work_j']),retreats=int(r0.get('n_mobility_returns',0)),strategic_reverts=int(r0.get('n_reverts',0)),reverse_command_ticks=neg,reverse_command_m=float(dy[v<-.00001].sum()),actual_backward_speed_ticks=int(sum(q['proprio']['v']<-.10 for q in diag)),replans=replans,straight_m=c['straight_m'],path_ratio=float(r0['distance']/c['straight_m']),planned_m=None if planned is None else planned['length_m'],planned_cost=None if planned is None else planned['grid_cost'],route_found=None if route_spec is None else planned is not None,final_distance_m=float(np.linalg.norm(last[-1]-np.asarray(c['goal']))),camera=camera)
    tb.dump(root/'summary.json',row);return row

def map_study(m,r,a,out):
    base=out/'maps'/m['id'];base.mkdir(parents=True,exist_ok=True);arr=tb.load_map(m);mem=rm.empty();held=final_cases(m,arr,a.seed,a.finals);ts.frozen(base/'heldout_cases.json',held);rows=[];used=[];curve=[]
    for j in range(a.max_roams):
        c=explore_case(m,arr,a.seed,j,mem,used);used.append(c);folder=base/'exploration'/f'{j+1:02d}';row=episode(folder,c,'explore',mem,r,a);before=rm.fields(mem);prev_cov=rm.coverage(mem);ob=rm.load(folder/'observations.npz',rm.OBS);mem=rm.merge(mem,ob);rm.save(folder/'memory_after.npz',mem);cov=rm.coverage(mem);after=rm.fields(mem);curve.append(dict(map=m['id'],level=m['level'],round=j+1,**cov,new_known_cells=int((after['known']&~before['known']).sum()),new_bad_cells=int((after['bad']&~before['bad']).sum()),new_stable_cells=int((after['good']&~before['good']).sum()),new_contact_samples=int(ob['contact_n'].sum()),local_bad_evidence_cells=int((ob['bad_n']>=3).sum()),memory_sha=rm.digest(mem),goal=row['goal'],safe=row['safe'],critical_ticks=row['critical_ticks'],failure=row['failure']));rows.append(row);ts.csvout(base/'learning_curve.csv',curve);ts.csvout(base/'exploration_results.csv',rows);log(m['id'],f'ROAM {j+1}/{a.max_roams}',f"safe={row['safe']} coverage={cov['observed_or_local_inference']:.1%} contact={cov['contact_neighbourhood']:.1%} bad={cov['blocked_from_bad_contact']:.1%}")
        # Coverage-only stopping. No held-out route or outcome is used here.
        if j+1>=a.min_roams and cov['observed_or_local_inference']>=a.coverage and cov['suspected_soft_contact']>=a.soft_contact:break
    freeze=dict(map=m['id'],map_sha=m['sha256'],rounds=len(rows),memory_sha=rm.digest(mem),coverage=rm.coverage(mem));ts.frozen(base/'frozen_manifest.json',freeze)
    fm=base/'frozen_memory.npz'
    if fm.exists():req(rm.digest(rm.load(fm))==freeze['memory_sha'],'Frozen memory changed')
    else:rm.save(fm,mem)
    # Offline evaluator only, strictly after freeze. These values are never used
    # in route construction, stopping, exploration choices or policy inputs.
    ff=rm.fields(mem);truth=arr['soft'];severe=(truth>.85)&rm.INTERIOR;mild=(truth>=.15)&(truth<=.5)&rm.INTERIOR
    frac=lambda mask,den:float((mask&den).sum()/den.sum()) if den.any() else None
    tb.dump(base/'map_evaluation.json',dict(map=m['id'],level=m['level'],**freeze['coverage'],rounds=freeze['rounds'],coverage_target_met=freeze['coverage']['observed_or_local_inference']>=a.coverage,soft_contact_target_met=freeze['coverage']['suspected_soft_contact']>=a.soft_contact,severe_cells=int(severe.sum()),severe_marked_bad_fraction=frac(ff['bad'],severe),severe_excluded_from_final_fraction=frac(~ff['allowed'],severe),severe_incorrectly_final_eligible_fraction=frac(ff['allowed'],severe),mild_final_eligible_fraction=frac(ff['allowed'],mild),mild_supported_fraction=frac(ff['supported'],mild)))
    finals=[]
    for j,c in enumerate(held,1):
        route,reason=rm.route(mem,c['start'],c['goal']);spec=dict(route=route,reason=reason,memory_sha=freeze['memory_sha']);folder=base/'heldout'/f'{j:02d}'
        b=episode(folder/'baseline',c,'baseline',mem,r,a);q=episode(folder/'learned',c,'final',mem,r,a,spec);req(all(b[k]==q[k] for k in ('case_id','physical_sha','map_sha','sensor_seed')),'Unmatched final pair');finals.extend([b,q]);req(rm.digest(mem)==freeze['memory_sha'],'Final mutated memory');log(m['id'],f'HELDOUT {j}/{a.finals}',f"baseline={b['safe']} learned={q['safe']} no_reverse={q['reverse_command_ticks']==0} route={q['route_found']} abort={q['abort']}")
    ts.csvout(base/'heldout_results.csv',finals);tb.dump(base/'complete.json',dict(frozen=freeze,exploration=len(rows),heldout=len(finals)));return rows,curve,finals

def collect(out,maps,a,errors):
    curves=[];explore=[];final=[];map_evals=[];complete=0
    for m in maps:
        base=out/'maps'/m['id'];
        for f in sorted((base/'exploration').glob('*/summary.json')):explore.append(ts.read(f))
        for f in sorted((base/'heldout').glob('*/*/summary.json')):final.append(ts.read(f))
        if (base/'learning_curve.csv').exists():
            import csv
            with (base/'learning_curve.csv').open() as f:curves.extend(list(csv.DictReader(f)))
        complete+=int((base/'complete.json').exists())
        if (base/'map_evaluation.json').exists():map_evals.append(ts.read(base/'map_evaluation.json'))
    ts.csvout(out/'map_evaluation.csv',map_evals);ts.csvout(out/'exploration_results.csv',explore);ts.csvout(out/'learning_curves.csv',curves);ts.csvout(out/'heldout_results.csv',final);ss=[]
    for mode in ('baseline','final'):
        for level in ['ALL',1,2,3,4]:
            z=[q for q in final if q['mode']==mode and (level=='ALL' or q['level']==level)];n=len(z);s=sum(q['safe'] for q in z)
            if n:ss.append(dict(mode=mode,level=level,episodes=n,safe=s,safe_rate=s/n,goal=sum(q['goal'] for q in z),critical_ticks=sum(q['critical_ticks'] for q in z),reverse_ticks=sum(q['reverse_command_ticks'] for q in z),no_reverse_safe=sum(q['safe'] and q['reverse_command_ticks']==0 for q in z),mean_capped_s=sum(q['time_s'] if q['safe'] else 160 for q in z)/n,work_per_safe_j=sum(q['work_j'] for q in z)/s if s else None))
    ts.csvout(out/'heldout_summary.csv',ss);pairs=[]
    for m in maps:
        by={(q['trial'],q['mode']):q for q in final if q['map']==m['id']}
        for j in range(1,a.finals+1):
            k=f'final_{j:02d}';b=by.get((k,'baseline'));q=by.get((k,'final'))
            if b and q:pairs.append(dict(map=m['id'],level=m['level'],trial=k,baseline_safe=b['safe'],learned_safe=q['safe'],delta_critical=q['critical_ticks']-b['critical_ticks'],delta_reverse_ticks=q['reverse_command_ticks']-b['reverse_command_ticks'],delta_time_s=q['time_s']-b['time_s'],delta_distance_m=q['distance_m']-b['distance_m'],delta_work_j=q['work_j']-b['work_j'],final_abort=q['abort'],route_found=q['route_found']))
    ts.csvout(out/'matched_pairs.csv',pairs);tb.dump(out/'status.json',dict(maps_complete=complete,maps_expected=len(maps),roams=len(explore),heldout=len(final),heldout_expected=2*a.finals*len(maps),simulation_complete=complete==len(maps) and len(final)==2*a.finals*len(maps) and not errors,errors=errors));return final

def package(out,target):
    target=target.resolve();req(out not in target.parents,'Archive must be outside results directory');target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.tmp');
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.suffix in ('.mp4','.jpg','.png') or p.name in ('run.log','process.pid','.lock') or 'camera_frames' in p.parts or p.name.endswith('.tmp'):continue
            # Keep every compact observation, frozen memory, selected mission,
            # full heldout trace, and summary; omit bulky exploration raw traces
            # from transfer archive (all remain locally).
            if 'exploration' in p.parts and p.name in ('trace.json.gz','input_memory.npz','memory_after.npz'):continue
            z.write(p,p.relative_to(out))
    tmp.replace(target);log('PACKED',target)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['check','run','videos','pack'],default='run');p.add_argument('--out',type=Path,default=HOME/'results'/'roaming_v1');p.add_argument('--old-root',type=Path,default=ts.DECISION);p.add_argument('--new-root',type=Path,default=ts.PHYSICS);p.add_argument('--seed',type=int,default=2026121001);p.add_argument('--min-roams',type=int,default=12);p.add_argument('--max-roams',type=int,default=18);p.add_argument('--coverage',type=float,default=.95);p.add_argument('--soft-contact',type=float,default=.45);p.add_argument('--finals',type=int,default=2);p.add_argument('--jobs',type=int,default=2);p.add_argument('--limit',type=int,default=1);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--playback',type=float,default=6.);p.add_argument('--camera',action='store_true');p.add_argument('--no-videos',action='store_true');p.add_argument('--zip',type=Path);a=p.parse_args();req(1<=a.limit<=48 and 1<=a.min_roams<=a.max_roams and 1<=a.finals<=5 and a.jobs>=1 and 0<a.coverage<=1 and 0<=a.soft_contact<=1 and a.playback>0,'Invalid options');out=a.out.resolve();req(all(out!=q and out not in q.parents and q not in out.parents for q in [ROOT,a.old_root.resolve(),a.new_root.resolve()]),'Use separate output');out.mkdir(parents=True,exist_ok=True)
    if a.stage=='pack':req(a.zip is not None,'--zip required');package(out,a.zip);return
    if a.stage=='videos':
        from roaming_video import render_all
        render_all(out,a.playback);return
    validation=tb.validate();maps=[m for m in tb.manifest()['maps'] if m['level']<=4][:a.limit];log('PASS frozen LARGE V2 bank; selected',len(maps),'maps, Levels 1–4 only');r=ts.source_design(a);log('PASS',len(r['source_hashes']),'native source hashes')
    if a.stage=='check':
        for m in maps:
            ar=tb.load_map(m);f=final_cases(m,ar,a.seed,a.finals);e=explore_case(m,ar,a.seed,0,rm.empty(),[]);req(all(c['straight_m']>=50 and c['start'][0]<=-23 and c['goal'][0]>=23 for c in f),'Invalid heldout endpoints');req(all(c['map_sha']==e['map_sha'] for c in f),'Map identity changed')
        log('PASS distinct exploration and opposite-side heldout endpoint banks');return
    req(a.no_videos or shutil.which('ffmpeg'),'FFmpeg required for videos; use --no-videos to defer');req(not a.camera or shutil.which('ffmpeg'),'FFmpeg needed for chase camera');
    # Freeze protocol before any episode, require identical resume parameters.
    protocol=dict(bank_id=tb.manifest()['bank_id'],maps=[m['id'] for m in maps],seed=a.seed,min_roams=a.min_roams,max_roams=a.max_roams,coverage=a.coverage,soft_contact=a.soft_contact,finals=a.finals,profile=P,source_hashes=r['source_hashes'],package=ts.package_hashes(),camera=a.camera,playback=a.playback)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);ts.frozen(out/'protocol.json',protocol);errors=[]
    try:
        # Distinct maps may run concurrently; each map's learning remains serial.
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
            fut={pool.submit(map_study,m,r,a,out):m for m in maps}
            for f in cf.as_completed(fut):
                m=fut[f]
                try:f.result();log('MAP COMPLETE',m['id'])
                except Exception as e:errors.append(dict(map=m['id'],error=repr(e),traceback=traceback.format_exc()));log('ERROR',m['id'],repr(e))
                collect(out,maps,a,errors)
        collect(out,maps,a,errors)
        if a.zip:package(out,a.zip)
        if not a.no_videos:
            from roaming_video import render_all
            render_all(out,a.playback)
            if a.zip:package(out,a.zip)
        req(not errors,'Incomplete maps; inspect status/errors and worker.log; resume same command')
    finally:
        lock.close()
if __name__=='__main__':main()
