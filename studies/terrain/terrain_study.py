#!/usr/bin/env python3
"""60 frozen maps, variable endpoints, native OMR traversal and visual diagnostics."""
import argparse,concurrent.futures as cf,csv,datetime,hashlib,json,os,secrets,shutil,subprocess,sys,traceback
from pathlib import Path
import numpy as np
import terrain_bank as tb
ROOT=Path(__file__).resolve().parent;ENGINE=ROOT/'engine';HOME=Path.home()/'omr_pair_compare'
sys.path.insert(0,str(ENGINE))
from run_study import refcode
from run_campaign import make_design,native_sources,digest
from next_study import profiles
from focused_study import cmd_env
from visualize import previews,render
from study_runtime import DECISION, PHYSICS, design as runtime_design

def read(p):return json.loads(Path(p).read_text())
def require(ok,msg):tb.require(ok,msg)
def csvout(p,rows):
    if not rows:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');keys=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(p)
def frozen(p,v):
    if p.exists():require(read(p)==v,'Frozen record changed: '+str(p))
    else:tb.dump(p,v)
def source_design(a):
    return runtime_design(read(ENGINE/'reference_design.json'), a.old_root, a.new_root)

def package_hashes():return {str(p.relative_to(ROOT)):tb.sha(p) for p in sorted(ROOT.rglob('*.py')) if '__pycache__' not in p.parts}
def command(d,out,i,profile,dest,probe=False):
    j=2*i+int(profile['controller']=='original_pp');return [sys.executable,str(ENGINE/'terrain_worker.py'),'--design',str(out/'design.json'),'--index',str(j),'--output',str(dest),'--old-root',d['old_root'],'--new-root',d['new_root']]+(['--probe'] if probe else [])
def trace_valid(z,tr,d,i,p):
    j=2*i+int(p['controller']=='original_pp');c=d['cases'][i];require(refcode.validate_row(z,d['jobs'][j],d,j) and z['selective_profile']==p,'Episode identity mismatch');ta=tr['terrain'];m=next(m for m in tb.manifest()['maps'] if m['id']==c['map_id']);a=tb.load_map(m)
    require(np.array_equal(np.asarray(ta['soft'],np.float32),a['soft']) and np.array_equal(np.asarray(ta['rock'],bool),a['rock']) and np.array_equal(np.asarray(ta['hidden'],bool),a['hidden']),'Simulated terrain mismatch')
    require(ta['start']==c['start'] and ta['goal']==c['goal'],'Endpoint mismatch');cfg=tr['audit']['resolved_config'];require(cfg.get('information_mode','normal')=='normal' and cfg['feasibility_mode']=='checked' and cfg['mobility_guard'] and cfg['mobility_return_scope']=='independent','Safety contract mismatch')
    require(all(cfg.get(k)==v for k,v in p['overrides'].items()),'Profile override mismatch');require(tr['audit']['policy']==p['strategy'] and tr['audit']['controller']==p['controller'],'Wrong policy/controller');require(len(tr['log']['diagnostics'])>0,'Empty actual motion trace')

def encode_camera(f,playback):
    frames=f/'camera_frames';movie=f/'husky_chase.mp4'
    if movie.exists():return 'saved'
    if not frames.exists():return 'disabled'
    if (frames/'error.txt').exists():return 'camera_error: '+(frames/'error.txt').read_text()
    if not list(frames.glob('frame_*.jpg')):return 'no_frames'
    tmp=f/'husky_chase.tmp.mp4';p=subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate',str(5*playback),'-i',str(frames/'frame_%06d.jpg'),'-c:v','libx264','-pix_fmt','yuv420p','-threads','2',str(tmp)],capture_output=True,text=True)
    if p.returncode:return 'encode_error: '+p.stderr[-300:]
    tmp.replace(movie);shutil.rmtree(frames);return 'saved'

def execute(d,out,i,name,p,a):
    c=d['cases'][i];f=out/'missions'/c['map_id']/name;f.mkdir(parents=True,exist_ok=True);rp=f/'result.json';tp=f/'trace.json';receipt=f/'receipt.json'
    if receipt.exists():
        require(rp.exists() and tp.exists(),'Missing verified trace');r=read(receipt);require(r=={'result':tb.sha(rp),'trace':tb.sha(tp)},'Cached trace checksum mismatch');z,tr=read(rp),read(tp);trace_valid(z,tr,d,i,p)
    else:
        # A completed episode with both files may survive an interruption during validation.
        if not (rp.exists() and tp.exists()):
            for x in (rp,tp):x.unlink(missing_ok=True)
            if (f/'camera_frames').exists():shutil.rmtree(f/'camera_frames')
            env=cmd_env(out,name,tp);env.pop('SAND_CAMERA_DIR',None)
            if not a.no_camera:env['SAND_CAMERA_DIR']=str(f/'camera_frames')
            with (f/'worker.log').open('w') as w:subprocess.run(command(d,out,i,p,rp),env=env,cwd=d['old_root'],stdout=w,stderr=subprocess.STDOUT,check=True,timeout=a.timeout)
        z,tr=read(rp),read(tp);trace_valid(z,tr,d,i,p);tb.dump(receipt,{'result':tb.sha(rp),'trace':tb.sha(tp)})
    camera=encode_camera(f,a.playback) if not a.no_camera else 'disabled'
    r=z['result'];l=tr['log'];soft=np.asarray(l['soft_gt']);xy=np.c_[l['x'],l['y']];dx=np.linalg.norm(np.diff(np.vstack([c['start'][:2],xy]),axis=0),axis=1);row=dict(map=c['map_id'],level=c['level'],profile=name,safe=z['safe'],goal=r['success'],failure=r.get('failure') or '',time_s=r['time'],distance_m=r['distance'],work_j=r['energy']['positive_work_j'],critical_ticks=r['violations'],retreats=r['n_mobility_returns'],straight_m=c['straight_m'],endpoint_rule=c['endpoint_rule'],direct_intersects=c['direct_intersects'],direct_max_soft=c['direct_max_soft'],actual_sand_contact=bool((soft>.15).any()),actual_peak_soft=float(soft.max()),mild_m=float(dx[(soft>=.15)&(soft<=.5)].sum()),moderate_m=float(dx[(soft>.5)&(soft<=.85)].sum()),severe_m=float(dx[soft>.85].sum()),start_x=c['start'][0],start_y=c['start'][1],goal_x=c['goal'][0],goal_y=c['goal'][1],map_sha=c['map_sha'],physical_sha=c['physical_sha256'],sensor_seed=c['sensor_seed'],camera=camera)
    tb.dump(f/'summary.json',row);return row

def summarize(out,rows,expected,errors):
    rows=sorted(rows,key=lambda r:(r['map'],r['profile']));csvout(out/'mission_results.csv',rows);ss=[]
    for name in sorted({r['profile'] for r in rows}):
        for lev in ['ALL',1,2,3,4,5]:
            rr=[r for r in rows if r['profile']==name and (lev=='ALL' or r['level']==lev)];n=len(rr)
            if not n:continue
            safe=sum(r['safe'] for r in rr);ss.append(dict(profile=name,level=lev,n=n,safe=safe,safe_rate=safe/n,goals=sum(r['goal'] for r in rr),critical_ticks=sum(r['critical_ticks'] for r in rr),sand_contact=sum(r['actual_sand_contact'] for r in rr),direct_intersections=sum(r['direct_intersects'] for r in rr),mean_capped_s=sum(r['time_s'] if r['safe'] else 160 for r in rr)/n,work_per_safe_delivery_j=sum(r['work_j'] for r in rr)/safe if safe else None))
    csvout(out/'level_summary.csv',ss);tb.dump(out/'errors.json',errors);tb.dump(out/'status.json',dict(completed=len(rows),expected=expected,simulation_complete=len(rows)==expected and not errors,errors=errors))
    paired=[];by={(r['map'],r['profile']):r for r in rows}
    for m in sorted({r['map'] for r in rows}):
        b=by.get((m,'omr_b'));c=by.get((m,'combined_escape'))
        if b and c:
            require(all(b[k]==c[k] for k in ('map_sha','physical_sha','sensor_seed','start_x','start_y','goal_x','goal_y')),'Unmatched pair');paired.append(dict(map=m,level=b['level'],baseline_safe=b['safe'],combined_safe=c['safe'],delta_critical=c['critical_ticks']-b['critical_ticks'],delta_time_s=c['time_s']-b['time_s'],delta_work_j=c['work_j']-b['work_j'],matched=True))
    csvout(out/'paired_results.csv',paired)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['check','preview','run'],default='run');p.add_argument('--out',type=Path,default=HOME/'results'/'terrain60_large_v2');p.add_argument('--old-root',type=Path,default=DECISION);p.add_argument('--new-root',type=Path,default=PHYSICS);p.add_argument('--run-id');p.add_argument('--mission-seed',type=int);p.add_argument('--mission-mode',choices=['random','mixed','crossing'],default=None);p.add_argument('--profiles',choices=['combined','both'],default=None);p.add_argument('--limit',type=int,default=60);p.add_argument('--jobs',type=int,default=2);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--playback',type=float,default=4);p.add_argument('--no-camera',action='store_true');p.add_argument('--no-video',action='store_true');a=p.parse_args();require(a.jobs>0 and 1<=a.limit<=60 and a.playback>0,'Invalid jobs/limit/playback');base=a.out.expanduser().resolve();require(all(base!=q and q not in base.parents and base not in q.parents for q in [ROOT,a.old_root.resolve(),a.new_root.resolve()]),'Output must not overwrite source/bank');base.mkdir(parents=True,exist_ok=True)
    rows=tb.validate();csvout(base/'map_validation.csv',rows);print('PASS 60/60 immutable maps: 12 per level; geometry, severity, fade, edge margin, endpoint connectivity, hashes',flush=True)
    if a.stage=='check':
        from size_audit import audit
        audit(base)
        c=tb.missions(72381001,'random');d=tb.missions(72381002,'random');challenge=tb.missions(72381001,'crossing');mixed=tb.missions(72381001,'mixed')
        require(all(x['map_sha']==y['map_sha'] and x['start']!=y['start'] and x['goal']!=y['goal'] for x,y in zip(c,d)),'Endpoint independence failed')
        require(all(x['direct_intersects'] for x in challenge),'Challenge coverage failed')
        checks=dict(bank_id=tb.manifest()['bank_id'],maps=60,levels=5,maps_per_level=12,all_map_hashes_pass=True,all_60_starts_changed=True,all_60_goals_changed=True,random_direct_intersections=sum(x['direct_intersects'] for x in c),mixed_direct_intersections=sum(x['direct_intersects'] for x in mixed),crossing_direct_intersections=60)
        if a.old_root.exists() and a.new_root.exists():
            native=source_design(a);checks['native_source_hashes_pass']=len(native['source_hashes'])
            sys.path.insert(0,str(a.old_root.resolve()))
            from omr.calibration import physical_identity
            for case in c+challenge:
                z=tb.native_terrain(case);require(physical_identity(z)==case['physical_sha256'] and tb.field_hash(z.hidden)==case['hidden_sha256'],'Native terrain identity mismatch: '+case['map_id'])
            checks['native_terrain_identity_pass']=len(c+challenge);print('PASS 120 native physical/visibility terrain identities',flush=True)
        else:
            checks['native_source_hashes_pass']=0;checks['native_terrain_identity_pass']=0;print('WARNING native roots missing; native checks skipped. Set --old-root and --new-root before simulation.',flush=True)
        tb.dump(base/'verification.json',checks);print('PASS randomized endpoints, frozen map identity, crossing coverage:',checks,flush=True);return
    if a.stage=='preview':
        previews(base/'frozen_map_previews');print('Map previews saved:',base/'frozen_map_previews',flush=True)
        if a.mission_seed is not None or a.mission_mode is not None:
            seed=a.mission_seed if a.mission_seed is not None else 72381001;mode=a.mission_mode or 'mixed';cs=tb.missions(seed,mode);previews(base/'example_mission_previews',cs,individual=False);tb.dump(base/'example_missions.json',dict(seed=seed,mode=mode,cases=cs));print('Example mission previews saved:',base/'example_mission_previews',flush=True)
        return
    require(shutil.which('ffmpeg') or (a.no_camera and a.no_video),'Install ffmpeg or disable videos/camera')
    rid=a.run_id or datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+secrets.token_hex(3);require(rid and all(c.isalnum() or c in '_-' for c in rid),'Invalid run-id');out=base/'runs'/rid;out.mkdir(parents=True,exist_ok=True);print('RUN DIRECTORY:',out,flush=True)
    lock=out/'mission_manifest.json'
    if lock.exists():
        m=read(lock);require(m['bank_id']==tb.manifest()['bank_id'],'Bank changed');require(a.mission_seed is None or a.mission_seed==m['mission_seed'],'Cannot change seed on resume');require(a.mission_mode is None or a.mission_mode==m['mode'],'Cannot change mode on resume');require(a.profiles is None or a.profiles==m['profiles'],'Cannot change profiles on resume');require(m['camera']==(not a.no_camera),'Keep camera setting on resume');require(m['playback']==a.playback,'Keep playback setting on resume')
    else:
        seed=a.mission_seed if a.mission_seed is not None else secrets.randbits(32);require(seed>=0,'Nonnegative seed required');mode=a.mission_mode or 'random';m=dict(bank_id=tb.manifest()['bank_id'],mission_seed=seed,mode=mode,profiles=a.profiles or 'combined',camera=not a.no_camera,playback=a.playback,cases=tb.missions(seed,mode));tb.dump(lock,m)
    cases=m['cases'];require(cases==tb.missions(m['mission_seed'],m['mode']),'Mission definitions changed');names=['combined_escape'] if m['profiles']=='combined' else ['omr_b','combined_escape'];bank={n:profiles()[n] for n in names};r=source_design(a);d=make_design(r,cases,'Frozen 60-map LARGE V2 sand bank; randomized endpoints; no controller changes');frozen(out/'design.json',d);frozen(out/'source_manifest.json',dict(package=package_hashes(),profiles=bank));
    for n,v in bank.items():frozen(out/'profiles'/f'{n}.json',v)
    csvout(out/'mission_endpoints.csv',[{**{k:c[k] for k in ('map_id','level','endpoint_rule','straight_m','direct_max_soft','direct_intersects','direct_critical','sensor_seed','map_sha','physical_sha256')},'start_x':c['start'][0],'start_y':c['start'][1],'start_yaw':c['start'][2],'goal_x':c['goal'][0],'goal_y':c['goal'][1]} for c in cases]);print(f'PASS endpoint bank: {len(cases)} missions; {sum(c["direct_intersects"] for c in cases)} direct lines intersect sand; seed={m["mission_seed"]}',flush=True)
    # Preflight each map, native terrain/hash and profile installation, before physics trials.
    probe=out/'preflight';probe.mkdir(exist_ok=True)
    for i in range(a.limit):
        for n in names:
            log=probe/f'{cases[i]["map_id"]}_{n}.log'
            if log.exists() and '"status": "probe_ok"' in log.read_text():continue
            e=cmd_env(out,n,probe/'unused_trace.json');rr=subprocess.run(command(d,out,i,bank[n],probe/'unused_result.json',True),cwd=d['old_root'],env=e,capture_output=True,text=True,timeout=120);log.write_text(rr.stdout+'\n'+rr.stderr);require(rr.returncode==0 and '"status": "probe_ok"' in rr.stdout,'Native preflight failed: '+str(log))
        print('PASS native map/profile',cases[i]['map_id'],flush=True)
    if not (out/'mission_previews'/'Level_5_overview.png').exists():previews(out/'mission_previews',cases,individual=False)
    tasks=[(i,n) for i in range(a.limit) for n in names];results=[];errors=[]
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        fut={pool.submit(execute,d,out,i,n,bank[n],a):(i,n) for i,n in tasks}
        for f in cf.as_completed(fut):
            i,n=fut[f]
            try:row=f.result();results.append(row);print(f'[{len(results)}/{len(tasks)}] {row["map"]} {n} safe={row["safe"]} time={row["time_s"]:.1f}s camera={row["camera"]}',flush=True)
            except Exception as exc:errors.append(dict(map=cases[i]['map_id'],profile=n,error=repr(exc)));print('ERROR',cases[i]['map_id'],n,repr(exc),flush=True)
            summarize(out,results,len(tasks),errors)
    # Render actual measured trajectories only, including failures. Resume does not rerun physics.
    rend_errors=[]
    for i,c in enumerate(cases[:a.limit]):
        rr=[]
        for n in names:
            f=out/'missions'/c['map_id']/n
            if not (f/'receipt.json').exists():continue
            z,tr=read(f/'result.json'),read(f/'trace.json');trace_valid(z,tr,d,i,bank[n]);rr.append((n,z,tr))
        if len(rr)!=len(names):continue
        dest=out/'missions'/c['map_id'];img=dest/'path_and_decisions.png';vid=dest/'traversal.mp4'
        if img.exists() and (a.no_video or vid.exists()):continue
        try:render(c,rr,dest,a.playback,video=not a.no_video);print('VIDEO',c['map_id'],flush=True)
        except Exception as exc:rend_errors.append(dict(map=c['map_id'],error=repr(exc)));print('RENDER ERROR',c['map_id'],repr(exc),flush=True)
    tb.dump(out/'render_errors.json',rend_errors)
    camera_errors=[dict(map=x['map'],profile=x['profile'],camera=x['camera']) for x in results if not a.no_camera and x['camera']!='saved'];tb.dump(out/'camera_errors.json',camera_errors)
    ready=sum((out/'missions'/c['map_id']/'path_and_decisions.png').exists() and (a.no_video or (out/'missions'/c['map_id']/'traversal.mp4').exists()) for c in cases[:a.limit]);status=read(out/'status.json');status.update(maps_rendered=ready,requested_maps=a.limit,camera_errors=len(camera_errors),render_errors=len(rend_errors),all_requested_visuals_complete=ready==a.limit and not camera_errors and not rend_errors);tb.dump(out/'status.json',status)
    print('RESULTS:',out,flush=True);require(not errors and not rend_errors and not camera_errors,'Some jobs/renderings failed; see errors.json, camera_errors.json and render_errors.json. Resume with same --run-id for missing encodes; camera-capture failures may require a new run.')
if __name__=='__main__':main()
