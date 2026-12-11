#!/usr/bin/env python3
"""One-hour Level 5 graded continuation roaming. No ROS. Per-map sequential evidence."""
import argparse, os, sys, time, json, subprocess, signal, shutil, fcntl, zipfile, traceback
from pathlib import Path
import numpy as np
import terrain_bank as tb
import terrain_study as ts
import roaming_study as rs
import roaming_memory as rm
ROOT=Path(__file__).resolve().parent
DIRECTIONS=[(0,1),(1,0),(2,3),(3,2),(0,3),(2,1)]

def missions(m,seed):
    a=tb.load_map(m); p=rs.pool_points(a); rng=np.random.default_rng(np.random.SeedSequence([seed,m['map_seed'],5])); masks=[p[:,0]<=-23,p[:,0]>=23,p[:,1]<=-23,p[:,1]>=23]; banks=[p[x] for x in masks]; out=[]
    # Predeclare final before exploration; never select it on coverage or success.
    order=[5,0,1,2,3,4]; chosen={}
    # Rotate direction families across maps, including final orientation.
    rotation=(int(m['id'][-2:])-1)%4
    rotate=lambda side: [(0,1,2,3),(2,3,1,0),(1,0,3,2),(3,2,0,1)][rotation][side]
    for j in order:
        u,v=map(rotate,DIRECTIONS[j]); tag='final_01' if j==5 else f'explore_{j+1:02d}'
        for _ in range(20000):
            st=banks[u][rng.integers(len(banks[u]))]; go=banks[v][rng.integers(len(banks[v]))]; d=np.linalg.norm(go-st)
            if d<45:continue
            # Only endpoint safety uses truth. No sand-intersection selection.
            if any(min(np.linalg.norm(st-np.array(c['start'][:2])),np.linalg.norm(st-np.array(c['goal'])),np.linalg.norm(go-np.array(c['start'][:2])),np.linalg.norm(go-np.array(c['goal'])))<4 for c in chosen.values()):continue
            chosen[j]=rs.case_for(m,a,int(rng.integers(2**32)),st,go,'predeclared_directional_roaming',tag);break
        else:raise RuntimeError('No distinct endpoint pair '+m['id'])
    return [chosen[j] for j in range(6)]

def run_map(a,m,out):
    base=out/'maps'/m['id'];base.mkdir(parents=True,exist_ok=True); r=ts.source_design(a); bank=ts.read(out/'mission_bank.json')[m['id']]; mem=rm.empty(); curve=[]; used=[]; rows=[]
    for j,c in enumerate(bank[:5],1):
        f=base/'exploration'/f'{j:02d}'; row=rs.episode(f,c,'explore',mem,r,a,strict=True); obs=rm.load(f/'observations.npz',rm.OBS); mem=rm.merge(mem,obs); rm.save(f/'memory_after.npz',mem); cov=rm.coverage(mem,strict=True); curve.append(dict(round=j,**cov,safe=row['safe'],distance_m=row['distance_m'],critical_ticks=row['critical_ticks'])); rows.append(row); ts.csvout(base/'learning_curve.csv',curve); ts.csvout(base/'exploration_results.csv',rows)
        tr=rs.read_trace(f/'trace.json.gz'); used.extend([q['post_xy'] for q in tr['log']['diagnostics']]); print(m['id'],f'ROAM {j}/5',f"safe={row['safe']} direct_evidence={cov['direct_evidence']:.1%}",flush=True)
    rm.save(base/'frozen_memory.npz',mem); c=bank[-1]; freeze=rm.digest(mem); route,reason=rm.route(mem,c['start'],c['goal'],strict=True); spec=dict(route=route,reason=reason,memory_sha=freeze); ts.frozen(base/'route_decision.json',spec)
    # If there is no supported route, use normal memory-seeded OMR once, not a
    # pretend optimal route. Never retry after a real navigation failure.
    mode='final' if route is not None else 'explore'; f=base/'heldout'/'01'/'learned'; row=rs.episode(f,c,mode,mem,r,a,spec if route is not None else None,strict=True)
    tr=rs.read_trace(f/'trace.json.gz'); xy=np.asarray([q['post_xy'] for q in tr['log']['diagnostics']]); from scipy.spatial import cKDTree
    distances=cKDTree(np.asarray(used)).query(xy)[0]; lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1); novelty=float(lengths[distances[1:]>2].sum()/max(lengths.sum(),1e-9)); planned_novelty=None
    if route is not None:
        pp=np.asarray(route['path']); ll=np.linalg.norm(np.diff(pp,axis=0),axis=1); dd=cKDTree(np.asarray(used)).query(pp)[0]; planned_novelty=float(ll[dd[1:]>2].sum()/max(ll.sum(),1e-9))
    row.update(planned_unvisited_fraction=planned_novelty,mode='frozen_grid_optimal' if route is not None else 'native_memory_fallback',route_found=route is not None,route_reason=reason,unvisited_path_fraction=novelty,prior_observed_fraction=rm.coverage(mem,strict=True)['direct_evidence']); ts.csvout(base/'final_results.csv',[row]);tb.dump(base/'complete.json',row);print(m['id'],'FINAL',row['mode'],'safe=',row['safe'],'novel_fraction=',round(novelty,3),flush=True)
    if not a.no_videos:
        from level5_video import render
        render(base,out/'videos'/f"{m['id']}_roaming.mp4",a.playback)
        print('VIDEO',m['id'],flush=True)

def summarize(out,a,maps):
    rows=[]; curves=[]; explor=[]; import csv
    for m in maps:
        b=out/'maps'/m['id']; p=b/'complete.json'
        if p.exists(): rows.append(ts.read(p))
        for name,dest in [('learning_curve.csv',curves),('exploration_results.csv',explor)]:
            if (b/name).exists():
                with (b/name).open() as f:dest.extend(dict(map=m['id'],**{k:v for k,v in q.items() if k!='map'}) for q in csv.DictReader(f))
    ts.csvout(out/'heldout_results.csv',rows);ts.csvout(out/'learning_curves.csv',curves);ts.csvout(out/'exploration_results.csv',explor)
    videos=sorted((out/'videos').glob('L5_*.mp4'));status=dict(maps_completed=len(rows),maps_expected=len(maps),roams=len(explor),safe=sum(q['safe'] for q in rows),strict_routes=sum(q['route_found'] for q in rows),strict_safe=sum(q['safe'] and q['route_found'] for q in rows),fallback_safe=sum(q['safe'] and not q['route_found'] for q in rows),videos=len(videos));tb.dump(out/'status.json',status);print('STATUS',status,flush=True)
    if a.zip:
        a.zip.parent.mkdir(parents=True,exist_ok=True);tmp=a.zip.with_suffix('.tmp');
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file() and (p.suffix in ('.csv','.json') and p.name not in ('trace.json','design.json','result.json') or p.name=='frozen_memory.npz') and not p.name.endswith('.tmp'):z.write(p,p.relative_to(out))
        tmp.replace(a.zip);print('PACKED',a.zip,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path.home()/'omr_pair_compare/results/roaming_level5');p.add_argument('--old-root',type=Path,default=ts.DECISION);p.add_argument('--new-root',type=Path,default=ts.PHYSICS);p.add_argument('--minutes',type=float,default=60);p.add_argument('--jobs',type=int,default=2);p.add_argument('--limit',type=int,default=1);p.add_argument('--seed',type=int,default=2026121105);p.add_argument('--playback',type=float,default=12);p.add_argument('--timeout',type=int,default=600);p.add_argument('--zip',type=Path);p.add_argument('--check',action='store_true');p.add_argument('--no-videos',action='store_true');p.add_argument('--worker');a=p.parse_args();a.camera=False; a.out=a.out.resolve(); out=a.out;assert 0<a.minutes<=60 and 1<=a.jobs<=4 and 1<=a.limit<=12 and a.playback>0;assert all(out!=q and (q==ROOT or q not in out.parents) and out not in q.parents for q in (ROOT,a.old_root.resolve(),a.new_root.resolve()));out.mkdir(parents=True,exist_ok=True);maps=[m for m in tb.manifest()['maps'] if m['level']==5][:a.limit]
    if a.worker:run_map(a,next(m for m in maps if m['id']==a.worker),out);return
    start=time.monotonic();lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);tb.validate();r=ts.source_design(a);assert a.check or a.no_videos or shutil.which('ffmpeg'),'ffmpeg missing';proto=dict(profile=rs.GRADED,seed=a.seed,maps=[m['id'] for m in maps],source_hashes=r['source_hashes'],package=ts.package_hashes(),playback=a.playback,videos=not a.no_videos);ts.frozen(out/'protocol.json',proto)
    bank=out/'mission_bank.json'
    if not bank.exists():tb.dump(bank,{m['id']:missions(m,a.seed) for m in maps})
    else:
        b=ts.read(bank);assert set(b)=={m['id'] for m in maps};assert all(len(b[m['id']])==6 and all(c['map_sha']==m['sha256'] for c in b[m['id']]) for m in maps)
    print('PASS frozen Level 5 maps, graded profile, native hashes, six distinct missions per map',flush=True)
    if a.check:return
    # Four minutes reserved for final collection and archive; all workers and encoders share process groups.
    deadline=start+max(0,a.minutes*60-240);todo=[m for m in maps if not ((out/'maps'/m['id']/'complete.json').exists() if a.no_videos else (out/'videos'/f"{m['id']}_roaming.mp4").exists())];active={};errors=[]
    def terminate(signum,frame):
        raise KeyboardInterrupt("External time limit")
    signal.signal(signal.SIGTERM,terminate)
    # The work phase ends four minutes before the wall-clock deadline.
    # Bound the final export too, so slow disk writes cannot extend the run.
    hard_deadline=start+a.minutes*60
    def export_deadline(signum,frame):
        raise TimeoutError('Overall wall-clock budget reached; completed local files preserved')
    try:
        while (todo or active) and time.monotonic()<deadline:
            while todo and len(active)<a.jobs and time.monotonic()<deadline:
                m=todo.pop(0);cmd=[sys.executable,str(ROOT/'level5_roaming.py'),'--worker',m['id'],'--out',str(out),'--old-root',str(a.old_root),'--new-root',str(a.new_root),'--limit',str(a.limit),'--seed',str(a.seed),'--playback',str(a.playback),'--timeout',str(a.timeout)]; child=subprocess.Popen(cmd+(['--no-videos'] if a.no_videos else []),start_new_session=True);active[child]=m['id']
            for child,name in list(active.items()):
                if child.poll() is not None:
                    if child.returncode:errors.append(dict(map=name,exit=child.returncode))
                    del active[child]
            time.sleep(.5)
    except KeyboardInterrupt:
        print("STOP REQUEST: preserving completed runs",flush=True)
    finally:
        for child in active:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            child.wait()
        tb.dump(out/'run_end.json',dict(budget_reached=bool(active or todo),interrupted=list(active.values()),not_started=[m['id'] for m in todo],errors=errors,elapsed_s=time.monotonic()-start))
        signal.signal(signal.SIGALRM,export_deadline);signal.setitimer(signal.ITIMER_REAL,max(.01,hard_deadline-time.monotonic()))
        try:summarize(out,a,maps)
        except TimeoutError as e:print(str(e),flush=True)
        finally:signal.setitimer(signal.ITIMER_REAL,0)
if __name__=='__main__':main()
