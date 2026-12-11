#!/usr/bin/env python3
"""Run a selected navigation profile on the 60-map terrain bank."""
import argparse, concurrent.futures as cf, fcntl, os, sys, subprocess
from pathlib import Path
import terrain_bank as tb
import terrain_study as ts
from improve_study import bank, metric
from next_study import profiles
from run_campaign import make_design
from focused_study import cmd_env
from visualize import render
ROOT=Path(__file__).resolve().parent
from study_runtime import DECISION as OLD, PHYSICS as NEW

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='Offline integrity checks; no physics')
    p.add_argument('--probe',action='store_true',help='Also validate native worker initialization; requires PyBullet')
    p.add_argument('--maps',nargs='+',help='Map IDs, e.g. L1_01 L5_12. Default: L4_03.')
    p.add_argument('--all',action='store_true',help='Explicitly select all 60 maps')
    p.add_argument('--levels',nargs='+',type=int,choices=range(1,6))
    p.add_argument('--profile',choices=['graded_continue','omr_b','combined_escape','goal_directed','graded_goal'],default='graded_continue')
    p.add_argument('--seed',type=int,default=1899916473)
    p.add_argument('--mode',choices=['crossing','random','mixed'],default='crossing')
    p.add_argument('--out',type=Path,default=Path.home()/'omr_runs'/'graded_continue')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--timeout',type=int,default=1800)
    p.add_argument('--videos',action='store_true')
    p.add_argument('--camera',action='store_true')
    p.add_argument('--playback',type=float,default=6)
    a=p.parse_args()
    if a.all and (a.maps or a.levels):p.error('--all cannot be combined with --maps or --levels')
    if not (a.all or a.maps or a.levels):a.maps=['L4_03']
    a.old_root=OLD; a.new_root=NEW; a.no_camera=not a.camera
    ts.require(a.jobs>0 and a.seed>=0 and a.playback>0 and a.timeout>0,'Invalid run settings')
    rows=tb.validate(); native=ts.source_design(a)
    print(f'Validated {len(rows)} terrain maps.',flush=True)
    all_cases=tb.missions(a.seed,a.mode)
    chosen=[c for c in all_cases if (not a.levels or c['level'] in a.levels) and (not a.maps or c['map_id'] in a.maps)]
    ts.require(chosen and (not a.maps or set(a.maps)=={c['map_id'] for c in chosen}),'Unknown or filtered-out map ID')
    prof=profiles()['omr_b'] if a.profile=='omr_b' else bank()[a.profile]
    if a.profile=='graded_continue':
        ts.require(prof == ts.read(ROOT/'graded_continue_profile.json'),'Graded Continue profile disagrees with the study settings')
    if a.check and not a.probe:
        print(f'PASS {len(chosen)} selected mission definitions; {a.profile}; no physics run',flush=True)
        return
    out=a.out.expanduser().resolve()
    ts.require(out not in {ROOT,OLD,NEW} and not any(p in out.parents for p in (OLD,NEW)) and out not in ROOT.parents,'Choose a separate results directory')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    design_path=out/'design.json'
    if design_path.exists():
        # Reuse the exact saved cases to avoid cross-platform endpoint roundoff.
        d=ts.read(design_path)
        ts.require([c['map_id'] for c in d['cases']]==[c['map_id'] for c in chosen],'Map selection changed; use a fresh output')
        chosen=d['cases']
    else:
        d=make_design(native,chosen,'Standalone frozen Large V2 terrain navigation')
    ts.frozen(out/'run_settings.json',dict(seed=a.seed,mode=a.mode,profile=a.profile,maps=[c['map_id'] for c in chosen],camera=a.camera,playback=a.playback))
    ts.require(d['source_hashes']==native['source_hashes'] and d['old_root']==native['old_root'] and d['new_root']==native['new_root'] and d['python']==sys.executable,'Native source/runtime/path mismatch')
    ts.frozen(design_path,d)
    ts.frozen(out/'source_manifest.json',dict(package=ts.package_hashes(),profiles={a.profile:prof}))
    ts.frozen(out/'profiles'/f'{a.profile}.json',prof)
    probe=out/'preflight';probe.mkdir(exist_ok=True)
    for i,c in enumerate(chosen):
        log=probe/f'{c["map_id"]}.log'
        if not(log.exists() and '"status": "probe_ok"' in log.read_text()):
            e=cmd_env(out,a.profile,probe/'unused_trace.json')
            q=subprocess.run(ts.command(d,out,i,prof,probe/'unused_result.json',True),cwd=OLD,env=e,capture_output=True,text=True,timeout=120)
            log.write_text(q.stdout+'\n'+q.stderr)
            ts.require(q.returncode==0 and '"status": "probe_ok"' in q.stdout,'Native preflight failed: '+str(log))
    print(f'PASS {len(chosen)} native map/profile preflights',flush=True)
    if a.check:return
    results=[];errors=[]
    def run(i):
        c=chosen[i]; r=ts.execute(d,out,i,a.profile,prof,a)
        f=out/'missions'/c['map_id']/a.profile
        z,tr=ts.read(f/'result.json'),ts.read(f/'trace.json')
        return {**r,**metric(c,z,tr,a.profile)}
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        jobs={pool.submit(run,i):i for i in range(len(chosen))}
        for job in cf.as_completed(jobs):
            i=jobs[job]
            try:
                r=job.result();results.append(r)
                print(f'[{len(results)}/{len(chosen)}] {r["map"]} safe={r["safe"]} time={r["time_s"]:.1f}s',flush=True)
            except Exception as e:
                errors.append(dict(map=chosen[i]['map_id'],error=repr(e)));print('ERROR',errors[-1],flush=True)
            ts.summarize(out,results,len(chosen),errors)
    if a.videos:
        for i,c in enumerate(chosen):
            f=out/'missions'/c['map_id']/a.profile
            if not(f/'receipt.json').exists():continue
            z,tr=ts.read(f/'result.json'),ts.read(f/'trace.json');ts.trace_valid(z,tr,d,i,prof)
            dest=out/'missions'/c['map_id']
            if not(dest/'traversal.mp4').exists():
                render(c,[(a.profile,z,tr)],dest,a.playback,video=True)
            print('VIDEO',c['map_id'],flush=True)
    print('RESULTS',out,flush=True)
    ts.require(not errors,'Some episodes failed; inspect errors.json and worker logs, then resume with same settings')
if __name__=='__main__':main()
