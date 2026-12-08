#!/usr/bin/env python3
"""Run canonical diagnostic worlds, profile tick budgets, and compare observer effects.

All matrix cases are development cases. They do not replace a held-out study.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from omr import calibration as c


def world(seed,variant,appearance,generator="canonical"):
    if generator=="original":
        from omr.terrain import make_terrain
        return make_terrain("feshfesh",seed),seed
    layout=dict(seed=seed,base_kind="feshfesh",variant=variant)
    terrain,_=c.make_world(dict(layout=layout,appearance=appearance))
    return terrain,int(c.digest(dict(layout=layout,repeat=0))[:8],16)


def episode(a,prefix,cfg=None,mode=None,quiet=None):
    from scripts.run_headless import execute
    terrain,sensor_seed=world(a.seed,a.variant,a.appearance,a.generator)
    return execute(kind="feshfesh",seed=a.seed,strategy=a.strategy,
        cfg=cfg if cfg is not None else c.read_json(a.cfg_file),
        max_time=a.max_time,out=prefix,terrain_override=terrain,sensor_seed=sensor_seed,
        save_traces=True,action_log=a.action_log,profile_mode=mode or a.profile_mode,
        overwrite=a.overwrite,quiet=a.quiet if quiet is None else quiet,
        log_metadata=dict(condition=a.variant+":"+a.appearance,world_block=str(a.seed)))


def report(profile_path,out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    profile_path=Path(profile_path);data=c.read_json(profile_path)
    if data.get('schema')!=2:raise ValueError('Expected a schema 2 component profile')
    tick_name=data.get('ticks_file')
    if not tick_name:raise ValueError('No tick data: rerun with --profile-mode ticks or full')
    ticks=[json.loads(line) for line in (profile_path.parent/tick_name).read_text().splitlines() if line.strip()]
    if not ticks:raise ValueError('Profile contains no completed ticks')
    prefix=Path(out);prefix.parent.mkdir(parents=True,exist_ok=True)
    t=np.array([r['simulation_s'] for r in ticks]);wall=np.array([r['wall_ms'] for r in ticks]);cpu=np.array([r['cpu_ms'] for r in ticks])
    budget=np.array([1000*r['budget_s'] for r in ticks])
    intervals=np.array([np.nan if r.get('start_interval_ms') is None else r['start_interval_ms'] for r in ticks])
    gaps=np.array([0. if r.get('between_tick_ms') is None else r['between_tick_ms'] for r in ticks])
    names=sorted({n for r in ticks for n in r['exclusive_ms']},key=lambda n:sum(r['exclusive_ms'].get(n,0) for r in ticks),reverse=True)
    top=names[:8];owners=[np.array([r['exclusive_ms'].get(n,0) for r in ticks]) for n in top]
    other=np.array([sum(v for n,v in r['exclusive_ms'].items() if n not in top) for r in ticks])
    conservation=max(abs(sum(r['exclusive_ms'].values())-r['wall_ms']) for r in ticks)
    summary=dict(schema=1,ticks=len(ticks),simulation_span_s=float(t[-1]+ticks[-1]['budget_s']-t[0]),
        control_wall_s=float(wall.sum()/1000),wall_ms={q:float(np.quantile(wall,f)) for q,f in [('p50',.5),('p95',.95),('p99',.99),('max',1)]},
        over_budget_ticks=int((wall>budget).sum()),over_budget_fraction=float((wall>budget).mean()),
        worst_budget_ratio=float((wall/budget).max()),exclusive_conservation_max_error_ms=float(conservation),
        start_intervals_observed=int(np.isfinite(intervals).sum()),
        start_intervals_over_budget=int(np.sum(intervals>budget)),
        max_start_interval_ms=float(np.nanmax(intervals)) if np.isfinite(intervals).any() else None,
        between_tick_wall_ms=float(gaps.sum()),
        span_drops=data['counters'].get('profiler.spans_dropped',0),
        warning='Wall-time budget checks for a synchronous fixed-step simulator; no actual dropped or delayed simulation ticks are inferred.')
    for fresh in (False,True):
        values=wall[[bool(r['fresh_scan'])==fresh for r in ticks]]
        summary['fresh_scan' if fresh else 'no_scan']=dict(n=len(values),mean_ms=float(values.mean()) if len(values) else None,
            p95_ms=float(np.quantile(values,.95)) if len(values) else None)
    fig,ax=plt.subplots(4,1,figsize=(13,10),sharex=True,gridspec_kw=dict(height_ratios=[3,1.7,.7,1.7]),layout='constrained')
    ax[0].stackplot(t,*owners,other,gaps,labels=top+['other instrumented/self overhead','between-tick wall gap'],alpha=.86)
    ax[0].plot(t,budget,'k--',lw=1,label='control budget (wall)')
    ax[0].set_ylabel('Owned work and gap ms / tick');ax[0].legend(ncol=3,fontsize=7,loc='upper left')
    ax[1].plot(t,wall,label='control work wall');ax[1].plot(t,cpu,label='process CPU',alpha=.8)
    ax[1].plot(t,intervals,label='start-to-start wall interval',alpha=.65)
    ax[1].plot(t,budget,'k--',label='control budget');ax[1].set_ylabel('Inclusive tick ms');ax[1].legend(ncol=3,fontsize=8)
    scan=np.array([bool(r['fresh_scan']) for r in ticks]);decision=np.array([r['calls'].get('supervisor.meta_decide',0)>0 for r in ticks])
    ax[2].scatter(t[scan],np.ones(scan.sum()),s=3,label='fresh LiDAR')
    ax[2].scatter(t[decision],np.zeros(decision.sum()),s=8,label='meta-decision')
    ax[2].set_yticks([0,1],['decision','scan']);ax[2].set_ylim(-.6,1.6)
    # Counterfactual serial executor released every control_dt; NOT actual simulated lag.
    backlog=[];debt=0.
    for w,b in zip(wall+gaps,budget):debt=max(0.,debt+w-b);backlog.append(debt)
    ax[3].plot(t,backlog,color='#a53c35');ax[3].set_ylabel('Hypothetical backlog ms');ax[3].set_xlabel('Simulation time at tick start (s)')
    ax[3].text(.01,.92,'Counterfactual 10 Hz executor, including observed wall gaps; last interval is unobserved.',transform=ax[3].transAxes,fontsize=8,va='top')
    for a in ax:a.grid(alpha=.2)
    fig.suptitle('Component ownership and control-tick budgets — '+profile_path.stem,fontsize=12)
    for suffix in ('.png','.pdf'):fig.savefig(str(prefix)+suffix,dpi=170)
    plt.close(fig)
    c.write_json(str(prefix)+'_summary.json',summary)
    # Inclusive and exclusive figures are deliberately separate.
    entries=sorted(data['summary'].items(),key=lambda nv:nv[1]['exclusive']['total_ms'],reverse=True)[:22]
    fig,axes=plt.subplots(1,2,figsize=(13,7),layout='constrained')
    for ax,key,title in ((axes[0],'exclusive','Exclusive ownership (additive across spans)'),(axes[1],None,'Inclusive call latency (nested; do not add)')):
        values=[v['total_ms'] if key is None else v[key]['total_ms'] for _,v in entries]
        ax.barh([n for n,_ in entries][::-1],values[::-1]);ax.set_xlabel('Total wall ms');ax.set_title(title,fontsize=10)
        ax.tick_params(axis='y',labelsize=7)
    fig.savefig(str(prefix)+'_components.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2));return summary


def observer_check(a):
    rows=[]
    from omr.native_output import banner
    banner()
    from omr.progress import BatchProgress
    with BatchProgress('observer check',a.repeats*2,workers=1) as progress:
        for repeat in range(a.repeats):
            for mode in (('off','ticks') if repeat%2==0 else ('ticks','off')):
                prefix=Path(a.out)/f'{repeat}_{mode}'
                r=episode(a,prefix,mode=mode,quiet=True)
                trace=[json.loads(x) for x in Path(str(prefix)+'_trace.jsonl').read_text().splitlines()]
                fingerprint=c.digest(dict(result={k:v for k,v in r['result'].items() if k!='wall'},trace=trace))
                rows.append(dict(repeat=repeat,mode=mode,fingerprint=fingerprint,job_wall_s=r['job_wall_s'],
                                 episode_wall_s=r['result']['wall'],physical_sha256=r['physical_sha256']))
                progress.update(f'{repeat} {mode}',r['result']['failure'] or 'goal')
    exact=all(len({r['fingerprint'] for r in rows if r['repeat']==i})==1 for i in range(a.repeats))
    stable=len({r['fingerprint'] for r in rows})==1
    med={m:statistics.median(r['episode_wall_s'] for r in rows if r['mode']==m) for m in ('off','ticks')}
    result=dict(purpose='profiling_observer_check',all_pairs_exact=exact,all_repeats_deterministic=stable,
        median_episode_wall_s=med,profile_to_off_ratio=med['ticks']/med['off'],rows=rows,
        caveat='Includes diagnostics in both modes; repeat on an idle target machine. No speedup claim is implied.')
    c.write_json(Path(a.out)/'observer_check.json',result);print(json.dumps(result,indent=2))
    return 0 if exact and stable else 2


def matrix(a):
    from types import SimpleNamespace
    from omr.native_output import banner
    banner()
    from omr.progress import BatchProgress
    cases=[('nominal',330000,'visible'),('nominal',320000,'visible'),
           ('large_patch',330006,'visible'),('large_patch',330004,'visible'),
           ('short_strip',330000,'visible'),('large_patch',80001,'hidden')]
    rows=[]
    with BatchProgress('diagnostic matrix',len(cases)*2,workers=1) as progress:
        for variant,seed,appearance in cases:
            for label in ('reference','candidate'):
                job=SimpleNamespace(**vars(a));job.variant=variant;job.seed=seed;job.appearance=appearance;job.generator='canonical'
                prefix=Path(a.out)/f'{variant}_{appearance}_{seed}_{label}'
                cfg=c.read_json(ROOT/f'configs/diagnostic_{label}.json')
                r=episode(job,prefix,cfg=cfg,quiet=True)
                rows.append(dict(case=f'{variant}:{appearance}:{seed}',mode=label,result=r['result'],
                                 physical_sha256=r['physical_sha256'],sensor_seed=r['sensor_seed']))
                progress.update(f'{variant} {seed} {label}',r['result']['failure'] or 'goal')
    for case in {r['case'] for r in rows}:
        pair=[r for r in rows if r['case']==case]
        if len({r['physical_sha256'] for r in pair})!=1 or len({r['sensor_seed'] for r in pair})!=1:
            raise ValueError('Physical/sensor pairing mismatch')
    summary=dict(purpose='development_diagnostic_matrix',horizon_s=a.max_time,rows=rows,
        goals={m:sum(r['result']['success'] for r in rows if r['mode']==m) for m in ('reference','candidate')},
        expected_per_mode=len(cases),qualification='No qualification or held-out superiority claim. Hold watchdog failures remain failures.')
    c.write_json(Path(a.out)/'matrix.json',summary);print(json.dumps(summary,indent=2));return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('run','check'):
        q=sub.add_parser(command)
        q.add_argument('--out',required=True);q.add_argument('--seed',type=int,default=330000)
        q.add_argument('--variant',choices=('nominal','short_strip','large_patch'),default='nominal')
        q.add_argument('--appearance',choices=('hidden','visible'),default='visible')
        q.add_argument('--generator',choices=('canonical','original'),default='canonical')
        q.add_argument('--cfg-file',default=str(ROOT/'configs/diagnostic_reference.json'))
        q.add_argument('--strategy',default='omr');q.add_argument('--max-time',type=float,default=160.)
        q.add_argument('--profile-mode',choices=('off','summary','ticks','full'),default='ticks')
        q.add_argument('--action-log',action='store_true');q.add_argument('--quiet',action='store_true');q.add_argument('--overwrite',action='store_true')
        if command=='check':q.add_argument('--repeats',type=int,default=3)
    q=sub.add_parser('matrix',help='Twelve canonical reference and candidate development episodes')
    q.add_argument('--out',required=True);q.add_argument('--max-time',type=float,default=160.)
    q.add_argument('--strategy',default='omr')
    q.add_argument('--profile-mode',choices=('off','summary','ticks','full'),default='ticks')
    q.add_argument('--action-log',action='store_true');q.add_argument('--quiet',action='store_true');q.add_argument('--overwrite',action='store_true')
    q=sub.add_parser('report');q.add_argument('--profile',required=True);q.add_argument('--out',required=True)
    a=p.parse_args(argv)
    if a.command=='report':report(a.profile,a.out);return 0
    if a.max_time<=0 or getattr(a,'repeats',1)<1:p.error('Horizon and repeats must be positive')
    if a.command=='check':return observer_check(a)
    if a.command=='matrix':return matrix(a)
    r=episode(a,a.out);print(json.dumps(r['result'],indent=2));return 0 if r['result']['success'] else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:print(f'ERROR: {e}',file=sys.stderr);raise SystemExit(2)
