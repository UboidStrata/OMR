"""Fixed comparison designs and transparent counts; no qualification bypass."""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import statistics
from . import calibration as c

STRATEGIES = ("reactive", "periodic", "threshold", "thr_revert", "omr_norevert", "omr", "oracle")
SCENARIOS = ("feshfesh", "soft_field", "mixed", "lee_dune", "dead_end")


def condition(case):
    if "legacy_kind" in case: return case["legacy_kind"]
    return case["layout"]["variant"] + ":" + case["appearance"]


def canonical_cases(seed0, worlds, repeats=1):
    rows=[]
    for seed in range(seed0,seed0+worlds):
        for variant in ("nominal","short_strip","large_patch"):
            layout=dict(seed=seed,base_kind="feshfesh",variant=variant)
            for appearance in (["visible"] if variant=="nominal" else ["hidden","visible"]):
                for repeat in range(repeats):
                    case=dict(layout=layout,appearance=appearance,noise_repeat=repeat,
                              sensor_seed=int(c.digest(dict(layout=layout,repeat=repeat))[:8],16),
                              world_block=str(seed),layout_id=c.digest(layout)[:12],nominal=variant=="nominal")
                    case["id"]=c.digest(case)[:16];rows.append(case)
    return rows


def legacy_cases(seed0,worlds):
    return [dict(id=c.digest([kind,seed])[:16],legacy_kind=kind,sensor_seed=seed,
                 world_block=str(seed),seed=seed,nominal=False)
            for kind in SCENARIOS for seed in range(seed0,seed0+worlds)]


def make_design(*,cases,cfg,source_study=None,strategies=STRATEGIES,horizon=160.,config_label="shared defaults",
                evaluation_phase="development",source=None):
    if not cases or len({x['id'] for x in cases})!=len(cases): raise ValueError("Empty or duplicate cases")
    if not strategies or len(set(strategies))!=len(strategies) or set(strategies)-set(STRATEGIES):
        raise ValueError("Unknown or duplicate strategies")
    if not math.isfinite(horizon) or horizon<=0: raise ValueError("Horizon must be positive")
    if evaluation_phase not in ("development","validation","final"):
        raise ValueError("Unknown evaluation phase")
    design=dict(schema=1,purpose="diagnostic_baseline_comparison",source=c.source_identity() if source is None else source,cases=cases,
                cfg=c.resolve(cfg),strategies=list(strategies),horizon_s=horizon,
                source_study=source_study,config_label=config_label,evaluation_phase=evaluation_phase,
                qualification="No profile is qualified or exported by this diagnostic benchmark.",
                comparison="Whole policies with shared recovery and geometric settings; oracle is privileged reference.")
    design['id']=c.digest(design)[:16]
    return design


def validate(design):
    if design.get('purpose')!='diagnostic_baseline_comparison' or design.get('schema')!=1:
        raise ValueError("Unsupported comparison design")
    if design.get('id')!=c.digest({k:v for k,v in design.items() if k!='id'})[:16]:
        raise ValueError("Comparison design was modified")


def jobs(design):
    validate(design)
    return [dict(case=case,strategy=strategy,job_key=c.digest([design['id'],strategy,case['id']])[:24])
            for case in design['cases'] for strategy in design['strategies']]


def flatten(row,arm=None,phase=None):
    result=row['result'];case=row['case']
    if type(result.get('success')) is not bool or type(result.get('violations')) is not int or result['violations']<0:
        raise ValueError('Completion and violations must be explicit valid outcomes')
    for key in ('time','hazard_time'):
        value=result.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'Invalid {key}')
    if result['hazard_time']>result['time']+1e-8:raise ValueError('Hazard duration exceeds mission duration')
    safe=bool(result['success'] and result['violations']==0)
    if 'safe_success' in result and (type(result['safe_success']) is not bool or result['safe_success']!=safe):
        raise ValueError('Reported safe_success contradicts goal and violation records')
    horizon=result.get('horizon_s',row.get('horizon_s'))
    work=(result.get('energy') or {}).get('positive_work_j')
    if work is not None and (isinstance(work,bool) or not isinstance(work,(int,float)) or not math.isfinite(work) or work<0):
        raise ValueError('Invalid positive mechanical work')
    return dict(arm=arm or row.get('candidate_id',row['strategy']),strategy=row['strategy'],
                condition=condition(case),case_id=case['id'],block=case['world_block'],
                success=bool(result['success']),failure=result['failure'],time_s=result['time'],
                safe_success=safe,positive_work_j=work,work_model=(result.get('energy') or {}).get('model'),
                capped_mission_time_s=(min(result['time'],horizon) if safe else horizon) if horizon is not None else None,
                violations=result['violations'],hazard_time_s=result['hazard_time'],
                wall_s=row.get('wall_s',result.get('wall',0)),phase=phase or row.get('phase','benchmark'),
                physical_sha256=row.get('physical_sha256'))


def summaries(rows):
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row['condition'],row['arm'])].append(row)
        grouped[('overall',row['arm'])].append(row)
    out=[]
    for (name,arm),data in sorted(grouped.items()):
        blocks=defaultdict(list)
        for row in data: blocks[row['block']].append(float(row['success']))
        # Always sort identities before resampling to remove completion-order effects.
        n=len(data);goals=sum(r['success'] for r in data)
        independent=all(len(values)==1 for values in blocks.values())
        if independent:
            p=goals/n;z=1.959963984540054;den=1+z*z/n
            center=(p+z*z/(2*n))/den
            half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
            ci=[max(0,center-half),min(1,center+half)]
        else:
            ci=c.block_ci([statistics.mean(blocks[k]) for k in sorted(blocks)])
        safe=sum(r.get('safe_success',r['success'] and r['violations']==0) for r in data)
        work=[r.get('positive_work_j') for r in data]
        capped=[r.get('capped_mission_time_s') for r in data]
        from .energy import KNOWN_WORK_MODELS
        models={r.get('work_model') for r in data}
        comparable_work=len(models)==1 and next(iter(models)) in KNOWN_WORK_MODELS
        total_work=sum(work) if comparable_work and all(v is not None for v in work) else None
        safe_blocks=defaultdict(list)
        for row in data:safe_blocks[row['block']].append(float(row.get('safe_success',row['success'] and row['violations']==0)))
        safe_ci=c.block_ci([statistics.mean(safe_blocks[k]) for k in sorted(safe_blocks)]) if len(safe_blocks)>1 else None
        out.append(dict(condition=name,arm=arm,n=n,goals=goals,success_rate=goals/n,
                        safe_goals=safe,safe_success_rate=safe/n,safe_rate_block_ci95=safe_ci,
                        mean_capped_mission_time_s=statistics.mean(capped) if all(v is not None for v in capped) else None,
                        total_positive_work_j=total_work,
                        work_model=next(iter(models)) if comparable_work else None,
                        positive_work_per_safe_mission_j=total_work/safe if total_work is not None and safe else None,
                        world_blocks=len(blocks),ci_low=None if ci is None else ci[0],
                        ci_high=None if ci is None else ci[1],
                        interval_kind='Wilson 95 percent' if independent else 'world block percentile bootstrap 95 percent',
                        failure_counts=dict(Counter(r['failure'] for r in data if not r['success'])),
                        violation_episodes=sum(r['violations']>0 for r in data),
                        mean_hazard_time_s=statistics.mean(r['hazard_time_s'] for r in data),
                        mean_wall_s=statistics.mean(r['wall_s'] for r in data)))
    return out


def paired(rows,reference='omr'):
    arms=sorted({r['arm'] for r in rows});out=[]
    for name in sorted({r['condition'] for r in rows})+['overall']:
        data=rows if name=='overall' else [r for r in rows if r['condition']==name]
        by=defaultdict(dict)
        for row in data:
            key=(row['condition'],row['case_id'])
            if key in by[row['arm']]: raise ValueError("Duplicate comparison row")
            by[row['arm']][key]=row
        if reference not in by: continue
        for arm in arms:
            if arm==reference or arm not in by: continue
            if by[arm].keys()!=by[reference].keys():
                raise ValueError("Paired test requires complete identical case sets")
            deltas=defaultdict(list);safe_deltas=defaultdict(list);win=lose=safe_win=safe_lose=0
            for key in sorted(by[arm]):
                a,b=by[reference][key],by[arm][key]
                if a['physical_sha256']!=b['physical_sha256']:
                    raise ValueError("Physical pairing mismatch")
                if not a.get('physical_sha256') or not b.get('physical_sha256'):
                    raise ValueError('Paired inference requires recorded physical world identities')
                if a['block']!=b['block']:raise ValueError('World block pairing mismatch')
                diff=int(a['success'])-int(b['success']);deltas[a['block']].append(diff)
                win+=diff>0;lose+=diff<0
                safe_diff=int(a.get('safe_success',a['success'] and a['violations']==0))-int(b.get('safe_success',b['success'] and b['violations']==0))
                safe_deltas[a['block']].append(safe_diff);safe_win+=safe_diff>0;safe_lose+=safe_diff<0
            values=[statistics.mean(deltas[k]) for k in sorted(deltas)]
            discordant=win+lose
            independent=name!='overall' and all(len(x)==1 for x in deltas.values())
            p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(win,lose)+1))/2**discordant) if independent else None
            ci=c.block_ci(values)
            out.append(dict(condition=name,reference=reference,comparator=arm,pairs=len(by[arm]),
                            world_blocks=len(deltas),reference_only_goals=win,comparator_only_goals=lose,
                            success_delta=statistics.mean(values),delta_ci=ci,
                            safe_success_delta=statistics.mean(statistics.mean(safe_deltas[k]) for k in sorted(safe_deltas)),
                            safe_delta_ci=c.block_ci([statistics.mean(safe_deltas[k]) for k in sorted(safe_deltas)]) if len(safe_deltas)>1 else None,
                            reference_only_safe_goals=safe_win,comparator_only_safe_goals=safe_lose,
                            exact_mcnemar_p=p,exploratory_multiple_comparisons=True))
    return out


def csv_write(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows([{k:c.clean(v) for k,v in row.items()} for row in rows])


def plots(rows,out,*,title,reference=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    directory=Path(out);directory.mkdir(parents=True,exist_ok=True)
    summary=summaries(rows)
    csv_write(directory/'episodes.csv',rows);csv_write(directory/'success_counts.csv',summary)
    c.write_json(directory/'success_counts.json',summary)
    if reference is not None:
        comparisons=paired(rows,reference);c.write_json(directory/'paired_comparisons.json',comparisons)
        csv_write(directory/'paired_comparisons.csv',comparisons)
    names=sorted({r['condition'] for r in rows});arms=sorted({r['arm'] for r in rows})
    cols=2;fig,axs=plt.subplots(math.ceil(len(names)/cols),cols,figsize=(12,3.6*math.ceil(len(names)/cols)),squeeze=False)
    for ax,name in zip(axs.flat,names):
        data=[next((x for x in summary if x['condition']==name and x['arm']==arm),
                   dict(n=0,goals=0,success_rate=0,ci_low=None,ci_high=None)) for arm in arms]
        rates=[x.get('safe_success_rate',x['success_rate'])*100 for x in data]
        ax.bar(np.arange(len(arms)),rates,color=['#24718c' if x in ('omr','92d54028016a','785ccdcf7a84') else '#92a9b3' for x in arms])
        for i,row in enumerate(data):
            interval=row.get('safe_rate_block_ci95')
            if interval is not None:
                ax.errorbar(i,rates[i],yerr=[[max(0,rates[i]-interval[0]*100)],[max(0,interval[1]*100-rates[i])]],fmt='none',ecolor='#333333',capsize=3)
            ax.text(i,109,f"{row.get('safe_goals',row['goals'])}/{row['n']}" if row['n'] else 'missing',ha='center',fontsize=9)
        ax.set(title=name,ylim=(0,115),ylabel='Safe goals reached (%)')
        ax.set_xticks(np.arange(len(arms)),[a if len(a)<14 else a[:12] for a in arms],rotation=35,ha='right',fontsize=9)
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    for ax in list(axs.flat)[len(names):]:ax.set_visible(False)
    fig.suptitle(title,fontsize=13)
    fig.text(.5,.005,'Labels are safe goals / completed episodes. Descriptive 95% world block bootstrap intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.025,1,.96))
    fig.savefig(directory/'success_by_condition.png',dpi=190);fig.savefig(directory/'success_by_condition.svg');plt.close(fig)
    return summary
