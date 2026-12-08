#!/usr/bin/env python3
"""Compare a frozen actor with static parameters on the same complete missions."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c,runtime


def compare(actor,static):
    def read(directory):
        result=c.read_json(Path(directory)/'evaluation.json')
        rows={r['case']['id']:r for r in result['results']}
        if (result.get('software_errors') or len(rows)!=result['episodes']
                or len(result['results'])!=len(rows) or not rows
                or any(r['status']!='complete' for r in rows.values())):
            raise ValueError('Both evaluations must be complete without software errors')
        metadata=c.read_json(Path(directory)/'metadata.json')
        if metadata.get('cases') and {x['id'] for x in metadata['cases']}!=set(rows):
            raise ValueError('Evaluation is missing declared cases')
        return rows,metadata
    a,am=read(actor);s,sm=read(static)
    if set(a)!=set(s):raise ValueError('Evaluations must use identical cases')
    if am.get('task_version') != sm.get('task_version'):
        raise ValueError('Evaluations use different task versions')
    if any(am[k]!=sm[k] for k in ('cfg','cases','features','history','action_bounds','reward')):
        raise ValueError('Evaluations must use the same parameter task and configuration')
    rows=[];horizon=float(am['reward'].get('time_scale_s',160.))
    if not math.isfinite(horizon) or horizon<=0:raise ValueError('Invalid mission horizon')
    for key in sorted(a):
        x,y=a[key],s[key]
        if x['case']!=y['case'] or not x.get('physical_sha256') or x['physical_sha256']!=y.get('physical_sha256'):
            raise ValueError('Physical pairing differs')
        if x['strategy']=='static_parameters' or y['strategy']!='static_parameters':
            raise ValueError('Supply a learned actor first and the static control second')
        x,y=x['result'],y['result']
        common_safe=x['safe_success'] and y['safe_success']
        for result in (x,y):
            if result['safe_success'] and result['violations']:
                raise ValueError('Safe mission cannot contain critical violations')
            # The repaired engine retains its historical floating-point loop
            # boundary. It can finish at most one control tick after the nominal
            # deadline; preserve those traces while capping the deadline metric.
            tick=float(result.get('control_dt_s', .1))
            if (not math.isfinite(tick) or not 0<tick<=.1+1e-9 or
                    not math.isfinite(result['time']) or not 0<=result['time']<=horizon+tick+1e-6):
                raise ValueError('Invalid mission time')
        ex,ey=x.get('energy') or {},y.get('energy') or {}
        if ex.get('model')!=ey.get('model'):raise ValueError('Energy model mismatch')
        wx,wy=ex.get('positive_work_j'),ey.get('positive_work_j')
        if any(w is not None and (not math.isfinite(w) or w<0) for w in (wx,wy)):
            raise ValueError('Invalid mechanical work')
        rows.append(dict(case=a[key]['case'],actor_safe=x['safe_success'],static_safe=y['safe_success'],
            actor_failure=x['failure'],static_failure=y['failure'],
            actor_critical_ticks=x['violations'],static_critical_ticks=y['violations'],
            actor_capped_mission_time_s=min(x['time'],horizon) if x['safe_success'] else horizon,
            static_capped_mission_time_s=min(y['time'],horizon) if y['safe_success'] else horizon,
            actor_positive_work_j=wx,static_positive_work_j=wy,
            energy_model=ex.get('model'),
            common_safe=common_safe,
            common_safe_time_delta_s=x['time']-y['time'] if common_safe else None,
            common_safe_work_delta_j=wx-wy if common_safe and wx is not None and wy is not None else None))
    if len({r['energy_model'] for r in rows if r['actor_positive_work_j'] is not None or r['static_positive_work_j'] is not None})>1:
        raise ValueError('Mixed energy models across cases')
    blocks=defaultdict(list)
    for row in rows:blocks[row['case']['world_block']].append(row)
    safe_deltas=[statistics.mean(int(r['actor_safe'])-int(r['static_safe']) for r in blocks[k]) for k in sorted(blocks)]
    capped_deltas=[statistics.mean(r['actor_capped_mission_time_s']-r['static_capped_mission_time_s'] for r in blocks[k]) for k in sorted(blocks)]
    actor_safe=sum(r['actor_safe'] for r in rows);static_safe=sum(r['static_safe'] for r in rows)
    def work_summary(arm,safe):
        values=[r[arm+'_positive_work_j'] for r in rows]
        total=sum(values) if all(x is not None for x in values) else None
        return dict(total_positive_work_j=total,
                    work_per_safe_mission_j=total/safe if total is not None and safe else None)
    saved_source=am.get('source',{}).get('sha256')
    same_source=bool(saved_source) and saved_source==sm.get('source',{}).get('sha256')
    def execution_sources(episodes):
        # Saved metadata can predate a resumed evaluation. Missing per-episode
        # provenance is unknown; it cannot establish identical execution code.
        return sorted({row.get('actual_source_sha256') or row.get('source_sha256') or 'unknown'
                       for row in episodes.values()})
    actor_sources=execution_sources(a);static_sources=execution_sources(s)
    same_execution=(None if 'unknown' in actor_sources+static_sources
                    else len(actor_sources)==len(static_sources)==1 and actor_sources==static_sources)
    return dict(episodes_per_arm=len(rows),world_blocks=len(blocks),
        actor_safe_goals=actor_safe,static_safe_goals=static_safe,
        actor_only_safe=sum(r['actor_safe'] and not r['static_safe'] for r in rows),
        static_only_safe=sum(r['static_safe'] and not r['actor_safe'] for r in rows),
        safe_completion_delta=statistics.mean(safe_deltas),safe_completion_delta_ci95=c.block_ci(safe_deltas),
        capped_mission_time_delta_s=statistics.mean(capped_deltas),capped_mission_time_delta_ci95=c.block_ci(capped_deltas),
        interval_kind='world block percentile bootstrap 95 percent; undefined with fewer than two blocks',
        actor_work=work_summary('actor',actor_safe),static_work=work_summary('static',static_safe),
        same_saved_source=same_source,
        actor_execution_sources=actor_sources,static_execution_sources=static_sources,
        same_execution_source=same_execution,
        execution_source_note='Per-episode actual_source_sha256 takes precedence over source_sha256. Missing execution labels remain unknown; saved metadata alone cannot prove matching execution code.',
        common_safe_pairs=sum(r['common_safe'] for r in rows),rows=rows,
        interpretation='Exploratory transfer probe. Safe completion is primary; every failed/unsafe mission receives the full deadline in capped time. Total work includes failures. Conditional safe-pair work alone cannot establish savings. Confidence intervals resample world blocks, not correlated appearances. Different or unknown execution source versions confound attribution; matching saved metadata alone does not resolve this.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',required=True);p.add_argument('--static',required=True)
    p.add_argument('--out',default='results/learning_transfer_comparison')
    a=p.parse_args(argv);result=compare(a.actor,a.static);target=runtime.destination(a.out)
    c.write_json(target/'comparison.json',result)
    print(f"Actor {result['actor_safe_goals']}/{result['episodes_per_arm']} safe; static {result['static_safe_goals']}/{result['episodes_per_arm']} safe. {target/'comparison.json'}")
    return 0
if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,FileNotFoundError) as error:print(str(error),file=sys.stderr);raise SystemExit(2)
