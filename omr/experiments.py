"""Frozen multi-arm mechanism designs, complete pairing and activity counts."""
from __future__ import annotations
from collections import Counter
import math
from . import calibration as c,benchmarking as b,configuration
from .experimental import arms

PROTOCOL='omr_mechanism_v1'


def design(question,*,cfg=None,seed0=1800000,worlds=2,horizon=160.,absolute_slip_threshold=.25,absolute_attitude_threshold_deg=18.):
    if type(worlds) is not int or worlds<1:raise ValueError('worlds must be positive')
    if type(seed0) is not int:raise ValueError('seed0 must be an integer')
    if (isinstance(absolute_slip_threshold,bool) or not 0<absolute_slip_threshold<1
            or isinstance(absolute_attitude_threshold_deg,bool) or not 0<absolute_attitude_threshold_deg<90):
        raise ValueError('Absolute trigger thresholds outside declared bounds')
    if not math.isfinite(horizon) or horizon<=0 or not math.isclose(horizon/.1,round(horizon/.1),abs_tol=1e-7):
        raise ValueError('Horizon must contain a positive whole number of control ticks')
    base=configuration.load(overrides=cfg)
    if base['information_mode']!='normal':raise ValueError('Mechanism experiments require ordinary information')
    treatments=[]
    for arm in arms(question):
        if arm['name']=='no_strategic_return' and base['mobility_return_scope']!='independent':
            raise ValueError('Independent physical recovery is required for this action ablation')
        treatments.append({**arm,'cfg':c.resolve({**base,**arm['overrides']})})
    result=dict(protocol=PROTOCOL,question=question,cases=b.canonical_cases(seed0,worlds),
                arms=treatments,horizon_s=horizon,source=c.source_identity(),environment=c.environment(),
                trigger_settings=dict(absolute_slip_threshold=absolute_slip_threshold,absolute_attitude_threshold_deg=absolute_attitude_threshold_deg),
                evaluation_phase='development',scope='Mechanism experiment, not checkpoint qualification or a published SOTA reproduction')
    result['id']=c.digest(result)[:20]
    return result


def validate(data):
    if data.get('protocol')!=PROTOCOL or data.get('id')!=c.digest({k:v for k,v in data.items() if k!='id'})[:20]:
        raise ValueError('Unsupported or modified experiment design')
    if not data['cases'] or len({x['id'] for x in data['cases']})!=len(data['cases']):raise ValueError('Duplicate or empty cases')
    if not data['arms'] or len({x['name'] for x in data['arms']})!=len(data['arms']):raise ValueError('Duplicate or empty arms')
    for arm in data['arms']:
        if c.resolve(arm['cfg'])!=arm['cfg']:raise ValueError('Unresolved treatment configuration')


def jobs(data):
    validate(data)
    # Rotate arm order across worlds to reduce consistent process warmup bias.
    values=[]
    for i,case in enumerate(data['cases']):
        offset=i%len(data['arms']);ordered=data['arms'][offset:]+data['arms'][:offset]
        for arm in ordered:
            values.append(dict(case=case,arm=arm['name'],strategy=arm['strategy'],
                               job_key=c.digest([data['id'],case['id'],arm['name']])[:24]))
    return values


def return_activity(diagnostics):
    """Count observed candidates; no evaluator-defined opportunity is invented."""
    result=Counter();rejected=Counter()
    for row in diagnostics:
        decision=row.get('decision')
        if not decision:continue
        result['decision_calls']+=1;detail=decision.get('detail') or {}
        count=detail.get('return_candidates_considered',0);result['anchors_considered']+=count
        result['calls_with_anchors']+=bool(count)
        result['return_selections']+=decision['action']=='revert'
        for candidate in detail.get('candidates',[]):
            if candidate.get('action')!='revert':continue
            reason=candidate.get('rejection')
            if reason:rejected[reason]+=1
            else:result['admissible_candidates']+=1
    return dict(counts=dict(result),rejections=dict(rejected),
                scope='Observed selector calls only; zero candidates does not prove no physical recovery opportunities')


def summarize(data,rows):
    expected={job['job_key']:job for job in jobs(data)};found={};physical={}
    for row in rows:
        key=row.get('job_key')
        if key not in expected or key in found:raise ValueError('Unexpected or duplicate experiment row')
        job=expected[key]
        if row.get('design_id')!=data['id'] or any(row.get(k)!=job[k] for k in ('case','arm','strategy')):
            raise ValueError('Experiment row identity mismatch')
        if row.get('status') not in ('complete','error'):raise ValueError('Unknown job status')
        if row['status']=='complete':
            result=row.get('result',{})
            if (type(result.get('success')) is not bool or type(result.get('violations')) is not int or result['violations']<0
                or any(isinstance(result.get(k),bool) or not isinstance(result.get(k),(int,float)) or not math.isfinite(result[k]) or result[k]<0 for k in ('time','hazard_time'))):
                raise ValueError('Invalid outcome metrics')
            if bool(result['success'])!=(result.get('failure') is None):raise ValueError('Goal/failure inconsistency')
            if result['time']>data['horizon_s']+.100001 or result['hazard_time']>result['time']+1e-8:raise ValueError('Impossible episode duration')
            if result.get('information_mode','normal')!='normal':raise ValueError('Privileged observations in ordinary experiment')
            if (not isinstance(row.get('physical_sha256'),str) or not row['physical_sha256']
                    or not isinstance(row.get('execution_source'),str) or not row['execution_source']
                    or not isinstance(row.get('environment'),dict) or not row['environment']):
                raise ValueError('Missing execution provenance')
            layout=c.digest(row['case']['layout'])
            if layout in physical and physical[layout]!=row['physical_sha256']:raise ValueError('Physical pairing mismatch')
            physical[layout]=row['physical_sha256']
        found[key]=row
    errors=sum(r['status']=='error' for r in found.values());missing=len(expected)-len(found)
    sources=sorted({r['execution_source'] for r in found.values() if r['status']=='complete'})
    environments={c.digest(r['environment']) for r in found.values() if r['status']=='complete'}
    state=dict(expected=len(expected),completed=len(found)-errors,missing=missing,software_errors=errors,
               execution_sources=sources,mixed_sources=len(sources)>1,mixed_environments=len(environments)>1,
               status='incomplete' if errors or missing else 'complete',summary=None,paired=None)
    if errors or missing:return state
    if len(sources)!=1 or len(environments)!=1:
        state['status']='mixed_execution';return state
    flat=[b.flatten({**r,'horizon_s':data['horizon_s']},arm=r['arm']) for r in found.values()]
    state.update(summary=b.summaries(flat),paired=b.paired(flat,reference=data['arms'][0]['name']))
    if data['question']=='trigger_propagation':
        # Predeclared within-propagation trigger contrasts, plus the difference
        # of those deltas. Resample physical world families, not appearances.
        by={(r['arm'],r['case']['id']):r for r in found.values()};blocks={}
        for case in data['cases']:
            values={arm['name']:float(by[arm['name'],case['id']]['result']['success'] and by[arm['name'],case['id']]['result']['violations']==0) for arm in data['arms']}
            delta=(values['relative_common']-values['absolute_common'])-(values['relative_local']-values['absolute_local'])
            blocks.setdefault(case['world_block'],[]).append(delta)
        means=[sum(v)/len(v) for _,v in sorted(blocks.items())]
        state['safe_interaction']=dict(relative_minus_absolute_common_minus_local=sum(means)/len(means),
            world_blocks=len(means),ci95=c.block_ci(means) if len(means)>1 else None,
            interpretation='Exploratory interaction; matched absolute trigger still needs separate development calibration')
        all_pairs=b.paired(flat,reference='relative_common')
        state['paired'] += [p for p in all_pairs if p['comparator']=='absolute_common']
    return state
