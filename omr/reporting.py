"""Offline result reporting. Never runs physics, selects a policy or qualifies it.

Ledger adapters preserve campaign/phase denominators. Unknown formats and
missing safety fields stay unknown. Native/learning packages are not imported;
optional frozen-belief probes require NumPy/SciPy and the installed OMR code.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import zipfile

VERSION = 1
SKIP_DIRS = {'parent', 'reference_engine', 'evidence', '.git', '__pycache__', 'native_logs', 'figures'}
POLICIES = {'omr', 'omr_norevert', 'reactive', 'periodic', 'threshold', 'thr_revert'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def finite(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def average(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def clean(value):
    """Nonfinite auxiliary metrics become unknown, never embedded JavaScript NaN."""
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def canonical_case(value, fallback=None):
    """Use world + appearance + sensor seed, not unrelated per-tool hashes."""
    if isinstance(value, dict):
        if value.get('recipe') == 'saved_suite':
            return canonical_case(value['entry']['case'], fallback)
        layout = value.get('layout')
        if isinstance(layout, dict):
            condition = f"{layout.get('variant', layout.get('base_kind', 'unknown'))}:{value.get('appearance','unknown')}"
            key = digest([layout, value.get('appearance'), value.get('sensor_seed'), value.get('noise_repeat', 0)])
            name = f"w{layout.get('seed','?')}_{layout.get('variant','?')}_{value.get('appearance','?')}"
            world=value.get('world_block')
            if world is None and layout.get('seed') is not None:world=str(layout['seed'])
            return key, name, condition, world
        if value.get('recipe'):
            return digest(value), value.get('family', value.get('id', str(fallback))), value.get('family', 'stress'), str(value.get('seed'))
        if value.get('id') or value.get('legacy_kind'):
            name=f"{value['legacy_kind']}/{value.get('seed','?')}" if value.get('legacy_kind') else value['id']
            world=value.get('world_block')
            if world is None and value.get('seed') is not None:world=str(value['seed'])
            return str(value.get('id') or digest(value)),name,value.get('legacy_kind','unrecorded'),world
    return str(fallback or value or 'unknown'), str(fallback or value or 'unknown'), 'unrecorded', None


def environment_id(value):
    if isinstance(value, str): return value
    if not isinstance(value, dict): return None
    # Interpreter paths differ between copies without changing the runtime.
    keys = ('python', 'system', 'machine', 'versions', 'thread_environment')
    return digest({k: value.get(k) for k in keys})


@dataclass
class Campaign:
    id: str
    kind: str
    role: str
    path: Path
    meta: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    expected: int | None = None
    groups_expected: dict = field(default_factory=dict)
    document: dict = field(default_factory=dict)
    duplicates: int = 0


def normalize(raw, campaign, position):
    """Normalize only explicit episode outcomes; never infer unknown safety."""
    result = raw.get('result', raw)
    if not isinstance(result, dict): return None
    status = raw.get('status')
    if status is None: status = 'complete' if any(k in result for k in ('success', 'goal')) else 'error' if 'error' in raw else 'unknown'
    goal = result.get('success', result.get('goal', result.get('raw_goal')))
    safe = result.get('safe_success', result.get('safe'))
    violations = finite(result.get('violations'))
    if goal is not None and type(goal) is not bool:
        campaign.warnings.append(f'Record {position}: non-boolean goal ignored.'); goal = None
    if safe is None and goal is not None and violations is not None: safe = goal and violations == 0
    if safe is None and goal is False:safe=False
    if safe is not None and type(safe) is not bool: safe = None
    if safe is True and (goal is not True or (violations is not None and violations != 0)):
        campaign.warnings.append(f'Record {position}: inconsistent safe outcome rejected.'); return None
    if status not in ('complete', 'error'): return None
    if status == 'complete' and goal is None: return None
    case = raw.get('case', {})
    idx = raw.get('index', result.get('index'))
    if isinstance(case, dict) and str(case.get('family', '')).startswith('saved_'):
        idx = int(case['family'].split('_')[-1])
    # Saved-suite flat ledgers resolve through their declared suite when present.
    entries = campaign.meta.get('suite_cases', campaign.meta.get('preservation_entries', []))
    if not isinstance(case, dict) and isinstance(idx, int) and idx < len(entries): case = entries[idx]['case']
    fallback=raw.get('case_id',raw.get('case_name'))
    if not case and fallback is None and 'kind' in result and 'seed' in result:
        fallback=f"{result['kind']}/{result['seed']}"
    key, name, condition, world = canonical_case(case, fallback or (result.get('case', case) if not isinstance(case, dict) else None))
    if not isinstance(case, dict): name = str(result.get('case', case)); key = name
    if condition == 'unrecorded': condition = result.get('condition', raw.get('condition', condition))
    if world is None and raw.get('seed') is not None:world=str(raw['seed'])
    strategy = raw.get('strategy', result.get('strategy', campaign.meta.get('strategy', 'unrecorded')))
    profile = raw.get('profile', raw.get('candidate_id', raw.get('arm', campaign.meta.get('config_label', 'default'))))
    if strategy=='unrecorded' and isinstance(raw.get('arm'),str):
        parts=raw['arm'].rsplit('/',1)
        if parts[-1] in POLICIES|{'slip_relative','slip_absolute'}:
            strategy=parts[-1];profile=parts[0] if len(parts)==2 else 'default'
    phase = raw.get('split', raw.get('phase', campaign.meta.get('evaluation_phase', 'development')))
    if campaign.kind == 'runtime_audit': profile = raw.get('arm', 'unknown'); phase = 'parity'
    arm = str(profile) + ('/' + str(strategy) if strategy!='unrecorded' else '')
    cfg = raw.get('cfg',campaign.meta.get('profiles', {}).get(profile, campaign.meta.get('cfg', campaign.meta.get('resolved_config', {}))))
    if isinstance(campaign.meta.get('candidates'),list):
        cfg=next((x['cfg'] for x in campaign.meta['candidates'] if x['id']==profile),cfg)
    source = raw.get('actual_source_sha256', raw.get('execution_source_sha256', raw.get('source_sha256',raw.get('source'))))
    if not isinstance(source, str): source = None
    env = raw.get('environment', raw.get('execution_environment'))
    mobility = result.get('mobility') or {}
    energy = result.get('energy') or {}
    horizon = finite(result.get('horizon_s', raw.get('horizon_s',campaign.meta.get('horizon_s'))))
    elapsed = finite(result.get('time', result.get('time_s')))
    physical = raw.get('physical_sha256', case.get('physical_sha256') if isinstance(case, dict) else None)
    if physical is None and isinstance(case, dict): physical = case.get('entry', {}).get('physical_sha256')
    row = dict(mechanisms=result.get("mechanisms"),execution_status=result.get("execution_status"),campaign=campaign.id, role=campaign.role, arm=arm, profile=str(profile), strategy=str(strategy), phase=str(phase),
        case_key=key, case=name, index=idx, condition=condition, world=world,
        status=status, goal=goal, safe=safe, violations=violations,
        time_s=elapsed, horizon_s=horizon, capped_s=(min(elapsed,horizon) if safe and elapsed is not None else horizon) if horizon else finite(result.get('capped_s')),
        hazard_s=finite(result.get('hazard_time', result.get('hazard_s'))),
        distance_m=finite(result.get('distance', result.get('distance_m'))),
        wall_s=finite(raw.get('wall_s', result.get('wall', result.get('wall_s')))),
        work_j=finite(energy.get('positive_work_j', result.get('positive_work_j', result.get('work_j')))),
        work_model=energy.get('model', raw.get('work_model')),
        failure=result.get('failure') if goal is not True else ('unsafe_goal' if safe is False else 'safety_unrecorded' if safe is None else None),
        recovery_reason=mobility.get('reason', result.get('recovery_reason')),
        controller_reason=result.get('controller_stop_reason',result.get('controller_reason')),
        critical=result.get('critical_causes'),
        replans=result.get('n_replans', result.get('replans')),
        alarms=result.get('n_alarms'), strategic_returns=result.get('n_reverts', result.get('strategic_returns')),
        mobility_returns=result.get('n_mobility_returns', result.get('mobility_returns')),
        source=source, environment=environment_id(env), physical=physical,
        config_id=digest(cfg) if cfg else raw.get('cfg_sha256'), repeat=raw.get('repeat', 0),
        job_key=str(raw.get('job_key', f'{phase}/{arm}/{idx if idx is not None else key}/{raw.get("repeat",0)}')),
        events=result.get('events', []), evidence=[], error=raw.get('error'),
        experimental=bool(result.get('experimental_stack')))
    return row


def load_meta(folder):
    for filename in ('design.json', 'study.json', 'plan.json', 'run.json', 'manifest.json', 'metadata.json'):
        file = folder/filename
        if file.is_file():
            data = read_json(file)
            if isinstance(data, dict): return data
    return {}


def local_artifact(c,path):
    """A ledger cannot redirect artifact reads outside its selected campaign."""
    path=Path(path).resolve()
    if not path.is_relative_to(c.path.resolve()):
        c.warnings.append(f'Artifact outside campaign ignored: {path.name}');return None
    return path


def configure(c):
    meta = c.meta
    protocol = meta.get('protocol', '')
    if protocol == 'omr_stack_comparison_v1':
        c.kind = 'stack_comparison'
        for profile in meta['profiles']:
            for policy in meta['strategies']: c.groups_expected[(profile+'/'+policy,'development')] = len(meta['cases'])
        c.expected = len(meta['cases'])*len(meta['profiles'])*len(meta['strategies'])
    elif protocol == 'operating_checkpoint_v1':
        c.kind = 'checkpoint'
        for split, cases in (('preservation',meta['preservation_entries']),('validation',meta['validation_cases'])):
            c.groups_expected[('default/'+meta['strategy'],split)] = len(cases)
        c.expected = sum(c.groups_expected.values())
        q = c.path/'qualification.json'
        if q.exists(): c.document['qualification'] = read_json(q)
        else: c.warnings.append('No qualification decision file supplied.')
    elif meta.get('purpose') == 'preservation_source_diagnostic':
        c.kind = 'runtime_audit'; c.expected = len(meta.get('jobs', []))
        c.groups_expected = dict(Counter((str(x['arm'])+'/'+meta.get('strategy','omr'),'parity') for x in meta.get('jobs', [])))
        q = c.path/'summary.json'
        if q.exists(): c.document['parity'] = read_json(q)
    elif meta.get('purpose') == 'diagnostic_baseline_comparison':
        c.kind = 'policy_benchmark'; c.expected = len(meta['cases'])*len(meta['strategies'])
        for policy in meta['strategies']:
            c.groups_expected[(meta.get('config_label','default')+'/'+policy,meta.get('evaluation_phase','development'))]=len(meta['cases'])
    elif 'indices' in meta and 'suite_cases' in meta:
        c.kind = 'saved_suite'; c.expected = len(meta['indices'])
        c.groups_expected[(meta.get('config_label','default')+'/'+meta.get('strategy','unrecorded'),'development')]=len(meta['indices'])
    elif 'task_version' in meta:
        c.kind = 'learning_evaluation'
        if isinstance(meta.get('cases'), list): c.expected = len(meta['cases'])
    elif isinstance(meta.get('cases'),dict) and isinstance(meta.get('candidates'),list):
        c.kind='parameter_study_phase';phase=meta.get('_ledger_phase','tuning')
        selected=meta['candidates'] if phase=='tuning' else []
        selection_file=c.path/('shortlist.json' if phase=='validation' else 'frozen_profiles.json')
        if phase!='tuning' and selection_file.is_file():
            selection=read_json(selection_file)
            ids=selection.get('candidate_ids',selection.get('evaluation_candidate_ids',[]))
            selected=[x for x in meta['candidates'] if x['id'] in ids]
        if not selected:c.warnings.append('Selection descriptor absent; expected candidate denominator is unknown.')
        for item in selected:c.groups_expected[(item['id']+'/'+item['strategy'],phase)]=len(meta['cases'].get(phase,[]))
        c.expected=sum(c.groups_expected.values()) if c.groups_expected else None
    elif isinstance(meta.get('jobs'), list): c.expected = len(meta['jobs'])


def add_records(c, records, ledger):
    latest = {}
    for i, raw in enumerate(records):
        if not isinstance(raw, dict): c.warnings.append(f'Record {i}: expected object.'); continue
        if c.kind == 'stack_comparison' and raw.get('design_id') != c.meta['id']:
            c.warnings.append(f'Foreign design record {i} rejected.'); continue
        if c.kind=='stack_comparison' and (raw.get('case') not in c.meta['cases'] or
                raw.get('profile') not in c.meta['profiles'] or raw.get('strategy') not in c.meta['strategies']):
            c.warnings.append(f'Foreign case/profile/policy at record {i} rejected.');continue
        if c.kind=='checkpoint':
            if raw.get('plan_id')!=c.meta['id'] or raw.get('cfg_sha256')!=c.meta['cfg_sha256']:
                c.warnings.append(f'Checkpoint identity mismatch at record {i} rejected.');continue
            entries=c.meta.get('preservation_entries' if raw.get('split')=='preservation' else 'validation_cases',[])
            idx=raw.get('index')
            if (raw.get('split') not in ('preservation','validation') or type(idx) is not int or
                    not 0<=idx<len(entries)):
                c.warnings.append(f'Checkpoint index/split mismatch at record {i} rejected.');continue
            case=entries[idx]['case'] if raw['split']=='preservation' else entries[idx]
            if raw.get('case')!=case:
                c.warnings.append(f'Checkpoint case mismatch at record {i} rejected.');continue
        row = normalize(raw, c, i)
        if row is None: c.warnings.append(f'Record {i} is not a supported valid episode.'); continue
        if row['job_key'] in latest: c.duplicates += 1
        latest[row['job_key']] = (row, raw)
    for row, raw in latest.values():
        prefix = c.path/'episodes'/row['job_key']
        event_path = local_artifact(c,c.path/raw['action_log'] if isinstance(raw.get('action_log'),str) else Path(str(prefix)+'.actionlog.jsonl'))
        if event_path is not None and event_path.is_file():
            kept = [];counts=Counter();query_wall_ms=0.
            with event_path.open(encoding='utf-8') as stream:
                for i, line in enumerate(stream, 1):
                    try: item = json.loads(line)
                    except ValueError: c.warnings.append(f'{event_path.name}:{i}: invalid event record.'); continue
                    if not isinstance(item,dict) or not isinstance(item.get('d',{}),dict):
                        c.warnings.append(f'{event_path.name}:{i}: unsupported event payload.');continue
                    ev, data = item.get('ev'), item.get('d', {})
                    counts[ev]+=1
                    if ev=='plan_result':query_wall_ms+=finite(data.get('dur_ms')) or 0.
                    if ev == 'plan_result' and not data.get('found', True):
                        kept.append(dict(t=item.get('t'),event=ev,detail=data))
                    elif ev in {'controller_stop','controller_retry','controller_blocked','commit_rejected','alarm_gate','own_write_recorded','return_alternative_rejected'} or str(ev).startswith('mobility_'):
                        kept.append(dict(t=item.get('t'),event=ev,detail=data))
            row['evidence'].append(event_path.name)
            row['reason_events'] = kept[-80:]
            row['event_counts'] = dict(counts)
            row['planner_queries']=counts['plan_request']
            row['planner_query_wall_s']=query_wall_ms/1000.
        snapshot = Path(str(prefix)+'_terminal.json')
        if c.kind == 'runtime_audit': snapshot = c.path/f"{int(row['repeat']):02d}_{row['index']:03d}_{row['profile']}_terminal.json"
        snapshot=local_artifact(c,snapshot)
        if snapshot is not None and snapshot.is_file():
            state = read_json(snapshot)
            row['snapshot'] = dict(file=str(snapshot.relative_to(c.path)), search=state.get('search'), admission=state.get('admission'),
                tick=state.get('tick'), mobility=state.get('mobility'), monitor=state.get('monitor'))
            row['evidence'].append(snapshot.name)
            first=snapshot.with_name(snapshot.name.replace('_terminal.json','_first_critical.json'))
            if first.is_file():row['critical_snapshot']=str(first.relative_to(c.path))
    c.rows = [r for r,raw in latest.values()]
    if c.expected is not None and not c.groups_expected:
        keys={(r['arm'],r['phase']) for r in c.rows}
        if len(keys)==1:c.groups_expected[next(iter(keys))]=c.expected


def scan(inputs, histories=()):
    campaigns, auxiliaries, notices = [], [], []
    for role, paths in (('current', inputs),('historical', histories)):
        for value in paths:
            source = Path(value).expanduser().resolve()
            if not source.exists(): raise ValueError(f'Input does not exist: {source}')
            # A repository input means its active results, not nested archives.
            root = source/'results' if source.is_dir() and (source/'results').is_dir() else source
            if root.is_file(): files = [root]
            else: files = sorted(p for p in root.rglob('*') if p.is_file() and not any(s in SKIP_DIRS or s.startswith('.venv') for s in p.relative_to(root).parts))
            ledgers = [p for p in files if p.name.endswith('episodes.jsonl') or p.name in ('tuning.jsonl','validation.jsonl','final.jsonl') or
                       (p==root and p.suffix=='.jsonl' and not p.name.endswith(('.actionlog.jsonl','_trace.jsonl','_ticks.jsonl')))]
            ledger_folders = {p.parent for p in ledgers}
            for ledger in ledgers:
                c = Campaign(str(ledger.parent.relative_to(root)) if root.is_dir() else ledger.stem, 'episode_ledger',role,ledger.parent,load_meta(ledger.parent))
                if c.id == '.': c.id = ledger.parent.name
                if ledger.stem in ('tuning','validation','final'):
                    c.id+='/'+ledger.stem;c.meta['_ledger_phase']=ledger.stem
                c.id = f'{role}:{source.name}/{c.id}'
                configure(c)
                records=[]
                with ledger.open(encoding='utf-8') as stream:
                    for line_number,line in enumerate(stream,1):
                        if not line.strip(): continue
                        try: records.append(json.loads(line))
                        except ValueError: c.warnings.append(f'Invalid ledger JSON at line {line_number}; other records retained.')
                add_records(c,records,ledger); campaigns.append(c)
            for file in files:
                if file.suffix not in ('.json','.gz'): continue
                if file.name.endswith('_summary.json') and file.with_name(file.name[:-13]+'_run.json').exists():continue
                if file.name.endswith(('_terminal.json','_first_critical.json','.actionlog.jsonl.gz','_semantic.json.gz')): continue
                try:
                    if file.name.endswith('_spans.json') or file.stat().st_size>32*1024**2: continue
                    if file.parent in ledger_folders and file.name in ('design.json','manifest.json','plan.json','run.json','metadata.json','summary.json','qualification.json','evaluation.json'): continue
                    # Per-episode copies are mirrors of the authoritative ledger.
                    if any(folder in file.parents for folder in ledger_folders) and file.name.endswith(('_run.json','_summary.json')): continue
                    data=read_json(file)
                except (ValueError,OSError,UnicodeError): notices.append(f'Unreadable JSON: {file.name}'); continue
                c = Campaign(f'{role}:{source.name}/{file.name}','standalone',role,file.parent,load_meta(file.parent))
                records=None
                if isinstance(data,list) and data and all(isinstance(x,dict) and any(k in x for k in ('success','goal','result')) for x in data):
                    # Previously normalized historical ledgers retain their own
                    # campaign names: never merge unrelated historical trials.
                    partition=defaultdict(list)
                    for item in data: partition[str(item.get('campaign',file.stem))].append(item)
                    for label,items in partition.items():
                        sub=Campaign(c.id+'/'+label,'historical_episodes',role,file.parent,{})
                        add_records(sub,items,file);campaigns.append(sub)
                    continue
                if isinstance(data,dict):
                    if data.get('protocol')=='omr_development_gate_v1':
                        auxiliaries.append(dict(type='development_gate',file=str(file),data=data));continue
                    if 'paired_outcomes' in data:
                        for label in ('yours','revised','incoming'):
                            records=[dict(x[label],case=x['case'],arm=label) for x in data['paired_outcomes'] if label in x]
                            if records:
                                sub=Campaign(c.id+'/'+label,'historical_reference','historical',file.parent,{})
                                add_records(sub,records,file);campaigns.append(sub)
                        continue
                    if isinstance(data.get('results'),list) and data['results'] and isinstance(data['results'][0],dict) and ('result' in data['results'][0] or 'success' in data['results'][0]):
                        records=data['results'];c.kind='learning_evaluation' if 'task_version' in c.meta else 'result_list'
                    elif isinstance(data.get('result'),dict) and any(k in data['result'] for k in ('success','goal')):
                        records=[data];c.kind='headless_episode'
                    elif any(k in data for k in ('success','goal')) and 'strategy' in data:
                        records=[data];c.kind='legacy_episode'
                    elif data.get('purpose')=='performance_microbenchmark':
                        auxiliaries.append(dict(type='runtime_micro',file=str(file),data=data));continue
                    elif ('metrics' in data or 'mIoU' in data or 'mean_iou' in data or 'miou' in data) and not records:
                        auxiliaries.append(dict(type='dataset_metrics',file=str(file),data=data));continue
                    elif file.name in ('evaluation.json','training_summary.json','checks.json','batch_evaluation.json'):
                        auxiliaries.append(dict(type='other_summary',file=str(file),data=data));continue
                if records is not None:
                    configure(c);add_records(c,records,file);campaigns.append(c)
                elif isinstance(data,dict) and (file.name=='summary.json' or file.name.endswith('_summary.json')):
                    auxiliaries.append(dict(type='unadapted_summary',file=str(file),data=data))
    # Explicitly overlapping input folders must not double count one ledger.
    unique={}
    for c in campaigns:
        key=(str(c.path),c.kind,c.role,digest(sorted(r['job_key'] for r in c.rows)))
        if key in unique: notices.append(f'Overlapping input skipped: {c.id}')
        else: unique[key]=c
    return list(unique.values()),auxiliaries,notices


def aggregate(c):
    groups=[]; keys=set(c.groups_expected)|{(r['arm'],r['phase']) for r in c.rows}
    for arm,phase in sorted(keys):
        attempts=[r for r in c.rows if (r['arm'],r['phase'])==(arm,phase)]
        rows=[r for r in attempts if r['status']=='complete']
        safe=[r for r in rows if r['safe'] is True]
        groups.append(dict(arm=arm,phase=phase,completed=len(rows),errors=len(attempts)-len(rows),expected=c.groups_expected.get((arm,phase)),
            goals=sum(r['goal'] is True for r in rows),safe_goals=len(safe),unknown_safe=sum(r['safe'] is None for r in rows),
            unsafe_goals=sum(r['goal'] is True and r['safe'] is False for r in rows),
            capped_s=average([r['capped_s'] for r in rows]),safe_time_s=average([r['time_s'] for r in safe]),
            hazard_s=average([r['hazard_s'] for r in rows]),work_j=sum(r['work_j'] for r in rows if r['work_j'] is not None),
            work_known=sum(r['work_j'] is not None for r in rows),
            positive_work_per_safe_attempt_j=(sum(r['work_j'] for r in rows if r['work_j'] is not None)/len(safe)) if safe and all(r['work_j'] is not None for r in rows) else None,
            failures=dict(Counter(r['failure'] or r['recovery_reason'] or 'unspecified' for r in rows if not r['safe'])),
            controller_reasons=dict(Counter(r['controller_reason'] for r in rows if r['controller_reason'])),
            recovery_reasons=dict(Counter(r['recovery_reason'] for r in rows if r['recovery_reason'])),
            critical={k:sum((r['critical'] or {}).get(k,0) for r in rows) for k in ('soft','rock','slope','union')},
            critical_known=sum(r['critical'] is not None for r in rows),
            work_models=sorted({r['work_model'] or 'unrecorded' for r in rows if r['work_j'] is not None}),
            strategic_returns=sum(r['strategic_returns'] or 0 for r in rows),strategic_known=sum(r['strategic_returns'] is not None for r in rows),
            mobility_returns=sum(r['mobility_returns'] or 0 for r in rows),alarms=sum(r['alarms'] or 0 for r in rows),
            replans=sum(r['replans'] or 0 for r in rows),
            logged_queries=sum(r.get('planner_queries',0) for r in rows),
            query_wall_s=sum(r.get('planner_query_wall_s',0.) for r in rows),
            query_known=sum('planner_queries' in r for r in rows),
            conditions=[dict(condition=name,n=len(v),safe_goals=sum(r['safe'] is True for r in v)) for name,v in group_by(rows,'condition').items()],
            sources=sorted({r['source'] or 'unrecorded' for r in rows}),environments=sorted({r['environment'] or 'unrecorded' for r in rows})))
    return groups


def group_by(rows,key):
    out=defaultdict(list)
    for row in rows: out[row[key]].append(row)
    return out


def pair(c):
    """Within-campaign, same-policy profile contrasts with explicit comparability."""
    refs = 'reference' if 'reference' in {r['profile'] for r in c.rows} else None
    if refs is None or c.kind=='runtime_audit': return []
    index={(r['case_key'],r['profile'],r['strategy'],r['phase'],r['repeat']):r for r in c.rows if r['status']=='complete'}
    result=[]
    for (case,profile,strategy,phase,repeat),b in index.items():
        if profile==refs: continue
        a=index.get((case,refs,strategy,phase,repeat))
        if a is None: continue
        flags=[]
        for field in ('physical','source','environment','horizon_s'):
            if a[field] is None or b[field] is None:flags.append(field+':unrecorded')
            elif a[field]!=b[field]:flags.append(field+':different')
        comparable=not flags
        delta=None if a['safe'] is None or b['safe'] is None else int(b['safe'])-int(a['safe'])
        result.append(dict(case=b['case'],index=b['index'],strategy=strategy,profile=profile,phase=phase,
            reference_safe=a['safe'],safe=b['safe'],delta=delta,comparable=comparable,caveats=flags,
            time_delta_s=None if not(a['safe'] and b['safe']) else b['time_s']-a['time_s'],
            reference_job=a['job_key'],job=b['job_key']))
    return result


def frozen_probe(row,base):
    """Reconstruct a local screen, not a native counterfactual execution."""
    from .snapshots import load_query
    from .planner import PurePursuit
    from .control import FootprintValidator
    from .feasibility import screen_path,layers
    import numpy as np
    file=(Path(base)/row['snapshot']['file']).with_suffix('.npz')
    if not file.is_file(): return dict(error='NPZ not supplied')
    b,meta,path=load_query(file);pose=meta['tick']['pre_pose']
    if path is None or not len(path): return dict(error='No stored path')
    tracker=PurePursuit();tracker.idx=int(np.argmin(np.linalg.norm(path-np.asarray(pose[:2]),axis=1)))
    command=tracker.step(pose,path,belief=b)
    tgt=tracker.idx
    while tgt<len(path)-1 and np.linalg.norm(path[tgt]-pose[:2])<tracker.L:tgt+=1
    if b.cfg.get('shared_admissibility'):
        while tgt>tracker.idx and not screen_path(b,path[tgt:tgt+1],pose,allow_start_exit=True).ok:tgt-=1
    error=(math.atan2(path[tgt,1]-pose[1],path[tgt,0]-pose[0])-pose[2]+math.pi)%(2*math.pi)-math.pi
    validator=FootprintValidator(b,b.cfg,include_exclusion=False)
    states=validator.rollout(pose,np.tile([0.,np.clip(2*error,-tracker.w_max,tracker.w_max)],(10,1)),.1)
    iy,ix,outside,inside=validator._indices(states)
    bad=validator.blocked[iy,ix]&inside
    initial=np.zeros_like(validator.observed);initial[iy[0,0,inside[0,0]],ix[0,0,inside[0,0]]]=True
    unseen=~validator.observed[iy,ix]&~initial[iy,ix]&inside
    cells=sorted(set(zip(iy[bad].tolist(),ix[bad].tolist())))
    center=b.xy_to_ij(*pose[:2]);physical,planning,exclusion=layers(b)
    sensitivity=[]
    if bad[:,0].any():
        for margin in (0.,.02,.04,.06,.08,.1):
            trial=FootprintValidator(b,{**b.cfg,'footprint_margin_m':margin},include_exclusion=False)
            proposed=trial.rollout(pose,np.tile([0.,np.clip(2*error,-tracker.w_max,tracker.w_max)],(10,1)),.1)
            sensitivity.append(dict(margin_m=margin,valid=bool(trial.valid(proposed,observed_rotation=True)[0])))
    return dict(recorded_stop=row['controller_reason'],replayed_stop=tracker.last_stop_reason,
        reconstructed_index=tracker.idx,command=[float(x) for x in command[:2]],
        heading_error_deg=math.degrees(error),physical_rotation_ok=bool(validator.valid(states)[0]),
        observed_rotation_ok=bool(validator.valid(states,observed_rotation=True)[0]),
        initial_overlap=bool(bad[:,0].any()),blocked_state_indices=np.flatnonzero(bad.any(axis=-1)[0]).tolist(),
        center_cell=[int(x) for x in center],center_blocked=bool((physical|planning|exclusion)[center]),
        margin_sensitivity=sensitivity,
        unknown_new_cells=len(set(zip(iy[unseen].tolist(),ix[unseen].tolist()))),
        blocked_cells=[dict(cell=list(cell),xy=list(b.ij_to_xy(*cell)),measured_obstacle=bool(b.measured_obstacles()[cell]),
            probability=float(b.p_lethal_slope()[cell])) for cell in cells],
        scene=dict(pose=list(pose),path=path[:20].tolist(),resolution=b.res,
                   half_length=validator.half_length,half_width=validator.half_width,
                   turn_states=states[0,::max(1,len(states[0])//5)].tolist()),
        scope='Frozen kinematic screen using installed OMR; nearest-path index reconstructed, not simulator restoration. Initial footprint overlap is a raster/clearance condition, not proof of native contact.')


def critical_probe(row,base):
    """Inspect already-stored sensor belief at first evaluator-critical contact."""
    from .snapshots import load_query
    file=(Path(base)/row['critical_snapshot']).with_suffix('.npz')
    b,meta,_=load_query(file);probability=b.p_lethal_slope();obstacles=b.measured_obstacles()
    positions=[]
    for phase in ('pre_pose','post_pose'):
        xy=meta['tick'][phase][:2];cell=b.xy_to_ij(*xy)
        positions.append(dict(phase=phase,xy=xy,cell=[int(x) for x in cell],height_observations=int(b.n_obs[cell]),
            estimated_slope_deg=float(b.slope[cell]),slope_probability=float(probability[cell]),measured_obstacle=bool(obstacles[cell])))
    return dict(time_s=meta['tick']['post_t'],positions=positions,truth_causes=meta['tick'].get('critical_causes'),
                command=meta['tick'].get('selected_command'),scope='Stored pre-control belief queried at pre/post positions; evaluator causes remain diagnostic-only.')


def probe_signature(base,relative):
    """Equal poses are insufficient: cache only identical state/metadata bytes."""
    h=hashlib.sha256();path=Path(base)/relative
    for file in (path,path.with_suffix('.npz')):
        if not file.is_file():return digest(str(file))
        with file.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def conclusions(campaigns):
    findings=[]
    for c in campaigns:
        if c['role']=='historical': continue
        q=c['documents'].get('qualification')
        if q is not None:
            p=q.get('preservation_metrics') or {}
            findings.append(dict(kind='checkpoint',tone='good' if q.get('qualified') else 'bad',title='Checkpoint qualified' if q.get('qualified') else 'No operating checkpoint',
                text=f"{p.get('goals','?')} raw / {p.get('safe_goals','?')} safe goals in {p.get('n','?')} preservation missions. " + ('Validation is absent; missing validation jobs are not failed navigation episodes.' if not q.get('validation_metrics') else 'See the recorded qualification gates.'),campaign=c['id']))
        p=c['documents'].get('parity')
        if p is not None:
            findings.append(dict(kind='parity',tone='good' if p.get('all_compared_equal') else 'bad',title='Instrumentation comparison',
                text=f"{p.get('completed',0)}/{p.get('expected','?')} executions; exact non-wall equality: {p.get('all_compared_equal')}. This is preservation, not a success-rate gain.",campaign=c['id']))
        changes=defaultdict(list)
        for p in c['pairs']: changes[(p['strategy'],p['profile'])].append(p)
        for (strategy,profile),pairs in changes.items():
            valid=[p for p in pairs if p['comparable'] and p['delta'] is not None]
            if not valid: continue
            wins=sum(p['delta']>0 for p in valid);losses=sum(p['delta']<0 for p in valid)
            if wins or losses:
                findings.append(dict(kind='paired',tone='good' if wins>losses else 'bad',title=f'{profile} · {strategy}',
                    text=f'{wins} safe gains, {losses} safe losses on {len(valid)} comparable cases. This is a selected development panel, not population performance.',campaign=c['id']))
    return findings


def build(inputs,histories=(),probe=False,probe_limit=12,notes=None):
    campaigns,auxiliary,notices=scan(inputs,histories)
    output=[];probed=0;probe_cache={}
    for c in campaigns:
        if probe:
            for row in c.rows:
                if row['failure']!='controller_blocked' or 'snapshot' not in row: continue
                sig='controller:'+str(row['controller_reason'])+probe_signature(c.path,row['snapshot']['file'])
                if sig in probe_cache:row['probe']=probe_cache[sig];continue
                if probed>=probe_limit: continue
                try: value=frozen_probe(row,c.path)
                except (ImportError,ValueError,OSError,KeyError,AttributeError,TypeError,IndexError,zipfile.BadZipFile) as error:value=dict(error=str(error))
                probe_cache[sig]=value;row['probe']=value;probed+=1
            for row in c.rows:
                if 'critical_snapshot' not in row:continue
                key='critical:'+probe_signature(c.path,row['critical_snapshot'])
                if key in probe_cache:row['critical_probe']=probe_cache[key];continue
                if probed>=probe_limit:continue
                try:value=critical_probe(row,c.path)
                except (ImportError,ValueError,OSError,KeyError,AttributeError,TypeError,IndexError,zipfile.BadZipFile) as error:value=dict(error=str(error))
                probe_cache[key]=value;row['critical_probe']=value;probed+=1
        groups=aggregate(c)
        if c.kind!='runtime_audit':
            for g in groups:
                if g['completed'] and (len(g['sources'])>1 or 'unrecorded' in g['sources']):
                    c.warnings.append(f"{g['arm']}: execution source mixed/unrecorded; causal comparisons are limited.")
        output.append(dict(id=c.id,kind=c.kind,role=c.role,path=str(c.path),expected=c.expected,
            recorded=len(c.rows),groups=groups,rows=c.rows,warnings=c.warnings,duplicates=c.duplicates,
            pairs=pair(c),documents=c.document,configuration=c.meta.get('profiles',c.meta.get('cfg',{})),
            horizon_s=c.meta.get('horizon_s'),evaluation_phase=c.meta.get('evaluation_phase'),
            criteria=c.meta.get('criteria'),supplied_reference=c.meta.get('preservation_reference')))
    current=[r for c in output if c['role']=='current' for r in c['rows']]
    return clean(dict(schema=VERSION,generated_utc=datetime.now(timezone.utc).isoformat(),campaigns=output,auxiliary=auxiliary,
        notices=notices,findings=conclusions(output),notes=notes or {},
        totals=dict(executions=len(current),complete=sum(r['status']=='complete' for r in current),
                    errors=sum(r['status']=='error' for r in current),unique_cases=len({r['case_key'] for r in current}),
                    world_blocks=len({r['world'] for r in current if r['world'] is not None})),
        definitions=dict(safe='Goal reached with zero evaluator critical ticks; not a full-footprint or real-world safety certificate.',
            capped='Mission time if safe, otherwise the declared horizon. A quicker failure is not faster completion.',
            critical='soft / rock / slope may overlap; union is the total. Absent cause counters are unknown, not zero.',
            energy='Positive wheel-shaft work under the recorded model; not battery energy. Failed and successful attempts have different exposure.',
            selection='Development panels target known cases. Duplicated cases across campaigns are repeated executions, not independent evidence.')))


def write_report(report,out):
    out=Path(out).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template=Path(__file__).with_name('report_template.html').read_text()
    html=template.replace('<!--REPORT_DATA-->',payload.replace('<','\\u003c').replace('&','\\u0026'))
    (out/'report.html').write_text(html,encoding='utf-8')
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    fields=['campaign','role','arm','phase','case','index','condition','world','status','goal','safe','violations','failure','controller_reason','recovery_reason','time_s','capped_s','hazard_s','work_j','source','environment','physical']
    with (out/'episodes.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for c in report['campaigns']:writer.writerows(c['rows'])
    # Reusing an output directory must not preserve figures from another run.
    for name in ('panel_goals','preservation_conditions','recorded_outcome_overlap','controller_footprint'):
        for ext in ('png','svg'):(out/'figures'/f'{name}.{ext}').unlink(missing_ok=True)
    return out/'report.html'


def export_figures(report,out):
    """Optional shareable figures for the largest current panel and checkpoint."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon,Rectangle
    except ImportError as error:
        raise ValueError('Static figures require Matplotlib; HTML works without --figures') from error
    target=Path(out)/'figures';target.mkdir(parents=True,exist_ok=True)
    panels=[c for c in report['campaigns'] if c['role']=='current' and c['kind']=='stack_comparison']
    checkpoint=next((c for c in report['campaigns'] if c['kind']=='checkpoint'),None)
    saved=[]
    def save(fig,name):
        for ext in ('svg','png'):
            path=target/f'{name}.{ext}';fig.savefig(path,dpi=170,bbox_inches='tight',facecolor='white');saved.append(str(path))
        plt.close(fig)
    with plt.rc_context({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#35445a','text.color':'#17263b'}):
        if panels:
            c=max(panels,key=lambda c:c['recorded']);groups=c['groups']
            fig,ax=plt.subplots(figsize=(10,max(3,len(groups)*.36)))
            y=list(range(len(groups)));ax.barh(y,[g['goals'] for g in groups],color='#e4b46a',label='Raw goals')
            ax.barh(y,[g['safe_goals'] for g in groups],color='#147d72',label='Safe goals')
            ax.set_yticks(y,[g['arm'] for g in groups]);ax.invert_yaxis()
            limit=max((g['completed'] for g in groups),default=1);ax.set_xlim(0,max(1,limit)*1.18)
            for i,g in enumerate(groups):ax.text(g['goals']+.15,i,f"{g['safe_goals']} safe / {g['goals']} raw / {g['completed']}",va='center',fontsize=9)
            ax.set_xlabel('Mission count · teal safe, amber additional raw goals');ax.set_title(c['id'].split('/')[-1]+' · selected development cases',loc='left',fontweight='bold')
            fig.tight_layout();save(fig,'panel_goals')
        if checkpoint:
            q=checkpoint['documents'].get('qualification',{});p=q.get('preservation_metrics') or {};comparison=q.get('preservation_comparison') or {}
            conditions=p.get('conditions',{})
            if conditions:
                fig,ax=plt.subplots(figsize=(8,3.7));names=list(conditions);values=[conditions[x]['safe_goals'] for x in names]
                ax.barh(names,values,color='#315fbd');ax.invert_yaxis();ax.set_xlim(0,max(d['n'] for d in conditions.values())*1.15)
                for i,name in enumerate(names):ax.text(values[i]+.25,i,f"{values[i]} / {conditions[name]['n']}",va='center')
                ax.set_xlabel('Safe goals');ax.set_title(f"Preservation: {p.get('safe_goals')} safe / {p.get('goals')} raw / {p.get('n')} missions",loc='left',fontweight='bold')
                fig.tight_layout();save(fig,'preservation_conditions')
            refs=(checkpoint.get('supplied_reference') or {}).get('paired_outcomes',[])
            if refs and comparison.get('compared')==len(refs):
                old=sum(x['yours']['safe'] for x in refs);lost=len(comparison['lost_safe']);gained=len(comparison['gained_safe']);both=old-lost;neither=len(refs)-old-gained
                values=[lost,both,gained,neither];labels=['Historical only','Both recorded versions','Candidate only','Neither'];colors=['#537cc6','#147d72','#8a70ad','#b33143']
                fig,ax=plt.subplots(figsize=(11,2.7));left=0
                for value,label,color in zip(values,labels,colors):
                    ax.barh([0],[value],left=left,color=color,label=f'{label}: {value}')
                    if value>=5:ax.text(left+value/2,0,str(value),ha='center',va='center',color='white',fontweight='bold')
                    left+=value
                ax.set_xlim(0,len(refs));ax.set_yticks([]);ax.set_xlabel('Saved-case count');ax.set_title('Complementary outcomes are not a deployable oracle',loc='left',fontweight='bold')
                ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.45),frameon=False)
                fig.text(.12,-.12,f"{old+gained}/{len(refs)} cases safe in at least one recorded version. Historical/current runtime differences apply; no online selection policy is established.",fontsize=9)
                save(fig,'recorded_outcome_overlap')
        row=next((r for c in report['campaigns'] for r in c['rows'] if r.get('probe',{}).get('initial_overlap')),None)
        if row:
            probe=row['probe'];s=probe['scene'];pose=s['pose'];fig,ax=plt.subplots(figsize=(6.4,6))
            def corners(p):
                x,y,a=p;c,d=math.cos(a),math.sin(a)
                return [(x+u*c-v*d,y+u*d+v*c) for u,v in ((-s['half_length'],-s['half_width']),(s['half_length'],-s['half_width']),(s['half_length'],s['half_width']),(-s['half_length'],s['half_width']))]
            for i,cell in enumerate(probe['blocked_cells']):
                x,y=cell['xy'];res=s['resolution'];ax.add_patch(Rectangle((x-res/2,y-res/2),res,res,color='#df8e9b',label='Blocked raster cell' if i==0 else None))
            for p in s['turn_states'][1:]:ax.add_patch(Polygon(corners(p),fill=False,edgecolor='#a9bce0',linewidth=.9))
            ax.add_patch(Polygon(corners(pose),facecolor='#315fbd22',edgecolor='#284d93',linewidth=2,label='Current padded footprint'))
            points=[p for p in s['path'] if math.hypot(p[0]-pose[0],p[1]-pose[1])<2.4]
            if points:ax.plot(*zip(*points),color='#147d72',label='Stored center path')
            ax.scatter([pose[0]],[pose[1]],s=20,color='#17263b');ax.set(xlim=(pose[0]-2.5,pose[0]+2.5),ylim=(pose[1]-2.5,pose[1]+2.5),xlabel='World x (m)',ylabel='World y (m)')
            ax.set_aspect('equal');ax.grid(alpha=.18);ax.set_title(f"Case {row['index']}: initial raster-clearance overlap",loc='left',fontweight='bold');ax.legend(loc='upper left',frameon=False,fontsize=9)
            fig.text(.12,-.02,'Frozen kinematic evidence; padded raster overlap is not proof of native physical contact.',fontsize=9);fig.tight_layout();save(fig,'controller_footprint')
    return saved


def unpack(path,target):
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            rel=Path(item.filename)
            if rel.is_absolute() or '..' in rel.parts or (item.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe ZIP member')
        archive.extractall(target)
    roots=[p for p in Path(target).iterdir() if p.is_dir()]
    return roots[0] if len(roots)==1 else Path(target)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',nargs='+',required=True,help='Result folders, repository roots, JSON/JSONL result files, or ZIP archives')
    parser.add_argument('--history',nargs='*',default=[],help='Explicit historical inputs, kept separate from current results')
    parser.add_argument('--notes',help='Optional editorial JSON: title, summary, sections [{title,text}], reviewer questions')
    parser.add_argument('--probe-frozen',action='store_true',help='Offline controller-screen reconstruction; NumPy/SciPy required, never physics')
    parser.add_argument('--probe-limit',type=int,default=12)
    parser.add_argument('--figures',action='store_true',help='Also export selected overview and frozen-footprint PNG/SVG figures; requires Matplotlib')
    parser.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    if args.probe_limit<0:parser.error('--probe-limit must be nonnegative')
    with tempfile.TemporaryDirectory(prefix='omr-report-') as tmp:
        resolved={}
        for role,values in (('input',args.input),('history',args.history)):
            resolved[role]=[]
            for i,value in enumerate(values):
                path=Path(value)
                resolved[role].append(unpack(path,Path(tmp)/f'{role}_{i}') if path.suffix.lower()=='.zip' else path)
        report=build(resolved['input'],resolved['history'],args.probe_frozen,args.probe_limit,read_json(Path(args.notes)) if args.notes else None)
        report['input_sources']=args.input
        if not report['campaigns'] and not report['auxiliary']:raise ValueError('No supported results found; inspect input paths and reporting coverage documentation')
        output=write_report(report,args.out)
        if args.figures:export_figures(report,args.out)
    print(f"Report: {output}\nCurrent executions: {report['totals']['executions']}; software errors: {report['totals']['errors']}. No physics executed.")
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as error:
        print(f'ERROR: {error}',file=sys.stderr);raise SystemExit(2)
