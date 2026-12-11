#!/usr/bin/env python3
"""Repeat-aware, frozen OMR / actual Nav2 / reduced literature mechanism benchmark.
Uses the corrected clearance code; no native paper replication claim.
"""
import argparse, copy, csv, fcntl, hashlib, itertools, json, os, random, shutil, subprocess, sys, time, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import benchmark as b
import literature_mechanisms as lm
from adapted_policies import PROFILES, METHODS, fit_model, basis, bin_ids
from run_study import read, write, require, csvout, sha, new_cases
from run_campaign import digest
from focused_study import locked, preflight
from report_campaign import folder
from benchmark_metrics import audit_pair, summary, compare_pairs
HERE=Path(__file__).resolve().parent
E=HERE/'protocols'
TRAIN_SEED=22081000
VALID_SEED=22181000
TEST_SEED=23081000
PROTOCOL='comprehensive_repeated_v1'
OLD_MODEL_SHA='0415f8cd65c61acbc6b536ae24abbae15118e60575464927cce0dd8d71e1f035'
ALL_NAMES=list(b.NATIVE)+list(b.BANK)+list(PROFILES)
N_FINAL=9
RETRY_MARKERS=('ROS bridge startup timed out','ROS bridge did not start','Nav2 launch failed','Nav2 process exited','Nav2 goal not accepted within','ROS2 bridge disconnected','Nav2 crashed during episode','ROS action infrastructure error','Probe bridge startup timed out','Probe goal/lifecycle startup failed')

def budget(worlds,repeats,train_worlds,validation_worlds):
    return dict(training=17*train_worlds,training_validation=17*validation_worlds,selection=34*len(ALL_NAMES),seen=85*repeats*N_FINAL,unseen=17*worlds*repeats*N_FINAL)

def hash32(s):return int(hashlib.sha256(s.encode()).hexdigest()[:8],16)

def repetitions(cases,n,cohort,used_seeds=None):
    """Same geometry/hidden mask for each repeat. Match seeds across methods and physical twins.
    Unique case id for each condition+repeat; independent sensor/rollout RNG seed per physical identity+repeat.
    """
    used=set() if used_seeds is None else used_seeds
    assignment={};out=[]
    for base in cases:
        for k in range(n):
            c=copy.deepcopy(base);key=(str(base['seed']),base['physical_sha256'],k)
            if key not in assignment:
                attempt=0
                while True:
                    s=hash32(f'{PROTOCOL}:{cohort}:{key}:{attempt}')
                    if s not in used:break
                    attempt+=1
                assignment[key]=s;used.add(s)
            c.update(base_case_id=base['id'],repeat=k,cohort=cohort,sensor_seed=assignment[key],id=hashlib.sha256(f'{PROTOCOL}:{cohort}:{base["id"]}:{k}'.encode()).hexdigest()[:16])
            if c.get('entry'):
                c['entry'].update(id=c['id'],sensor_seed=c['sensor_seed'],noise_repeat=k)
            out.append(c)
    require(len({c['id'] for c in out})==len(out),'Duplicate repeated case identities')
    return out

def validate_bank(cases,worlds,repeats):
    require(len(cases)==17*worlds*repeats,'Unbalanced bank length')
    require(len({c['id'] for c in cases})==len(cases),'Duplicate case IDs')
    labels={c['label'] for c in cases};require(len(labels)==17,'Expected 17 terrain conditions')
    seeds={c['seed'] for c in cases};require(len(seeds)==worlds,'Wrong number of world seeds')
    for s in seeds:
        require(Counter((c['label'],c['repeat']) for c in cases if c['seed']==s)==Counter((label,k) for label in labels for k in range(repeats)),f'Incomplete world block {s}')
    identities=defaultdict(set)
    for c in cases:identities[c['physical_sha256']].add(c['seed'])
    require(all(len(v)==1 for v in identities.values()),'Identical physical terrain under different world seeds')
    for key,group in itertools.groupby(sorted(cases,key=lambda c:c['base_case_id']),key=lambda c:c['base_case_id']):
        group=list(group);require(len(group)==repeats and len({c['sensor_seed'] for c in group})==repeats,'Repeated random seeds')
        require(len({(c['physical_sha256'],c['hidden_sha256'],c['seed'],c['label']) for c in group})==1,'Repeat geometry changed')

def exclude_prior(seen):
    x=read(E/'excluded_worlds.json');prior=read(E/'prior_worlds.json')
    seeds=set(x['seeds'])|set(prior['seeds']);hashes=set(x['physical_sha256'])|set(prior['physical_sha256'])
    for c in seen['development']+seen['calibration']+read(E/'pilot_training_design.json')['cases']+read(HERE/'reference_design.json')['cases']:
        seeds.add(c['seed']);hashes.add(c['physical_sha256'])
    # Reserve previous campaign ranges, including planned/possibly executed campaigns.
    for start,count in [(1981000,25),(3981000,25),(7081000,3),(8081000,5),(9081000,10),(18081000,100),(20081000,2),(21081000,100)]:seeds.update(range(start,start+count))
    return seeds,hashes

def fresh(r,seed,worlds,excluded_seeds,excluded_hashes):
    cases=new_cases(r,seed,worlds)
    require(not set(c['seed'] for c in cases)&excluded_seeds,'New world seed overlaps previous bank')
    require(not set(c['physical_sha256'] for c in cases)&excluded_hashes,'New terrain overlaps previous bank')
    excluded_seeds.update(c['seed'] for c in cases);excluded_hashes.update(c['physical_sha256'] for c in cases)
    return cases

def model_metrics(model,samples):
    x=np.array([s['x'] for s in samples],float);y=np.array([[s['traction'],s['yaw_gain'],s['roughness'],s['speed']] for s in samples],float)
    require(len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid validation samples')
    # Match fit_model's training prediction convention; only measured outcomes are targets.
    pred=np.clip(basis(x)@np.array(model['coeff']),0,2);rmse=np.sqrt(np.mean((pred-y)**2,axis=0));bins=np.clip((y[:,0]*10).astype(int),0,9)
    probs=np.array(model['dist'])[bin_ids(x)];one=np.eye(10)[bins];brier=float(np.mean(np.sum((probs-one)**2,axis=1)))
    # Equal range-normalized RMSE contribution plus half Brier (Brier range 0..2).
    score=float(np.mean(rmse/np.array([1.,1.2,1.,2.]))+.5*brier)
    return dict(samples=len(x),firm_samples=int((x[:,0]<.2).sum()),soft_samples=int((x[:,0]>=.5).sum()),traction_rmse=float(rmse[0]),yaw_gain_rmse=float(rmse[1]),roughness_rmse=float(rmse[2]),speed_rmse=float(rmse[3]),traction_brier=brier,model_score=score)

def disk_guard(root,min_gb):
    free=shutil.disk_usage(root).free/1024**3
    require(free>=min_gb,f'Only {free:.1f} GiB free; free disk space before resuming (minimum {min_gb} GiB). Completed records retained.')

def validated_task(out,d,m,i,n,invoke):
    """Cache only fully normalized outcomes; fail on any changed result/trace.
    Cached navigation failures remain scores, not opportunities to rerun.
    """
    f=folder(out,i,d['cases'][i],n);p=f/'validated_repeated_row.json'
    files=('result.json','trace.json','common_metrics.json')
    identity=dict(case_id=d['cases'][i]['id'],method=n,manifest_id=m['manifest_id'])
    if p.exists():
        z=read(p);require(z['identity']==identity,'Validated cache identity changed')
        require(all((f/k).is_file() and sha(f/k)==z['files'][k] for k in files),'Validated result or trace changed; do not silently rerun: '+str(f))
        require(z['row']==read(f/'common_metrics.json'),'Validated metrics changed')
        return z['row']
    q=invoke();require(q==read(f/'common_metrics.json'),'Normalization cache mismatch')
    write(p,dict(identity=identity,files={k:sha(f/k) for k in files},row=q))
    return q


def collect(root,r,env,cases,min_gb):
    d,m=lm.prepare(root,r,env,cases,['collector']);samples=[];rows=[];provenance=[]
    for i,c in enumerate(cases):
        disk_guard(root,min_gb);row=validated_task(root,d,m,i,'collector',lambda:lm.adapted_task(root,d,m,i,'collector'));f=folder(root,i,c,'collector')/'training_samples.json';q=read(f)
        samples.extend(q);rows.append(row);provenance.append(dict(case_id=c['id'],world=c['seed'],sensor_seed=c['sensor_seed'],samples=len(q),sha256=sha(f)))
        print(f'{root.name} {i+1}/{len(cases)} samples={len(q)} cumulative={len(samples)}',flush=True)
    csvout(root/'collection_metrics.csv',rows);write(root/'sample_provenance.json',provenance)
    return samples,provenance,m['manifest_id']

def select_model(root,r,env,train,val,min_gb):
    old=E/'pilot_model.json';require(sha(old)==OLD_MODEL_SHA,'Original trained-model identity changed')
    tr,pr,manifest=collect(root/'training',r,env,train,min_gb);va,vr,valmanifest=collect(root/'training_validation',r,env,val,min_gb)
    new=fit_model(tr);new.update(provenance=pr,training_manifest=manifest)
    require(new['firm_samples']>=20 and new['soft_samples']>=20,'New learning bank lacks required firm/soft experience')
    require(sum(s['x'][0]>=.5 for s in va)>=20 and sum(s['x'][0]<.2 for s in va)>=20,'Independent learning-validation bank lacks firm/soft experience')
    locked(root/'expanded_model.json',new)
    oldm=read(old);scores=[]
    for name,model in [('archived',oldm),('expanded',new)]:
        allscore=model_metrics(model,va);scores.append(dict(model=name,training_samples=model['n'],populated_bins=sum(float(x)>0 for x in model['counts']),**allscore))
    csvout(root/'learning_validation.csv',scores)
    choice=min(scores,key=lambda q:(q['model_score'],q['model']))['model'];chosen=new if choice=='expanded' else oldm
    locked(root/'frozen_model.json',chosen)
    locked(root/'model_selection.json',dict(chosen=choice,rule='min(mean range-normalized RMSE + .5 categorical traction Brier) on separate measured collector validation worlds',validation_manifest=valmanifest,validation_sample_provenance=vr,archived_sha256=sha(old),expanded_sha256=sha(root/'expanded_model.json'),frozen_sha256=sha(root/'frozen_model.json'),scores=scores))
    return root/'frozen_model.json'

def backup_attempt(f,attempt):
    dest=f/f'infrastructure_attempt_{attempt:02d}';dest.mkdir(exist_ok=False)
    for name in ('worker.log','bridge.log','nav2.log','probe.log','result.json','trace.json'):
        p=f/name
        if p.exists():shutil.copy2(p,dest/name)
    return dest

def probe_all(root,dev,domain):
    for n in b.BANK:
        f=root/'positive_controls'/n;f.mkdir(parents=True,exist_ok=True);cfg=dev/'profiles'/f'{n}.yaml';marker=f/'costmap_probe.json';identity=f/'probe_identity.json'
        expected=dict(params_sha256=sha(cfg),source_sha256=sha(HERE/'nav2/costmap_check.py'))
        locked(identity,expected)
        if marker.exists() and read(marker).get('passed'):continue
        for attempt in range(2):
            log=f/'probe.log'
            with log.open('w') as w:
                try:
                    subprocess.run([sys.executable,str(HERE/'nav2/costmap_check.py'),'--params',str(cfg),'--out',str(f),'--domain',str(domain+attempt)],stdout=w,stderr=subprocess.STDOUT,check=True,timeout=240)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    t=log.read_text(errors='replace');print(t[-4000:],flush=True)
                    # Never retry a measured transfer failure; only a missing startup result.
                    if attempt or marker.exists() or not (isinstance(exc,subprocess.TimeoutExpired) or any(x in t for x in RETRY_MARKERS)):raise
                    a=1
                    while (f/f'infrastructure_attempt_{a:02d}').exists():a+=1
                    backup_attempt(f,a);time.sleep(3);continue
            require(marker.exists() and read(marker).get('passed'),'Costmap positive control failed')
            print(f'{n}: both internal costmaps passed graded/lethal/update control',flush=True);break

def task(out,d,m,i,n,domain,model):
    if n in PROFILES:return lm.adapted_task(out,d,m,i,n,model)
    if n in b.NATIVE:return b.task(out,d,m,i,n,domain)
    f=folder(out,i,d['cases'][i],n)
    for attempt in range(2):
        try:return b.task(out,d,m,i,n,domain+attempt)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            # Retry infrastructure-only failures, never a completed navigation outcome.
            if attempt or ((f/'result.json').exists() and (f/'trace.json').exists()):raise
            text=(f/'worker.log').read_text(errors='replace') if (f/'worker.log').exists() else ''
            if not (isinstance(exc,subprocess.TimeoutExpired) or any(x in text for x in RETRY_MARKERS)):raise
            a=1
            while (f/f'infrastructure_attempt_{a:02d}').exists():a+=1
            backup_attempt(f,a);print(f'Infrastructure-only retry {i:04} {n}: archived attempt {a}',flush=True);time.sleep(3)
    raise RuntimeError('Unreachable retry state')

def diagnostic_fields(out,d,i,n,row):
    """Passive evaluator-only first-critical and terminal context; no change to policy."""
    f=folder(out,i,d['cases'][i],n);first=row.get('first_critical')
    q=dict(first_critical_t=first['t'] if first else None,first_critical_type=('+'.join(k for k,v in [('rock',first['rock']),('severe_soft',float(first['soft_gt'])>.85),('steep_slope',float(first['slope_gt'])>32)] if v) if first else ''),first_critical_x=first['x'] if first else None,first_critical_y=first['y'] if first else None,first_critical_observed_clearance_m=None,first_critical_speed_ratio=None,terminal_measured_speed=None,terminal_command_v=None,terminal_mobility_state=None)
    if not row['safe']:
        p=f/'benchmark_failure_context.json'
        if p.exists():
            data=read(p);require(data['case_id']==row['case_id'] and data['method']==n,'Failure context identity changed');return data['fields']
        ds=read(f/'trace.json')['log']['diagnostics'];last=ds[-1]
        q.update(terminal_measured_speed=last['proprio']['v'],terminal_command_v=last['final_command'][0],terminal_mobility_state=(last.get('mobility') or {}).get('state'))
        context=[]
        if first:
            tick=min(ds,key=lambda x:abs(float(x['post_t'])-float(first['t'])))
            q['first_critical_observed_clearance_m']=tick.get('policy_detail',{}).get('observed_clearance_pre_m')
            cmd=float(tick['final_command'][0]);q['first_critical_speed_ratio']=float(tick['proprio']['v'])/cmd if cmd>.1 else None
            context=[x for x in ds if abs(float(x['post_t'])-float(first['t']))<=1.5]
        write(p,dict(case_id=row['case_id'],method=n,fields=q,first_critical=first,first_critical_context=context,terminal_context=ds[-20:],note='Offline evaluator truth. Missing observed clearance is not treated as zero.'))
    return q


def ordered(names,c):
    # Predetermined counterbalanced pseudo-random order, independent of mission outcome.
    result=list(names);random.Random(hash32(PROTOCOL+':order:'+c['id'])).shuffle(result);return result

def bank(out,d,m,indices,domain,model,min_gb):
    rows=[];names=m['methods'];total=len(indices)*len(names);started=time.monotonic()
    for i in indices:
        c=d['cases'][i];rr={}
        for n in ordered(names,c):
            disk_guard(out,min_gb);row=validated_task(out,d,m,i,n,lambda:task(out,d,m,i,n,domain,model))
            row={**row,**{k:c[k] for k in ('base_case_id','repeat','cohort','recipe')},'seen_origin':c.get('seen_origin','not_seen'),'visibility':('hidden' if c['label'].endswith(':hidden') or c['label'] in ('ladder:mild_hidden','ladder:severe_hidden','stress:severe_hidden') else 'visible' if c['label'].endswith(':visible') or c['label']=='ladder:severe_visible' else 'recipe_defined')}
            row.update(diagnostic_fields(out,d,i,n,row))
            require(n not in rr and row['case_id']==c['id'],'Result identity discrepancy');rr[n]=row
            print(f'{out.name} [{len(rows)+len(rr)}/{total}] {i:04} world={c["seed"]} repeat={c["repeat"]} {n} safe={row["safe"]} reason={row["terminal_mechanism"]}',flush=True)
        ref=rr['omr_b']
        for n in names:
            if n=='omr_b':continue
            q=audit_pair(ref,rr[n])
            if not all(v for k,v in q.items() if k not in ('case_id','reference','candidate')):
                write(out/'fairness_failure.json',q);raise RuntimeError(f'Fairness contract violated: {q}')
        rows.extend(rr[n] for n in names)
        write(out/'progress.json',dict(completed=len(rows),expected=total,last_case=c['id'],wall_s_this_invocation=time.monotonic()-started))
    require(len(rows)==total and len({(q['case_id'],q['method']) for q in rows})==total,'Incomplete or duplicate bank')
    scores=b.report(out,rows,names,total)
    extended_reports(out,rows,names)
    return scores

def cluster_interval(vals,alpha=.05,draws=30000):
    x=np.asarray(vals,float)
    if len(x)<2:return None,None
    rng=np.random.default_rng(77031);means=[]
    for i in range(0,draws,1000):
        ids=rng.integers(len(x),size=(min(1000,draws-i),len(x)));means.extend(x[ids].mean(axis=1))
    return tuple(float(z) for z in np.quantile(means,[alpha/2,1-alpha/2]))

def primary_contrasts(rows,names):
    by=defaultdict(dict)
    for x in rows:by[x['method']][x['case_id']]=x
    result=[];metrics=[('safe',100.,'pp'),('unsafe',100.,'pp'),('capped_time_s',1.,'s')];family_count=(len(names)-1)*len(metrics)
    for n in names:
        if n=='omr_b':continue
        ref=by['omr_b'];other=by[n];require(ref.keys()==other.keys(),'Unmatched primary contrast')
        for metric,scale,unit in metrics:
            blocks=defaultdict(list)
            for k,x in ref.items():blocks[x['seed']].append(scale*(float(other[k][metric])-float(x[metric])))
            vals=[float(np.mean(v)) for v in blocks.values()];lo,hi=cluster_interval(vals);alo,ahi=cluster_interval(vals,.05/family_count)
            result.append(dict(reference='omr_b',candidate=n,metric=metric,unit=unit,world_blocks=len(vals),paired_missions=len(ref),candidate_minus_omr=float(np.mean(vals)),ci95_low=lo,ci95_high=hi,bonferroni_familywise_low=alo,bonferroni_familywise_high=ahi,comparison_family_size=family_count))
    return result

def extended_reports(out,rows,names):
    grouped=defaultdict(list);world=defaultdict(list);rep=defaultdict(list);layout=defaultdict(list)
    for q in rows:
        grouped[q['method']].append(q);world[q['method'],q['seed']].append(q);rep[q['method'],q['repeat']].append(q);layout[q['method'],q['base_case_id']].append(q)
    csvout(out/'by_world.csv',[dict(method=n,world_seed=s,**summary(g)) for (n,s),g in sorted(world.items())])
    csvout(out/'by_repeat.csv',[dict(method=n,repeat=k,**summary(g)) for (n,k),g in sorted(rep.items())])
    for field in ('recipe','visibility','seen_origin'):
        gg=defaultdict(list)
        for q in rows:gg[q['method'],q.get(field,'not_recorded')].append(q)
        csvout(out/f'by_{field}.csv',[dict(method=n,group=k,**summary(g)) for (n,k),g in sorted(gg.items())])
    perlayout=[]
    for (n,l),g in sorted(layout.items()):
        perlayout.append(dict(method=n,base_case_id=l,seed=g[0]['seed'],condition=g[0]['condition'],repetitions=len(g),safe_repetitions=sum(q['safe'] for q in g),unsafe_repetitions=sum(q['unsafe'] for q in g),all_safe=all(q['safe'] for q in g),any_unsafe=any(q['unsafe'] for q in g),mixed_success=len({q['safe'] for q in g})>1,mean_capped_time_s=float(np.mean([q['capped_time_s'] for q in g])),sd_capped_time_s=float(np.std([q['capped_time_s'] for q in g]))))
    csvout(out/'layout_reliability.csv',perlayout)
    robust=[]
    for n in names:
        g=[q for q in perlayout if q['method']==n];robust.append(dict(method=n,layouts=len(g),all_repeats_safe=sum(q['all_safe'] for q in g),any_unsafe_layouts=sum(q['any_unsafe'] for q in g),mixed_success_layouts=sum(q['mixed_success'] for q in g),mean_within_layout_time_sd_s=float(np.mean([q['sd_capped_time_s'] for q in g]))))
    csvout(out/'repeat_robustness.csv',robust)
    condition=[]
    for n in names:
        if n=='omr_b':continue
        for label in sorted({q['condition'] for q in rows}):
            a=[q for q in grouped['omr_b'] if q['condition']==label];bq=[q for q in grouped[n] if q['condition']==label]
            condition.append(dict(condition=label,**compare_pairs(a,bq)))
    csvout(out/'paired_by_condition.csv',condition)
    # Per-mission matched outcomes and exposure mechanisms, without conflating a terminal label with cause.
    by={(q['case_id'],q['method']):q for q in rows};matched=[]
    for x in grouped['omr_b']:
        for n in names:
            if n=='omr_b':continue
            y=by[x['case_id'],n];matched.append(dict(case_id=x['case_id'],base_case_id=x['base_case_id'],world=x['seed'],condition=x['condition'],repeat=x['repeat'],candidate=n,omr_safe=x['safe'],candidate_safe=y['safe'],omr_unsafe=x['unsafe'],candidate_unsafe=y['unsafe'],omr_terminal=x['terminal_mechanism'],candidate_terminal=y['terminal_mechanism'],omr_first_critical_type=x.get('first_critical_type'),candidate_first_critical_type=y.get('first_critical_type'),candidate_minus_omr_capped_time_s=y['capped_time_s']-x['capped_time_s'],candidate_minus_omr_work_j=y['work_j']-x['work_j'],candidate_minus_omr_violations=y['violations']-x['violations']))
    csvout(out/'paired_missions.csv',matched)
    failure=Counter((q['method'],q['condition'],q['terminal_mechanism']) for q in rows if not q['safe'])
    csvout(out/'failure_by_condition.csv',[dict(method=n,condition=c,terminal_mechanism=r,count=v) for (n,c,r),v in sorted(failure.items())])
    csvout(out/'critical_types.csv',[dict(method=n,unsafe_missions=sum(q['unsafe'] for q in g),rock_missions=sum(q['rock_contact_s']>0 for q in g),rock_contact_s=sum(q['rock_contact_s'] for q in g),severe_soft_missions=sum(q['soft_above_085_s']>0 for q in g),severe_soft_s=sum(q['soft_above_085_s'] for q in g),steep_slope_missions=sum(q['slope_above_32_s']>0 for q in g),steep_slope_s=sum(q['slope_above_32_s'] for q in g)) for n,g in grouped.items()])
    csvout(out/'primary_contrasts.csv',primary_contrasts(rows,names))
    ranks=sorted([dict(method=n,**summary(g)) for n,g in grouped.items()],key=rank_key)
    csvout(out/'ranking.csv',[dict(rank=i+1,**q) for i,q in enumerate(ranks)])
    # Repeated trials are nested in physical seed blocks, not independent terrain samples.
    lines=['# Repeat-aware benchmark report','',f'Completed episodes: {len(rows)}; world blocks: {len({q["seed"] for q in rows})}; conditions: {len({q["condition"] for q in rows})}.','', '| Method | Safe goals | Unsafe missions | Critical ticks | Capped time (s) | Work/safe goal (kJ) | 90%/zero qualified |','|---|---:|---:|---:|---:|---:|---|']
    for q in ranks:
        w=q['work_per_safe_goal_j'];lines.append(f'| {q["method"]} | {q["safe"]}/{q["n"]} | {q["unsafe_missions"]} | {q["critical_violation_ticks"]} | {q["capped_time_s"]:.2f} | {w/1000:.3f} | {q["qualified_90_zero"]} |' if w is not None else f'| {q["method"]} | 0/{q["n"]} | {q["unsafe_missions"]} | {q["critical_violation_ticks"]} | {q["capped_time_s"]:.2f} | undefined | False |')
    lines+=['','Ranking: qualified first; then prior balanced loss; not an objective universal ranking. Raw outcomes and alternate safety weights are in summary.csv.','World-block bootstrap intervals resample seed blocks including all conditions and sensor repeats. primary_contrasts.csv also reports Bonferroni-adjusted percentile intervals across the three primary outcomes and all OMR contrasts within this stage. Small seen/development cohorts have poor inferential precision.','All scores use common external evaluator. Critical exposure counts are center-cell samples, not a swept-footprint collision ground truth. Adapted policies are reduced paper-inspired mechanisms.']
    (out/'repeat_report.md').write_text('\n'.join(lines)+'\n')

def rank_key(q):
    return (not q['qualified_90_zero'],float('inf') if q['balanced_loss'] is None else q['balanced_loss'],q['unsafe_missions'],-q['safe'],q['method'])

def choose(scores):
    groups=[[n for n,p in b.BANK.items() if p['frontend']==f] for f in ('independent','shared')]+[[n for n,p in PROFILES.items() if p['method']==m] for m in METHODS]
    return [min(g,key=lambda n:rank_key(dict(method=n,**{k:v for k,v in scores[n].items() if k!='method'}))) for g in groups]

def package(root,target):
    target=Path(target).resolve();target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p not in (target,tmp) and 'cases' not in p.relative_to(root).parts and p.suffix in ('.csv','.json','.yaml','.md','.log'):
                z.write(p,p.relative_to(root))
        # Bounded representative failures: one per (method, terminal reason) per scored stage.
        for stage in ('selection','seen','unseen'):
            out=root/stage;dpath=out/'design.json';fpath=out/'comparison.csv'
            if not(dpath.exists() and fpath.exists()):continue
            d=read(dpath);chosen=set()
            with fpath.open() as f:
                for q in csv.DictReader(f):
                    if q['safe']=='True':continue
                    key=(q['method'],q['terminal_mechanism'])
                    if key in chosen:continue
                    chosen.add(key);ep=folder(out,int(q['case']),d['cases'][int(q['case'])],q['method'])
                    for name in ('common_metrics.json','failure_context.json','benchmark_failure_context.json','explanation.md','first_critical.json','actions.csv','recovery_events.csv','decision_candidates.csv','guard_ticks.csv','worker.log','nav2.log','bridge.log'):
                        p=ep/name
                        if p.exists():z.write(p,p.relative_to(root))
        z.write(HERE/'README_COMPREHENSIVE.md','protocol/README_COMPREHENSIVE.md')
        z.write(HERE/'README_MECHANISMS.md','protocol/README_MECHANISMS_original_fidelity.md')
    tmp.replace(target);print('Packed',target,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['plan','doctor','pilot','full','pack'],default='full');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--worlds',type=int,default=25);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--train-worlds',type=int,default=6);ap.add_argument('--validation-worlds',type=int,default=2);ap.add_argument('--domain',type=int,default=80);ap.add_argument('--min-free-gb',type=float,default=5);ap.add_argument('--zip');a=ap.parse_args()
    root=a.out.expanduser().resolve()
    require(1<=a.worlds<=100 and 1<=a.repeats<=10 and 1<=a.train_worlds<=50 and 1<=a.validation_worlds<=20,'Invalid bank size')
    require(0<=a.domain<=100 and a.min_free_gb>=1,'Use ROS domain 0..100 and at least 1 GiB disk reserve')
    counts=budget(a.worlds,a.repeats,a.train_worlds,a.validation_worlds);counts['total']=sum(counts.values());print(json.dumps(counts,indent=2),flush=True)
    if a.stage=='plan':return
    root.mkdir(parents=True,exist_ok=True)
    with (root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=='pack':require(a.zip,'--zip required');package(root,a.zip);return
        r,env=b.doctor(root)
        # Preserve exact vehicle/runtime from the already validated corrected pilot.
        pilot=read(E/'pilot_environment.json')
        for key in ('runtime','assets','ros_packages','base_yaml'):require(env[key]==pilot[key],f'Pilot environment changed: {key}')
        plan=dict(protocol=PROTOCOL,worlds=a.worlds,repeats=a.repeats,training_worlds=a.train_worlds,validation_worlds=a.validation_worlds,train_seed0=TRAIN_SEED,validation_seed0=VALID_SEED,test_seed0=TEST_SEED,budget=counts,environment_sha=digest(env),methods=ALL_NAMES,selection='qualification first, then prior balanced loss; no retuning OMR or final test selection')
        locked(root/'protocol.json',plan)
        if a.stage=='doctor':print('Environment and frozen protocol verified. Live ROS/physics checks remain.');return
        disk_guard(root,a.min_free_gb);seen=read(E/'seen_cases.json');oldseeds,oldhashes=exclude_prior(seen)
        trainbase=fresh(r,TRAIN_SEED,a.train_worlds,oldseeds,oldhashes);valbase=fresh(r,VALID_SEED,a.validation_worlds,oldseeds,oldhashes)
        used={c['sensor_seed'] for c in seen['development']+seen['calibration']};train=repetitions(trainbase,1,'training',used);val=repetitions(valbase,1,'training_validation',used)
        validate_bank(train,a.train_worlds,1);validate_bank(val,a.validation_worlds,1)
        model=select_model(root,r,env,train,val,a.min_free_gb)
        selection=repetitions(seen['development'],1,'selection',used);validate_bank(selection,2,1)
        out=root/'selection';d,m=lm.prepare(out,r,env,selection,ALL_NAMES,model);preflight(out,d,m,600);probe_all(root,out,a.domain)
        inds=[next(i for i,c in enumerate(selection) if c['label']==label) for label in ('nominal:visible','large_patch:visible')]
        marker=root/'pilot_pass.json'
        if not marker.exists():
            bank(out,d,m,inds,a.domain,model,a.min_free_gb)
            locked(marker,dict(passed=True,manifest=m['manifest_id'],cases=inds,meaning='Integration and common evaluator passed. Navigation failures retained.'))
        require(read(marker)['manifest']==m['manifest_id'],'Pilot manifest changed')
        if a.stage=='pilot':
            if a.zip:package(root,a.zip)
            return
        scores=bank(out,d,m,list(range(len(selection))),a.domain,model,a.min_free_gb);selected=choose(scores);names=list(b.NATIVE)+selected
        require(len(names)==N_FINAL and len(set(names))==N_FINAL,'Wrong number of frozen competitors')
        locked(root/'frozen_methods.json',dict(chosen=names,selection_manifest=m['manifest_id'],selection_summary_sha256=sha(out/'summary.csv'),model_sha256=sha(model),rule=plan['selection'],profiles={n:(b.NATIVE[n] if n in b.NATIVE else b.BANK[n] if n in b.BANK else PROFILES[n]) for n in names}))
        seen_cases=repetitions([{**c,'seen_origin':k} for k in ('development','calibration') for c in seen[k]],a.repeats,'seen',used);validate_bank(seen_cases,5,a.repeats)
        out=root/'seen';d,m=lm.prepare(out,r,env,seen_cases,names,model);bank(out,d,m,list(range(len(seen_cases))),a.domain,model,a.min_free_gb)
        # Generate untouched test layouts only AFTER all method and model selection is frozen.
        testbase=fresh(r,TEST_SEED,a.worlds,oldseeds,oldhashes);test=repetitions(testbase,a.repeats,'unseen',used);validate_bank(test,a.worlds,a.repeats)
        locked(root/'split_audit.json',dict(seen_worlds=sorted({c['seed'] for c in seen_cases}),training_worlds=sorted({c['seed'] for c in train}),validation_worlds=sorted({c['seed'] for c in val}),unseen_worlds=sorted({c['seed'] for c in test}),unseen_vs_seen_training_hash_disjoint=not bool({c['physical_sha256'] for c in test}&{c['physical_sha256'] for c in train+val+seen_cases+selection}),sensor_seed_disjoint_between_cohorts=True,repeat_policy='same physical terrain and hidden mask; different seeded sensor noise and adapted policy sampling; physical visible/hidden twins share paired seeds'))
        out=root/'unseen';d,m=lm.prepare(out,r,env,test,names,model);bank(out,d,m,list(range(len(test))),a.domain,model,a.min_free_gb)
        write(root/'status.json',dict(complete=True,episodes=counts['total'],scored_seen=counts['seen'],scored_unseen=counts['unseen'],frozen_methods=names,protocol=PROTOCOL))
        if a.zip:package(root,a.zip)
if __name__=='__main__':main()
