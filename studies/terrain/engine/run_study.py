#!/usr/bin/env python3
"""Matched, resumable OMR-only development and frozen validation experiment."""
import argparse, concurrent.futures as cf, csv, hashlib, json, os, pathlib, statistics as st, subprocess, sys, time, math
from collections import defaultdict
from selective import PROFILES
from crossings import crossing_metrics, MILD
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'reference_runner'))
import fresh_pp_hybrid as refcode
P=pathlib.Path
BASE=P.home()/'omr_pair_compare/results/fresh_hybrid_20261121_230303/design.json'
PILOT_LABELS={'nominal:visible','stress:mild_shortcut','stress:heterogeneous','ladder:mild_narrow','ladder:mild_wide','ladder:mild_hidden','ladder:severe_visible','ladder:severe_hidden'}
PILOT_PROFILES=list(PROFILES)
STAGES={'pilot':(5081000,2),'screen':(7081000,3),'validate':(8081000,5),'final':(9081000,10)}
BENIGN={'nominal:visible','stress:firm_crest','stress:mild_shortcut','ladder:mild_narrow','ladder:mild_wide','ladder:mild_hidden'}

def read(p):return json.loads(P(p).read_text())
def write(p,v):
 p=P(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def require(cond,msg):
 if not cond:raise RuntimeError(msg)
def csvout(p,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r));tmp=P(p).with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def validate_reference(r):
 require(r['id']==refcode.stable({k:v for k,v in r.items() if k!='id'})[:20],'Reference design digest mismatch')
 for k,rel in r['source_files'].items():
  root=P(r['old_root']) if k.startswith('old:') else P(r['new_root']) if k.startswith('new:') else HERE/'reference_runner'
  require((root/rel).is_file() and sha(root/rel)==r['source_hashes'][k],f'Frozen source differs: {root/rel}')
 require(P(r['python']).is_file(),'Shared Python environment not found')

def new_cases(r,seed,n):
 c=refcode.make_cases(P(r['new_root']),P(r['python']),seed,n)
 code='import sys,json;sys.path.insert(0,sys.argv[1]);from ladder import cases;print("CASES_JSON:"+json.dumps(cases(int(sys.argv[2]),int(sys.argv[3]))))'
 run=subprocess.run([r['python'],'-c',code,str(HERE),str(seed),str(n)],cwd=r['new_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
 lines=[x[11:] for x in run.stdout.splitlines() if x.startswith('CASES_JSON:')];require(len(lines)==1,'Missing ladder design');c+=json.loads(lines[0]);require(len(c)==17*n and len({x['id'] for x in c})==len(c),'Unexpected case bank');return c

def geometry_reference(terrain):
 # Offline idealized grid reference, never called from the policy process.
 import numpy as np
 from scipy.ndimage import distance_transform_edt
 from skimage.graph import MCP_Geometric
 res=float(terrain['res']);haz=np.asarray(terrain['hazard'],bool);n=haz.shape[0];half=(n-1)*res/2
 coords=np.arange(n)*res-half;X,Y=np.meshgrid(coords,coords)
 sx,sy=terrain['start'][:2];gx,gy=terrain['goal'][:2]
 straight=max(0.,math.hypot(gx-sx,gy-sy)-1.5)
 blocked=(distance_transform_edt(~haz)*res<=1.) if haz.any() else np.zeros_like(haz)
 start=(int(np.clip(round((sy+half)/res),0,n-1)),int(np.clip(round((sx+half)/res),0,n-1)))
 goals=[tuple(map(int,v)) for v in np.argwhere(((X-gx)**2+(Y-gy)**2<=1.5**2)&~blocked)]
 if blocked[start] or not goals:return straight,None
 cost=np.where(blocked,np.inf,1.);mcp=MCP_Geometric(cost,fully_connected=True,sampling=(res,res))
 distances,_=mcp.find_costs([start],goals,find_all_ends=False)
 d=min(float(distances[g]) for g in goals)
 return straight,d if math.isfinite(d) else None


def row_from(z,tr,i,c,name):
 r=z['result']; l=tr['log']; d=l['diagnostics']; events=r.get('events',[]); ticks=tr['audit']['gate_ticks']
 # Evaluator-only annotations: moderate/critical exposure is never a policy input.
 mild_dist=0.;soft=l['soft_gt'];xx=l['x'];yy=l['y']
 for k in range(1,len(xx)):
  if .15<=soft[k]<=.5:mild_dist+=math.hypot(xx[k]-xx[k-1],yy[k]-yy[k-1])
 acts=r.get('activity',{});dec=[q for q in d if q.get('decision')];straight,ref=geometry_reference(tr['terrain']);dist=float(r['distance'])
 return dict(**crossing_metrics(tr,c['label'],bool(z['safe'])),guard_deferred_ticks=sum(q.get('deferred',False) for q in ticks),guard_native_due_ticks=sum(q.get('native_due',False) for q in ticks),case=i,case_id=c['id'],condition=c['label'],seed=c['seed'],profile=name,safe=bool(z['safe']),success=bool(r['success']),failure=r.get('failure') or '',time_s=float(r['time']),distance_m=float(r['distance']),hazard_s=float(r['hazard_time']),violations=int(r['violations']),work_j=float(r['energy']['positive_work_j']),replans=int(r['n_replans']),strategic_reverts=int(r['n_reverts']),retreats=int(r['n_mobility_returns']),retreats_completed=int(r['n_mobility_returns_completed']),continue_decisions=int(acts.get('continue_decisions',0)),revise_decisions=int(acts.get('revise_decisions',0)),hold_decisions=int(acts.get('hold_decisions',0)),gate_trial_ticks=sum(q['mode']=='trial' for q in ticks),gate_stable_ticks=sum(q['mode']=='stable' for q in ticks),propagation_suppressed=len(tr['audit']['propagation_suppressed']),mild_distance_m=mild_dist,recorded_decisions=len(dec),margin_events=len(tr['audit'].get('margin_events',[])),straight_lower_bound_m=straight,offline_hazard_avoiding_grid_m=ref,distance_over_straight=dist/straight if z['safe'] and straight>0 else None,distance_over_grid_reference=dist/ref if z['safe'] and ref is not None and ref>0 else None)

def summarize(rows,cases,names,horizon,complete):
 by={(r['case'],r['profile']):r for r in rows};groups=[];comparisons=[]
 for name in names:
  for label in ['overall']+sorted({c['label'] for c in cases}):
   rr=[r for r in rows if r['profile']==name and (label=='overall' or r['condition']==label)]
   if rr:groups.append(dict(profile=name,condition=label,n=len(rr),safe=sum(r['safe'] for r in rr),safe_rate=st.mean(r['safe'] for r in rr),violation_missions=sum(r['violations']>0 for r in rr),violations=sum(r['violations'] for r in rr),mean_hazard_s=st.mean(r['hazard_s'] for r in rr),mean_capped_time_s=st.mean(r['time_s'] if r['safe'] else horizon for r in rr),mean_distance_m=st.mean(r['distance_m'] for r in rr),mean_work_j=st.mean(r['work_j'] for r in rr),retreats=sum(r['retreats'] for r in rr),continue_decisions=sum(r['continue_decisions'] for r in rr),mean_mild_distance_m=st.mean(r['mild_distance_m'] for r in rr),mean_safe_distance_over_grid_reference=st.mean([r['distance_over_grid_reference'] for r in rr if r['distance_over_grid_reference'] is not None]) if any(r['distance_over_grid_reference'] is not None for r in rr) else None))
  if groups:
   for g in groups:
    if g['profile']!=name:continue
    subset=[r for r in rows if r['profile']==name and (g['condition']=='overall' or r['condition']==g['condition'])]
    m=[r for r in subset if r['mild_target']]
    g.update(mild_n=len(m),mild_entered=sum(r['mild_entered'] for r in m),mild_complete_crossings=sum(r['mild_complete_crossing'] for r in m),mild_safe_crossings_no_reverse=sum(r['mild_safe_crossing_no_reverse'] for r in m),mild_safe_crossings_no_mission_reverse=sum(r['mild_safe_crossing_no_mission_reverse'] for r in m),mild_safe_crossings_no_mission_return=sum(r['mild_safe_crossing_no_mission_return'] for r in m),guard_deferred_ticks=sum(r['guard_deferred_ticks'] for r in subset))
  if name=='compact':continue
  pairs=[(by[i,'compact'],by[i,name]) for i in range(len(cases)) if (i,'compact') in by and (i,name) in by]
  if not pairs:continue
  safe=[(b,z) for b,z in pairs if b['safe'] and z['safe']];benign=[(b,z) for b,z in safe if b['condition'] in BENIGN];danger=[(b,z) for b,z in pairs if b['condition'] not in BENIGN]
  def delta(q,k):return st.mean(z[k]-b[k] for b,z in q) if q else None
  new_viol=sum(z['violations']>b['violations'] for b,z in pairs);lost_danger=sum(b['safe'] and not z['safe'] for b,z in danger);lost_benign=sum(b['safe'] and not z['safe'] for b,z in pairs if b['condition'] in BENIGN)
  won=sum(z['safe'] and not b['safe'] for b,z in pairs);lost=lost_danger+lost_benign
  # Strict safety screen: no new/increased violation counts, no safe completion losses,
  # and no increase in aggregate hazard exposure (small numerical tolerance).
  hazard_delta=delta(pairs,'hazard_s');eligible=complete and len(pairs)==len(cases) and new_viol==0 and lost==0 and hazard_delta<=.05
  rates=[st.mean(z['safe'] for b,z in pairs if z['condition']==label) for label in sorted({z['condition'] for b,z in pairs})]
  comparisons.append(dict(profile=name,n=len(pairs),eligible=eligible,wins=won,losses=lost,danger_losses=lost_danger,benign_losses=lost_benign,new_or_increased_violation_cases=new_viol,mean_hazard_delta_s=hazard_delta,worst_condition_safe_rate=min(rates),safe_rate=st.mean(z['safe'] for b,z in pairs),joint_safe=len(safe),benign_joint_safe=len(benign),benign_time_delta_s=delta(benign,'time_s'),benign_distance_delta_m=delta(benign,'distance_m'),benign_mild_crossing_delta_m=delta(benign,'mild_distance_m'),joint_time_delta_s=delta(safe,'time_s'),joint_distance_delta_m=delta(safe,'distance_m'),joint_work_delta_j=delta(safe,'work_j'),retreat_delta=sum(z['retreats']-b['retreats'] for b,z in pairs),continue_delta=sum(z['continue_decisions']-b['continue_decisions'] for b,z in pairs)))
 for q in comparisons:
  pairs=[(by[i,'compact'],by[i,q['profile']]) for i in range(len(cases)) if (i,'compact') in by and (i,q['profile']) in by and by[i,'compact']['mild_target']]
  key='mild_safe_crossing_no_mission_return'
  q.update(mild_n=len(pairs),compact_crossing_no_return=sum(b[key] for b,z in pairs),candidate_crossing_no_return=sum(z[key] for b,z in pairs),crossing_wins=sum(z[key] and not b[key] for b,z in pairs),crossing_losses=sum(b[key] and not z[key] for b,z in pairs),crossing_episode_delta=sum(int(z['mild_safe_crossing_no_reverse'])-int(b['mild_safe_crossing_no_reverse']) for b,z in pairs),guard_deferred_ticks=sum(r['guard_deferred_ticks'] for r in rows if r['profile']==q['profile']))
  q['eligible']=bool(q['eligible'] and q['crossing_losses']==0 and q['crossing_wins']>0 and q['guard_deferred_ticks']>0)
 return groups,comparisons

def rank(comps):
 # Compare only complete, safety-qualified candidates. No fallback to unsafe winner.
 eligible=[q for q in comps if q['eligible']]
 def value(q,k):return q[k] if q[k] is not None else float('inf')
 if not eligible:return None
 winner=min(eligible,key=lambda q:(-q['worst_condition_safe_rate'],-q['safe_rate'],-q['crossing_wins'],value(q,'benign_time_delta_s'),value(q,'joint_distance_delta_m'),value(q,'joint_work_delta_j'),q['profile']))
 # No reason to adopt an equally safe but no more effective candidate.
 if winner['crossing_wins']==0:return None
 return winner['profile']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reference',type=P,default=BASE);ap.add_argument('--out',type=P,required=True);ap.add_argument('--stage',choices=STAGES,default='pilot');ap.add_argument('--worlds',type=int);ap.add_argument('--seed0',type=int);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--selection',type=P);ap.add_argument('--video',action='store_true');ap.add_argument('--video-limit',type=int,default=6);a=ap.parse_args()
 out=a.out.expanduser().resolve();r=read(a.reference);validate_reference(r)
 require(a.jobs>=1 and a.jobs<=12,'jobs must be 1..12');seed,n=STAGES[a.stage];seed=a.seed0 if a.seed0 is not None else seed;n=a.worlds if a.worlds is not None else n;require(n>=1,'worlds must be positive')
 for root in (P(r['old_root']),P(r['new_root']),a.reference.resolve().parent,HERE):
  require(out!=root and root not in out.parents and out not in root.parents,'Output must be separate from source and reference folders')
 cases=new_cases(r,seed,n);names=list(PROFILES);source_selection=None
 if a.stage=='pilot':cases=[c for c in cases if c['label'] in PILOT_LABELS];names=PILOT_PROFILES
 if a.stage in ('validate','final'):
  require(a.selection is not None,'Supply prior stage selection.json');source_selection=read(a.selection)
  require(source_selection['complete'] and source_selection['selected'] in PROFILES and source_selection['selected']!='compact','No qualifying non-baseline candidate was selected')
  require(source_selection['stage']==('screen' if a.stage=='validate' else 'validate'),'Wrong selection stage')
  require(not set(source_selection['used_seeds'])&{c['seed'] for c in cases},'Seed leakage from selection cohort')
  names=['compact',source_selection['selected']];require(source_selection['profile']==PROFILES[names[1]],'Frozen profile drift')
  require(source_selection.get('source_hashes')=={x.name:sha(x) for x in HERE.glob('*.py')},'Frozen source drift across stages')
  require(not set(source_selection.get('used_physical_sha256',[]))&{c['physical_sha256'] for c in cases},'Physical terrain overlap with selection cohort')
 require(not {c['seed'] for c in cases}&{c['seed'] for c in r['cases']},'Original seed overlap')
 require(not {c['physical_sha256'] for c in cases}&{c['physical_sha256'] for c in r['cases']},'Original physical terrain overlap')
 design={k:v for k,v in r.items() if k!='id'};design.update(seed0=seed,worlds=n,cases=cases,jobs=[dict(arm='hybrid_pp',case=c) for c in cases],arms=['hybrid_pp'],selected_conditions=sorted({c['label'] for c in cases}),study_notes='Guard-only continuation study; fixed physics, evaluator, planner and map');design['id']=refcode.stable(design)[:20]
 sources={x.name:sha(x) for x in HERE.glob('*.py')};manifest=dict(stage=a.stage,reference=r['id'],design=design['id'],profiles={k:PROFILES[k] for k in names},sources=sources,selection=source_selection,seed0=seed,worlds=n)
 out.mkdir(parents=True,exist_ok=True)
 for p,v in [(out/'manifest.json',manifest),(out/'design.json',design)]:
  if p.exists():require(read(p)==v,'Manifest changed; use new output directory: '+str(p))
  else:write(p,v)
 for name in names:write(out/'profiles'/f'{name}.json',PROFILES[name])
 def execute(i,name):
  c=cases[i];f=out/'cases'/f'{i:04}_{c["label"].replace(":","_")}'/name;f.mkdir(parents=True,exist_ok=True);target=f/'result.json';trace=f/'trace.json'
  if not(target.exists() and trace.exists()):
   env={**os.environ,'SELECTIVE_PROFILE':str(out/'profiles'/f'{name}.json'),'SELECTIVE_TRACE':str(trace),'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
   args=[r['python'],str(HERE/'worker.py'),'--design',str(out/'design.json'),'--index',str(i),'--output',str(target),'--old-root',r['old_root'],'--new-root',r['new_root']]
   with (f/'worker.log').open('w') as log:subprocess.run(args,cwd=r['old_root'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  z=read(target);tr=read(trace);require(refcode.validate_row(z,design['jobs'][i],design,i) and z['selective_profile']==PROFILES[name],'Episode identity mismatch');require(len(tr['log']['t'])>0,'No trajectory')
  row=row_from(z,tr,i,c,name);write(f/'metrics.json',row)
  action_rows=[]
  for q in tr['log']['diagnostics']:
   for t,e in q['events']:action_rows.append(dict(t=t,event=e,x=q['pre_pose'][0],y=q['pre_pose'][1],slip=q['proprio']['slip_ema'],v=q['proprio']['v']))
   if q.get('decision'):
    d=q['decision'];action_rows.append(dict(t=q['pre_t'],event='decision:'+d['action'],x=q['pre_pose'][0],y=q['pre_pose'][1],slip=q['proprio']['slip_ema'],v=q['proprio']['v'],J_continue=d['J_cont'],J_revise=d['J_revise'],J_revert=d['J_revert']))
  csvout(f/'actions.csv',action_rows);csvout(f/'guard_ticks.csv',tr['audit']['gate_ticks']);write(f/'crossings.json',row['mild_crossing_details']);return row
 tasks=[(i,name) for i in range(len(cases)) for name in names];rows=[];errors={};start=time.monotonic()
 print(f'{a.stage}: {len(cases)} cases x {len(names)} profiles = {len(tasks)} simulations; {a.jobs} workers',flush=True)
 def report():
  rows.sort(key=lambda q:(q['case'],names.index(q['profile'])));complete=len(rows)==len(tasks) and not errors
  csvout(out/'comparison.csv',rows);groups,comps=summarize(rows,cases,names,r['horizon_s'],complete);csvout(out/'summary.csv',groups);csvout(out/'paired_profiles.csv',comps);write(out/'errors.json',errors)
  winner=rank(comps) if complete else None
  if a.stage in ('validate','final') and winner!=names[-1]:winner=None
  used=sorted(set([c['seed'] for c in cases]+(source_selection['used_seeds'] if source_selection else [])))
  write(out/'selection.json',dict(stage=a.stage,complete=complete,selected=winner,profile=PROFILES[winner] if winner else None,used_seeds=used,used_physical_sha256=sorted(set([c['physical_sha256'] for c in cases]+(source_selection.get('used_physical_sha256',[]) if source_selection else []))),comparison=comps,source_hashes=sources,note='Requires no lost safe completion, no increased critical violation, hazard delta <= .05 s, no lost reversal-free crossing and at least one new reversal-free crossing; sample-limited, not a safety guarantee.'))
  write(out/'status.json',dict(completed=len(rows),expected=len(tasks),errors=len(errors),complete=complete))
 with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
  futures={ex.submit(execute,i,name):(i,name) for i,name in tasks}
  for k,f in enumerate(cf.as_completed(futures),1):
   i,name=futures[f]
   try:q=f.result();rows.append(q);print(f'[{k}/{len(tasks)}] {i:04} {name} safe={q["safe"]} time={q["time_s"]:.1f} distance={q["distance_m"]:.1f} retreats={q["retreats"]} continue={q["continue_decisions"]}',flush=True)
   except Exception as e:errors[f'{i}/{name}']=repr(e);print(f'[{k}/{len(tasks)}] ERROR {i}/{name}: {e}',flush=True)
   report()
 report();print('Finished',len(rows),'/',len(tasks),'elapsed_s',round(time.monotonic()-start),flush=True)
 if a.video and rows:
  from render import render_selected
  render_selected(out,a.video_limit)
 if errors:sys.exit(2)
if __name__=='__main__':main()
