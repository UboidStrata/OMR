#!/usr/bin/env python3
"""Selective rendering of actual saved trajectories/beliefs; never reruns physics."""
import argparse, collections, json
from pathlib import Path
from run_study import read,write
from report_campaign import folder
from render import render_case
from belief_visuals import render as render_belief

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',default='compact');p.add_argument('--profile',required=True);p.add_argument('--cases',nargs='+',type=int);p.add_argument('--limit',type=int,default=6);p.add_argument('--playback',type=float,default=4.);p.add_argument('--belief',action='store_true');p.add_argument('--no-video',action='store_true');a=p.parse_args()
    out=a.out.resolve();d=read(out/'design.json');m=read(out/'manifest.json');alias=m.get('aliases',{});ref=alias.get(a.reference,a.reference);cand=alias.get(a.profile,a.profile)
    if ref==cand:raise SystemExit('Both names refer to the same executed profile; choose another comparison.')
    if ref not in m['profiles'] or cand not in m['profiles']:raise SystemExit('Unknown profile or alias; see manifest.json.')
    rows=[]
    for i,c in enumerate(d['cases']):
        f1=folder(out,i,c,ref);f2=folder(out,i,c,cand)
        if (f1/'metrics.json').exists() and (f2/'metrics.json').exists():rows.append((i,read(f1/'metrics.json'),read(f2/'metrics.json')))
    if a.cases is not None:
        wanted=set(a.cases);chosen=[q for q in rows if q[0] in wanted];missing=wanted-{q[0] for q in chosen}
        if missing:raise SystemExit(f'No complete matched pair for {sorted(missing)}.')
        reasons={q[0]:'requested' for q in chosen}
    else:
        chosen=[];reasons={}
        checks=[('candidate_win',lambda x,y:y['safe'] and not x['safe'],lambda x,y:y['time_s']*-1),('candidate_loss',lambda x,y:x['safe'] and not y['safe'],lambda x,y:y['violations']-x['violations']),('mild_crossing',lambda x,y:y['distinct_mild_safe_crossing_no_reverse'] and not x['distinct_mild_safe_crossing_no_reverse'],lambda x,y:x['distance_m']-y['distance_m']),('heterogeneous',lambda x,y:x['condition']=='stress:heterogeneous',lambda x,y:abs(x['time_s']-y['time_s'])),('mild_efficiency',lambda x,y:x['distinct_mild_patch_present'] and x['safe'] and y['safe'],lambda x,y:x['time_s']-y['time_s']),('severe',lambda x,y:'severe' in x['condition'] or 'large_patch' in x['condition'],lambda x,y:abs(x['time_s']-y['time_s'])),('nominal',lambda x,y:x['condition']=='nominal:visible',lambda x,y:abs(x['time_s']-y['time_s']))]
        for reason,pred,key in checks:
            rr=[q for q in rows if q[0] not in reasons and pred(q[1],q[2])]
            if rr:
                q=max(rr,key=lambda q:(key(q[1],q[2]),-q[0]));chosen.append(q);reasons[q[0]]=reason
            if len(chosen)>=a.limit:break
    records=[]
    for i,x,y in chosen:
        c=d['cases'][i];render_case(out,i,cand,a.playback,not a.no_video,reference=ref)
        f1=folder(out,i,c,ref);f2=folder(out,i,c,cand);hasmaps=all((f/'belief.npz').exists() for f in (f1,f2));records.append(dict(case=i,condition=c['label'],reason=reasons[i],reference=ref,candidate=cand,reference_safe=x['safe'],candidate_safe=y['safe'],belief_maps_available=hasmaps))
        if a.belief:
            if not hasmaps:print(f'No full saved maps for both arms in case {i}; no rerun performed.',flush=True);continue
            dest=out/'belief_videos'/f'{ref}_vs_{cand}'/f'{i:04}_{c["label"].replace(":","_")}';dest.mkdir(parents=True,exist_ok=True)
            for name,src in ((ref,f1),(cand,f2)):
                link=dest/name
                if not link.exists():link.symlink_to(src,target_is_directory=True)
            render_belief(dest,i,[ref,cand],a.playback,a.no_video)
    dest=out/'visuals'/f'{ref}_vs_{cand}';dest.mkdir(parents=True,exist_ok=True);write(dest/'render_selection.json',records)
    print(json.dumps(records,indent=2));print('Visualizations:',dest)
if __name__=='__main__':main()
