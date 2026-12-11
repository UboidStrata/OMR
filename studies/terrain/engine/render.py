#!/usr/bin/env python3
"""Render measured trajectories and action evidence; no generated paths or events."""
import argparse,csv,json,math,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import Normalize
P=Path
COLORS={'continue':'#13865c','revise':'#345fb3','revert':'#9b4ab5','hold':'#62656b','retreat':'#d57a23','resume':'#13865c','warning':'#b33b3b','guard_defer':'#008e91'}
def read(p):return json.loads(P(p).read_text())
def event_markers(tr):
 out=[]
 for q in tr['log']['diagnostics']:
  if q.get('decision'):
   d=q['decision'];out.append((q['pre_t'],q['pre_pose'][:2],d['action'],'decision'))
  for t,e in q.get('events',[]):
   k={'mobility_warning':'warning','mobility_retreat':'retreat','mobility_forward_resumed':'resume'}.get(e)
   if k:out.append((t,q['pre_pose'][:2],k,'mobility'))
 for q in tr['audit']['gate_transitions']:
  if q.get('deferred'):out.append((q['t'],[q['x'],q['y']],'guard_defer','mobility guard deferral'))
 return out

def render_case(out,index,profile,playback=4,video=True,reference="compact"):
 out=P(out);design=read(out/'design.json');c=design['cases'][index];case=out/'cases'/f'{index:04}_{c["label"].replace(":","_")}';figdir=out/'visuals'/f'{reference}_vs_{profile}'/f'{index:04}_{c["label"].replace(":","_")}';figdir.mkdir(parents=True,exist_ok=True)
 names=[reference,profile];data=[read(case/n/'trace.json') for n in names];rr=[read(case/n/'metrics.json') for n in names];terrain=data[0]['terrain'];assert terrain==data[1]['terrain'],'Terrain mismatch'
 fig,axes=plt.subplots(2,2,figsize=(13,9),gridspec_kw={'height_ratios':[3.2,1.3]},layout='constrained');artists=[]
 for i,(name,tr,row) in enumerate(zip(names,data,rr)):
  ax=axes[0,i];low=axes[1,i];log=tr['log'];t=np.asarray(log['t'],float);xy=np.c_[log['x'],log['y']];slip=np.asarray(log['slip'],float);v=np.asarray(log['v'],float)
  bounds=terrain['extent'];im=ax.imshow(terrain['soft'],origin='lower',extent=bounds,vmin=0,vmax=1,cmap='YlOrBr',alpha=.85)
  rock=np.asarray(terrain['rock']);haz=np.asarray(terrain['hazard']);hidden=np.asarray(terrain['hidden']);
  if rock.any() and not rock.all():ax.contour(rock,levels=[.5],origin='lower',extent=bounds,colors='#343434',linewidths=.7)
  if haz.any() and not haz.all():ax.contour(haz,levels=[.5],origin='lower',extent=bounds,colors='#9b302b',linewidths=.8)
  if hidden.any() and not hidden.all():ax.contour(hidden,levels=[.5],origin='lower',extent=bounds,colors='#8055a5',linestyles=':',linewidths=.8)
  ax.scatter(*terrain['start'][:2],c='black',s=35,label='Start');ax.scatter(*terrain['goal'][:2],marker='*',c='#18864a',s=135,label='Goal')
  route,=ax.plot(xy[:,0],xy[:,1],color='#1c507e',lw=2.3,label='Measured path');robot,=ax.plot([xy[-1,0]],[xy[-1,1]],marker='o',markersize=6,color='#0a3559',ls='none');plan,=ax.plot([],[],color='#6b7280',ls='--',lw=1.1,alpha=.8,label='Committed path')
  marks=event_markers(tr);mark_art=[]
  for k in COLORS:
   selected=[e for e in marks if e[2]==k];mxy=np.asarray([e[1] for e in selected]).reshape(-1,2)
   scatter=ax.scatter(mxy[:,0],mxy[:,1],marker={'continue':'o','revise':'^','revert':'D','retreat':'v','resume':'P','hold':'s','warning':'x','guard_defer':'*'}[k],s=37,color=COLORS[k],label=k,edgecolors='none' if k!='warning' else None,zorder=6);mark_art.append((scatter,selected))
  ax.set(xlabel='x (m)',ylabel='y (m)',aspect='equal');ax.set_title(f'{name.replace("_"," ")} | {"SAFE GOAL" if row["safe"] else row["failure"] or "unsafe goal"}\n{row["distance_m"]:.1f} m · {row["time_s"]:.1f} s · {row["retreats"]} retreats · {row["continue_decisions"]} continue decisions',fontsize=12,weight='bold');ax.text(.02,.98,('Distinct mild crossing without reversal: '+str(row.get('distinct_mild_safe_crossing_no_reverse',False)) if row.get('distinct_mild_patch_present') else 'No distinct mild patch')+'\nGuard deferrals: '+str(row['guard_deferred_ticks']),transform=ax.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'});ax.legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=5,fontsize=7,frameon=False)
  low.plot(t,slip,color='#a9511f',label='Measured slip');low.axhline(.30,color='#9b7a61',ls=':',lw=1,label='Original slip threshold');low.set(xlabel='Simulation time (s)',ylabel='Slip',ylim=(-.04,1.04));low.grid(alpha=.2);vax=low.twinx();vax.plot(t,v,color='#287796',alpha=.7,label='Body speed');vax.set_ylabel('Body speed (m/s)');vax.set_ylim(-.8,2.4)
  for tm,_,k,_ in marks:low.axvline(tm,color=COLORS[k],alpha=.24,lw=.9)
  clock=low.axvline(t[-1],color='black',lw=1.2);state=ax.text(.02,.02,'',transform=ax.transAxes,fontsize=8,va='bottom',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
  artists.append(dict(t=t,xy=xy,route=route,robot=robot,plan=plan,marks=mark_art,clock=clock,state=state,plans=tr['plans'],diagnostics=log['diagnostics'],slip=slip,v=v,gate=tr['audit']['gate_ticks']))
 end=max(a['t'][-1] for a in artists)
 for ax in axes[1]:ax.set_xlim(0,end+1)
 fig.suptitle(f'Matched terrain · case {index:04} · {c["label"]} · seed {c["seed"]}\nGround-truth shading is offline evaluation only; decision markers use recorded pre-control pose',fontsize=13,weight='bold');fig.colorbar(im,ax=list(axes[0]),shrink=.70,label='Physical softness (simulation truth)')
 fig.savefig(figdir/'path_and_decisions.png',dpi=180)
 if video:
  if not shutil.which('ffmpeg'):raise RuntimeError('Install ffmpeg or render with --no-video')
  def frame(now):
   for a in artists:
    j=max(0,int(np.searchsorted(a['t'],now,side='right')-1));a['route'].set_data(a['xy'][:j+1,0],a['xy'][:j+1,1]);a['robot'].set_data([a['xy'][j,0]],[a['xy'][j,1]]);a['clock'].set_xdata([now,now]);plans=[p for p in a['plans'] if p['t']<=now+1e-9 and p['path']]
    if plans:
     pp=np.asarray(plans[-1]['path']);a['plan'].set_data(pp[:,0],pp[:,1])
    else:a['plan'].set_data([],[])
    for sc,items in a['marks']:sc.set_offsets(np.asarray([e[1] for e in items if e[0]<=now+1e-9]).reshape(-1,2))
    q=a['diagnostics'][j];gate=a['gate'][j]['mode'] if j<len(a['gate']) else 'native';last=[z for z in a['diagnostics'][:j+1] if z.get('decision')];d=last[-1]['decision']['action'] if last else 'none yet';a['state'].set_text(f't={min(now,a["t"][-1]):.1f}s | slip={a["slip"][j]:.2f} | v={a["v"][j]:.2f} m/s\nLast strategic decision: {d} | guard: {gate}\nMobility: {q["mobility"]["state"]}')
  writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-pix_fmt','yuv420p','-threads','2']);tmp=figdir/'comparison.tmp.mp4'
  with writer.saving(fig,str(tmp),dpi=100):
   for now in np.r_[np.arange(0,end,playback/20),np.repeat(end,40)]:frame(float(now));writer.grab_frame()
  tmp.replace(figdir/'comparison.mp4')
 plt.close(fig);print('Rendered',figdir,flush=True)

def render_selected(out,limit=6,profile=None,video=True,playback=4):
 out=P(out);sel=read(out/'selection.json');rows=list(csv.DictReader((out/'comparison.csv').open()));by={(int(r['case']),r['profile']):r for r in rows};names=sorted({r['profile'] for r in rows if r['profile']!='compact'});profile=profile or sel.get('selected')
 if profile is None:
  if not names:return
  # Diagnostic fallback, explicitly NOT selected for deployment.
  profile='guard_balanced' if 'guard_balanced' in names else names[0]
  print('No qualified winner; showing exploratory profile',profile,flush=True)
 pairs=[(i,b,by[i,profile]) for (i,n),b in by.items() if n=='compact' and (i,profile) in by]
 yes=lambda r:r['safe']=='True'
 groups=[('crossing_win',lambda b,z:z['mild_safe_crossing_no_mission_return']=='True' and b['mild_safe_crossing_no_mission_return']!='True',lambda b,z:float(b['time_s'])-float(z['time_s'])),('mild_crossing',lambda b,z:z['mild_complete_crossing']=='True' and yes(z),lambda b,z:float(z['mild_distance_m'])-float(b['mild_distance_m'])),('mild_efficiency',lambda b,z:'mild' in b['condition'] and yes(b) and yes(z),lambda b,z:float(b['time_s'])-float(z['time_s'])),('severe_recovery',lambda b,z:('severe' in b['condition'] or 'large_patch' in b['condition']) and yes(z) and int(z['retreats'])>0,lambda b,z:float(b['distance_m'])-float(z['distance_m'])),('safe_detour',lambda b,z:yes(b) and yes(z) and 'mild' not in b['condition'],lambda b,z:float(b['distance_m'])-float(z['distance_m'])),('regression',lambda b,z:yes(b) and not yes(z) or int(z['violations'])>int(b['violations']),lambda b,z:int(z['violations'])-int(b['violations'])),('nominal_control',lambda b,z:b['condition']=='nominal:visible',lambda b,z:float(b['time_s'])-float(z['time_s']))]
 chosen=[];manifest=[]
 for title,pred,key in groups:
  candidates=[(i,b,z) for i,b,z in pairs if i not in chosen and pred(b,z)]
  if not candidates:continue
  i,b,z=max(candidates,key=lambda q:(key(q[1],q[2]),-q[0]));chosen.append(i);manifest.append(dict(case=i,reason=title,profile=profile,qualified=profile==sel.get('selected')))
  if len(chosen)>=limit:break
 for i in chosen:render_case(out,i,profile,playback,video)
 (out/'visuals').mkdir(exist_ok=True);(out/'visuals'/f'selection_{profile}.json').write_text(json.dumps(manifest,indent=2))

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=P,required=True);p.add_argument('--profile');p.add_argument('--cases',nargs='+',type=int);p.add_argument('--limit',type=int,default=6);p.add_argument('--playback',type=float,default=4);p.add_argument('--no-video',action='store_true');a=p.parse_args()
 if a.playback<=0:p.error('Positive playback required')
 if a.cases:
  if not a.profile:p.error('Specify --profile with --cases')
  for i in a.cases:render_case(a.out,i,a.profile,a.playback,not a.no_video)
 else:render_selected(a.out,a.limit,a.profile,not a.no_video,a.playback)
if __name__=='__main__':main()
