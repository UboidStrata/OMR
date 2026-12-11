"""Measured final route video with frozen memory and simulator truth separated."""
import json,gzip,os,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Polygon
import roaming_memory as rm
import terrain_bank as tb

def trace(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def render_one(base,j,dest,playback=6.,video=True):
    folder=base/'heldout'/f'{j:02d}';result=json.loads((folder/'learned'/'summary.json').read_text());c=json.loads((folder/'learned'/'case.json').read_text());spec=json.loads((folder/'learned'/'route.json').read_text());m=rm.load(base/'frozen_memory.npz');f=rm.fields(m);freeze=json.loads((base/'frozen_manifest.json').read_text());assert rm.digest(m)==freeze['memory_sha']==result['memory_sha'];tr=[trace(folder/n/'trace.json.gz') for n in ('baseline','learned')];rows=[json.loads((folder/n/'summary.json').read_text()) for n in ('baseline','learned')];dest.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(13.2,4.7));fig.subplots_adjust(left=.035,right=.98,bottom=.16,top=.84,wspace=.18);title=fig.suptitle('',fontsize=14);extent=[-40.25,40.25,-40.25,40.25];states=[]
    mem=np.zeros((rm.N,rm.N),np.uint8);mem[f['known']]=1;mem[f['firm']]=2;mem[f['good']]=3;mem[f['bad']]=4;ax=axs[1];ax.imshow(mem,origin='lower',extent=extent,cmap=ListedColormap(['#ddd','#d7a94a','#eaf0e7','#69ad73','#913326']),vmin=-.5,vmax=4.5,interpolation='nearest');ax.set_title('Frozen learned map (no truth)');
    path=None if spec['route'] is None else np.array(spec['route']['path']);
    if path is not None:ax.plot(path[:,0],path[:,1],c='#2357a5',lw=1.4,label='Fixed route')
    for a,t,row,label in zip((axs[0],axs[2]),tr,rows,('Combined Escape (no memory)','Frozen route execution')):
        soft=np.array(t['terrain']['soft']);a.imshow(soft,origin='lower',extent=extent,cmap='YlOrBr',vmin=0,vmax=1,interpolation='bilinear');a.set_title(label)
        if (soft>.85).any():a.contour(np.linspace(-40,40,161),np.linspace(-40,40,161),soft,levels=[.85],colors='#a92727',linewidths=.7)
        if label.startswith('Frozen') and path is not None:a.plot(path[:,0],path[:,1],c='#535353',ls='--',lw=1,alpha=.8)
        d=t['log']['diagnostics'];ts=np.asarray([d[0]['pre_t']]+[q['post_t'] for q in d]);xy=np.asarray([d[0]['pre_pose'][:2]]+[q['post_xy'] for q in d]);yaw=np.asarray([q['pre_pose'][2] for q in d]+[d[-1]['pre_pose'][2]]);line,=a.plot([],[],c='#2457ac',lw=1.7);reverse,=a.plot([],[],c='#cf2222',lw=1.4);body=Polygon(np.zeros((4,2)),facecolor='#273544',edgecolor='white',lw=.8,zorder=9);a.add_patch(body);hud=a.text(.02,.025,'',transform=a.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'));rev=np.array([False]+[q['final_command'][0]<-.01 for q in d]);states.append((row,d,ts,xy,yaw,line,reverse,body,hud,rev))
    for a in axs:
        a.set(xlim=(-40,40),ylim=(-40,40),aspect='equal',xticks=[-40,0,40],yticks=[-40,0,40]);a.scatter(*c['start'][:2],c='#1d4ed8',s=28,marker='s',zorder=7);a.scatter(*c['goal'],c='#13803c',s=60,marker='*',zorder=7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=x,label=y) for x,y in zip(['#ddd','#d7a94a','#eaf0e7','#69ad73','#913326'],['Unknown','Observed, unverified','Likely firm','Repeated stable contact','Bad contact'])],loc='lower center',bbox_to_anchor=(.5,.055),ncol=5,frameon=False,fontsize=8)
    cov=freeze['coverage'];fig.text(.5,.025,f"{freeze['rounds']} roaming missions | supported cells {cov['supported_traversability']:.1%} | observed/inferred {cov['observed_or_local_inference']:.1%} | side panels: offline truth; center: learned evidence",ha='center',fontsize=8)
    end=max(s[2][-1] for s in states)
    def frame(t):
        title.set_text(f"{c['map_id']} | held-out {j:02d} | t = {min(t,end):.1f} s | {c['straight_m']:.1f} m start-goal")
        for row,d,ts,xy,yaw,line,reverse,body,hud,rev in states:
            k=min(len(ts)-1,max(0,int(np.searchsorted(ts,t,side='right')-1)));line.set_data(xy[:k+1,0],xy[:k+1,1]);rxy=xy[:k+1].copy();rxy[~rev[:k+1]]=np.nan;reverse.set_data(rxy[:,0],rxy[:,1]);ang=yaw[k];rot=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]]);body.set_xy(np.array([[1.1,.6],[1.1,-.6],[-1.1,-.6],[-1.1,.6]])@rot.T+xy[k]);q=d[max(0,k-1)]
            if t>=ts[-1]:hud.set_text(('SAFE GOAL' if row['safe'] else 'UNSAFE GOAL' if row['goal'] else 'FAILED: '+str(row['abort'] or row['failure']))+f"\n{row['time_s']:.1f} s | {row['critical_ticks']} critical | {row['reverse_command_ticks']} reverse ticks")
            else:hud.set_text(f"Speed {q['proprio']['v']:.2f} m/s | slip {q['proprio']['slip_ema']:.0%}")
    frame(end);fig.savefig(dest/'final_paths.png',dpi=120)
    if video:
        tmp=dest/'comparison.tmp.mp4';w=FFMpegWriter(fps=10,codec='libx264',extra_args=['-pix_fmt','yuv420p','-threads','2'])
        with w.saving(fig,str(tmp),dpi=80):
            for t in np.r_[np.arange(0,end,playback/10),np.repeat(end,12)]:frame(float(t));w.grab_frame()
        tmp.replace(dest/'comparison.mp4')
    plt.close(fig)

def render_all(out,playback):
    out=Path(out);rows=[];errors=[]
    for base in sorted((out/'maps').glob('L*')):
        if not (base/'complete.json').exists():continue
        held=sorted((base/'heldout').glob('*/learned/summary.json'));r=[json.loads(p.read_text()) for p in held];safe=[i for i,q in enumerate(r) if q['safe'] and q['reverse_command_ticks']==0];idx=(safe[0] if safe else 0);j=int(held[idx].parents[1].name);dest=out/'videos'/base.name
        try:
            choice=dict(map=base.name,selected_heldout=j,selection='first_predeclared_safe_no_reverse' if safe else 'primary_failure_retained',safe=r[idx]['safe'],all_heldout=len(r));dest.mkdir(parents=True,exist_ok=True);p=dest/'selection.json'
            if p.exists() and json.loads(p.read_text())!=choice:raise RuntimeError('Video selection changed')
            tb.dump(p,choice)
            if not (dest/'comparison.mp4').exists():render_one(base,j,dest,playback)
            if not (dest/'learning_progress.png').exists():
                import csv
                with (base/'learning_curve.csv').open() as ff:cc=list(csv.DictReader(ff))
                fig,ax=plt.subplots(figsize=(8,4.5));x=[int(q['round']) for q in cc]
                for k,lab in [('observed_or_local_inference','Observed / locally inferred'),('semantic_direct','Direct near appearance observations'),('contact_neighbourhood','Contact neighbourhood'),('supported_traversability','Supported traversability'),('final_route_eligible','Eligible after safety margin')]:ax.plot(x,[100*float(q[k]) for q in cc],label=lab,marker='.',lw=1.4)
                ax.set(xlabel='Roaming trial',ylabel='Interior map coverage (%)',ylim=(0,100),title=base.name+' | Learning progress');ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(dest/'learning_progress.png',dpi=125);plt.close(fig)
            rows.append(choice);print('VIDEO',base.name,choice['selection'],flush=True)
        except Exception as e:errors.append(dict(map=base.name,error=repr(e)));print('VIDEO ERROR',base.name,repr(e),flush=True)
    from terrain_study import csvout
    csvout(out/'video_index.csv',rows);tb.dump(out/'video_status.json',dict(rendered=len(rows),expected=len(json.loads((out/'protocol.json').read_text())['maps']),errors=errors));
    if errors:raise RuntimeError('Video failures; see video_status.json; rerun --stage videos')
