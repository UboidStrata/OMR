"""Offline views only: never imported by the navigation policy."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon
from pathlib import Path
from terrain_bank import manifest,load_map

def background(ax,s):
    im=ax.imshow(s,origin='lower',extent=[-40.25,40.25,-40.25,40.25],vmin=0,vmax=1,cmap='YlOrBr',interpolation='bilinear')
    if s.max()>.85:ax.contour(np.linspace(-40,40,s.shape[1]),np.linspace(-40,40,s.shape[0]),s,levels=[.85],colors='#b91c1c',linewidths=.8)
    ax.set(xlim=(-40,40),ylim=(-40,40),aspect='equal',xlabel='x (m)',ylabel='y (m)');return im

def markers(ax,c):
    if not c:return
    st,g=c['start'],c['goal'];ax.plot([st[0],g[0]],[st[1],g[1]],':',c='#667085',lw=.8,alpha=.6);ax.scatter(*st[:2],s=35,c='#1d4ed8',marker='s',zorder=7);ax.scatter(*g,s=80,c='#16803e',marker='*',zorder=7)

def previews(out,cases=None,individual=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);b=manifest();by={c['map_id']:c for c in cases or []}
    for level in range(1,6):
        fig,axs=plt.subplots(3,4,figsize=(13,10),layout='constrained');maps=[m for m in b['maps'] if m['level']==level]
        for m,ax in zip(maps,axs.ravel()):
            a=load_map(m);im=background(ax,a['soft']);markers(ax,by.get(m['id']));ax.set_title(f"{m['id']} | {len(m['patches'])} patch(es) | max {a['soft'].max():.2f} | {m['soft_area_m2']:.0f} m²",fontsize=9);ax.set(xlabel='',ylabel='',xticks=[-40,0,40],yticks=[-40,0,40]);
            if individual:
                f,x=plt.subplots(figsize=(6,5.6),layout='constrained');i=background(x,a['soft']);markers(x,by.get(m['id']));x.set_title(m['id']+' | '+', '.join(p['shape'] for p in m['patches']),fontsize=10,wrap=True);f.colorbar(i,ax=x,label='Softness (simulator truth)');f.savefig(out/(m['id']+'.png'),dpi=125);plt.close(f)
        fig.colorbar(im,ax=list(axs.ravel()),shrink=.8,label='Softness (0 firm, 1 severe)');fig.suptitle(f'Level {level} | 12 LARGE V2 frozen sand layouts'+(' | randomized mission endpoints' if cases else ''),fontsize=16);fig.savefig(out/f'Level_{level}_overview.png',dpi=130);plt.close(fig)

def render(case,results,dest,playback=4.,fps=16,video=True):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);fig,axs=plt.subplots(1,len(results),figsize=(7*len(results),6.6),squeeze=False,layout='constrained');axs=axs.ravel();states=[]
    for ax,(name,z,tr) in zip(axs,results):
        s=np.asarray(tr['terrain']['soft']);im=background(ax,s);markers(ax,case);ax.set_title({'omr_b':'OMR-B','combined_escape':'Combined Escape','graded_continue':'Graded Continue','goal_directed':'Goal Directed','graded_goal':'Graded + Goal'}.get(name,name));d=tr['log']['diagnostics'];ts=np.asarray([d[0]['pre_t']]+[q['post_t'] for q in d]);xy=np.asarray([d[0]['pre_pose'][:2]]+[q['post_xy'] for q in d]);yaws=np.asarray([q['pre_pose'][2] for q in d]+[d[-1]['pre_pose'][2]]);seg=np.stack([xy[:-1],xy[1:]],axis=1);rev=np.array([q['final_command'][0]<-.05 for q in d]);colors=np.where(rev,'#c0392b','#1d4ed8');track=LineCollection([],linewidths=2.1,zorder=4);ax.add_collection(track);body=Polygon(np.zeros((4,2)),closed=True,facecolor='#263548',edgecolor='white',linewidth=1,zorder=9);ax.add_patch(body);plan,=ax.plot([],[],'--',c='#525252',lw=1,zorder=3);hud=ax.text(.02,.02,'',transform=ax.transAxes,fontsize=9,va='bottom',bbox=dict(facecolor='white',alpha=.9,edgecolor='none'),zorder=10);plans=sorted([p for p in tr['plans'] if p.get('path')],key=lambda p:p['t']);pt=[p['t'] for p in plans];dec='none';decs=[]
        for q in d:
            if q.get('decision'):dec=q['decision']['action']
            decs.append(dec)
        states.append((z,d,ts,xy,yaws,seg,colors,track,body,plan,hud,plans,pt,decs))
    fig.colorbar(im,ax=list(axs),shrink=.72,label='Terrain softness (offline truth)');title=fig.suptitle(case['map_id']);end=max(s[2][-1] for s in states)
    def frame(t,final=False):
        title.set_text(f'{case["map_id"]} | '+('Final measured paths' if final else f'Simulation time {t:.1f} s'))
        for z,d,ts,xy,yaw,seg,colors,track,body,plan,hud,plans,pt,decs in states:
            j=int(np.clip(np.searchsorted(ts,t,side='right')-1,0,len(ts)-1));k=max(0,j-1);track.set_segments(seg[:j]);track.set_color(colors[:j]);a=yaw[j];rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);body.set_xy(np.array([[1.2,.65],[1.2,-.65],[-1.2,-.65],[-1.2,.65]])@rot.T+xy[j]);h=np.searchsorted(pt,min(t,ts[-1]),side='right')-1
            if h>=0 and not final:p=np.asarray(plans[h]['path']);plan.set_data(p[:,0],p[:,1])
            else:plan.set_data([],[])
            r=z['result'];q=d[k];p=q['proprio'];status='SAFE GOAL' if z['safe'] else ('UNSAFE GOAL' if r['success'] else 'FAILED: '+str(r.get('failure')))
            hud.set_text(f'{status}\n{r["time"]:.1f} s | {r["distance"]:.1f} m | {r["violations"]} critical ticks' if t>=ts[-1] else f'{q["mobility"]["state"]} | {decs[k]}\nSpeed {p["v"]:.2f} m/s | slip {p["slip_ema"]:.0%}')
    frame(end,True);fig.savefig(dest/'path_and_decisions.png',dpi=150)
    if video:
        tmp=dest/'traversal.tmp.mp4';w=FFMpegWriter(fps=fps,codec='libx264',extra_args=['-pix_fmt','yuv420p','-threads','2']);
        with w.saving(fig,str(tmp),dpi=100):
            for t in np.r_[np.arange(0,end,playback/fps),np.repeat(end,fps)]:frame(float(t));w.grab_frame()
        tmp.replace(dest/'traversal.mp4')
    plt.close(fig)
