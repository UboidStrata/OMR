#!/usr/bin/env python3
"""Read-only belief diagnostics for the existing guard-only pilot (cases 4 and 5).
Run from guard_only, or pass --code. New files go in pilot/belief_diagnostics.
No policy changes. Replays are checked against the original stored trajectories.
"""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def snapshot(belief, strat, simulator, log, k, frames, cfg, every):
    # Copy before evaluating derived maps: never refresh or mutate live policy state.
    import copy
    from omr import planner
    q = log['diagnostics'][-1]
    if k % every and not q.get('decision') and not q.get('events'):
        return
    b = copy.deepcopy(belief)
    b._read_cache = None
    tmean, tstd, lethal, pstuck = b.cost_maps()
    slip, _ = b.expected_slip()
    lam = float(cfg.get('lam_plan', .7))
    # Native base grid before search-specific avoid masks / endpoint relaxation.
    cost = tmean + planner.C_FAIL * pstuck * .1 + lam * tstd
    frames.append(dict(t=float(simulator.time), pose=np.asarray(q['post_xy'],float),
        soft=np.array(b.p_soft,dtype=np.float32), slip=np.array(slip,dtype=np.float32),
        stuck=np.array(pstuck,dtype=np.float32), cost=np.array(cost,dtype=np.float32),
        time=np.array(tmean,dtype=np.float32), std=np.array(tstd,dtype=np.float32),
        exclusion=np.array(b.mobility_exclusion,dtype=bool), blocked=np.array(lethal,dtype=bool),
        evidence=np.array(b.a_soft+b.a_firm,dtype=np.float32),
        severity=float(b.soft_level), tail=float(b.p_level_above(.85)), lam=lam,
        local_evidence=np.array(getattr(b,"_local_n",np.zeros_like(slip)),dtype=np.float32),
        model=str(getattr(b,"mobility_model","native")),
        action=str((q.get('decision') or {}).get('action','')), res=float(b.res)))


def capture_worker(code, argv):
    worker = code/'worker.py'
    src = worker.read_text()
    edits = [
        ('        plans=[]\n', '        plans=[]\n        belief_frames=[]\n'),
        ('            plan=strat.plan\n', '''            plan=strat.plan
            snapshot(belief,strat,simulator,log,k,belief_frames,cfg,int(os.environ['BELIEF_EVERY']))
'''),
        ('        return result,log,terrain\n', '''        if not belief_frames: raise RuntimeError('No belief frames captured')
        np.savez_compressed(os.environ['BELIEF_NPZ'], **{key:np.asarray([f[key] for f in belief_frames]) for key in belief_frames[0]})
        return result,log,terrain
''')]
    for old,new in edits:
        if src.count(old)!=1: raise RuntimeError('Worker source anchor differs: '+old)
        src=src.replace(old,new)
    # worker.py executes its own generated native source with a fresh globals dict.
    # Make the callback and numpy available inside that dict explicitly.
    old="{'__file__':str(worker),'__name__':'__main__'}"
    if src.count(old)!=1: raise RuntimeError('Native exec anchor differs')
    src=src.replace(old,"{'__file__':str(worker),'__name__':'__main__','snapshot':snapshot,'np':np}")
    sys.argv=[str(worker),*argv]
    exec(compile(src,str(worker),'exec'),{'__file__':str(worker),'__name__':'__main__','snapshot':snapshot,'np':np})


def verify(old,new):
    a,b=read(old/'result.json'),read(new/'result.json')
    la,lb=read(old/'trace.json')['log'],read(new/'trace.json')['log']
    keys=['success','failure','violations','n_mobility_returns','n_reverts','n_replans']
    equal={k:a['result'].get(k)==b['result'].get(k) for k in keys}
    errors={}
    for k in ['t','x','y','v','slip']:
        x,y=np.asarray(la[k],float),np.asarray(lb[k],float)
        errors[k]=float(np.max(np.abs(x-y))) if x.shape==y.shape and x.size else None
    return dict(outcome_equal=equal,max_abs_trace_difference=errors,
                reproduced=all(equal.values()) and all(v is not None and v<=1e-7 for v in errors.values()))


def render(folder, case, profiles, playback, no_video):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    import shutil
    data=[]
    for name in profiles:
        p=folder/name; m=dict(np.load(p/'belief.npz',allow_pickle=False)); tr=read(p/'trace.json'); rr=read(p/'result.json'); data.append((name,m,tr,rr))
    cost_max=max(1.,max(float(np.nanpercentile(m['cost'],99.5)) for _,m,_,_ in data))
    fig,axs=plt.subplots(len(data),5,figsize=(19,4.5*len(data)),squeeze=False,layout='constrained')
    specs=[('soft','P(soft ground)','YlOrBr',0,1),('slip','Expected slip','magma',0,1),('stuck','Estimated per-cell bogging risk','Reds',0,1),('cost','Base planning cost (s/cell)','viridis',None,None),('local_evidence','Local contact evidence','Blues',0,8)]
    artists=[]
    for i,(name,m,tr,rr) in enumerate(data):
        n=m['soft'].shape[1];res=float(m['res'][0]);half=n*res/2;extent=(-half,half,-half,half)
        truth=np.asarray(tr['terrain']['soft']);grid=np.arange(n)*res-(n-1)*res/2
        log=tr['log'];t=np.asarray(log['t']);xy=np.c_[log['x'],log['y']];plans=tr['plans'];row=[]
        for j,(key,title,cmap,vmin,vmax) in enumerate(specs):
            ax=axs[i,j];kw=dict(vmin=vmin,vmax=vmax) if key!='cost' else dict(norm=LogNorm(vmin=.05,vmax=cost_max,clip=True))
            im=ax.imshow(m[key][0],origin='lower',extent=extent,cmap=cmap,interpolation='nearest',**kw)
            # Purple is internal inferred exclusion, black is native blocked mask.
            overlay=ax.imshow(np.zeros((n,n,4)),origin='lower',extent=extent,interpolation='nearest',zorder=3)
            if truth.max()>.15:ax.contour(grid,grid,truth,levels=[.15],colors='#16b6d3',linestyles=':',linewidths=1.)
            if truth.max()>.65:ax.contour(grid,grid,truth,levels=[.65],colors='#e85542',linestyles=':',linewidths=1.)
            ax.scatter(*tr['terrain']['start'][:2],s=22,c='black',zorder=5)
            ax.scatter(*tr['terrain']['goal'][:2],s=85,marker='*',c='#20be72',edgecolors='black',linewidths=.5,zorder=5)
            path,=ax.plot([],[],color='white',lw=2.0,zorder=5);path2,=ax.plot([],[],color='#172f54',lw=1.1,zorder=6)
            plan,=ax.plot([],[],color='#00b7ff',ls='--',lw=1.4,zorder=5)
            dot,=ax.plot([],[],marker='o',color='#00b7ff',markeredgecolor='black',ls='none',zorder=7)
            ax.set(xlim=extent[:2],ylim=extent[2:],aspect='equal',xlabel='x (m)',ylabel='y (m)' if j==0 else '')
            ax.set_title((name+' | ' if j==0 else '')+title,fontsize=10)
            fig.colorbar(im,ax=ax,shrink=.72)
            row.append((key,im,overlay,path,path2,plan,dot))
        text=axs[i,0].text(.02,.02,'',transform=axs[i,0].transAxes,va='bottom',fontsize=8,zorder=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        artists.append((m,t,xy,plans,row,text))
    fig.legend(handles=[Line2D([0],[0],color='#16b6d3',ls=':',label='Offline truth: soft boundary'),Line2D([0],[0],color='#e85542',ls=':',label='Offline truth: severe boundary'),Line2D([0],[0],color='#00b7ff',ls='--',label='Committed path'),Line2D([0],[0],color='#172f54',label='Executed path'),Line2D([0],[0],color='#522889',lw=5,label='Inferred exclusion'),Line2D([0],[0],color='black',lw=5,label='Blocked mask')],loc='outside lower center',ncol=3,fontsize=9)
    heading=fig.suptitle('',fontsize=14)
    end=max(float(m['t'][-1]) for _,m,_,_ in data)
    def frame(now):
        heading.set_text(f'Case {case:04} | actual internal belief snapshots | t = {now:.1f} s\nTruth contours are evaluation-only; cost excludes temporary search-specific masks')
        for m,t,xy,plans,row,text in artists:
            k=max(0,int(np.searchsorted(m['t'],now,side='right')-1));tm=float(m['t'][k]);j=max(0,int(np.searchsorted(t,tm,side='right')-1));p=[p for p in plans if p['t']<=tm+1e-9 and p['path']];pp=np.asarray(p[-1]['path']) if p else np.empty((0,2))
            rgba=np.zeros((*m['blocked'][k].shape,4));rgba[m['blocked'][k]]=[0,0,0,.65];rgba[m['exclusion'][k]]=[.32,.15,.54,.85]
            for key,im,overlay,path,path2,plan,dot in row:
                im.set_data(m[key][k]);overlay.set_data(rgba if key=='cost' else np.zeros_like(rgba));path.set_data(xy[:j+1,0],xy[:j+1,1]);path2.set_data(xy[:j+1,0],xy[:j+1,1]);plan.set_data(pp[:,0],pp[:,1]);dot.set_data([xy[j,0]],[xy[j,1]])
            text.set_text(f"snapshot {tm:.1f}s\nmodel={m['model'][k]}\nnative shared severity (diagnostic)={m['severity'][k]:.2f}\nnative tail (diagnostic)={m['tail'][k]:.2f}\nplan λ={m['lam'][k]:.2f}")
    for tm,label in [(0,'initial'),(end/3,'early'),(2*end/3,'later'),(end,'final')]:
        frame(tm);fig.savefig(folder/f'{label}.png',dpi=140)
    if not no_video:
        if not shutil.which('ffmpeg'):raise RuntimeError('ffmpeg missing; PNG snapshots are already saved')
        writer=FFMpegWriter(fps=10,codec='libx264',extra_args=['-pix_fmt','yuv420p','-threads','2'])
        with writer.saving(fig,str(folder/'belief_comparison.mp4'),dpi=110):
            for tm in np.r_[np.arange(0,end,playback/10),np.repeat(end,15)]:frame(float(tm));writer.grab_frame()
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True,help='Existing guard pilot directory');ap.add_argument('--code',type=Path,default=Path.cwd());ap.add_argument('--cases',type=int,nargs='+',default=[4,5]);ap.add_argument('--profiles',nargs='+',default=['compact','guard_balanced']);ap.add_argument('--every',type=int,default=5);ap.add_argument('--playback',type=float,default=4);ap.add_argument('--no-video',action='store_true');a=ap.parse_args()
    out=a.out.resolve();code=a.code.resolve();design=read(out/'design.json');manifest=read(out/'manifest.json')
    if a.every<1 or a.playback<=0:raise ValueError('Positive sampling and playback required')
    for name,digest in manifest['sources'].items():
        if hashlib.sha256((code/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Pilot source differs: '+name)
    base=out/'belief_diagnostics';base.mkdir(exist_ok=True)
    for i in a.cases:
        c=design['cases'][i];tag=f'{i:04}_{c["label"].replace(":","_")}';folder=base/tag;folder.mkdir(exist_ok=True)
        print(f'Case {i:04}: {c["label"]}, seed {c["seed"]}',flush=True)
        for name in a.profiles:
            if name not in manifest['profiles']:raise ValueError('Unknown pilot profile: '+name)
            orig=out/'cases'/tag/name;dest=folder/name;dest.mkdir(exist_ok=True)
            env={**os.environ,'SELECTIVE_PROFILE':str(out/'profiles'/f'{name}.json'),'SELECTIVE_TRACE':str(dest/'trace.json'),'BELIEF_NPZ':str(dest/'belief.npz'),'BELIEF_EVERY':str(a.every),'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            if read(env['SELECTIVE_PROFILE'])!=manifest['profiles'][name]:raise RuntimeError('Profile changed: '+name)
            args=[design['python'],str(Path(__file__).resolve()),'--capture-worker',str(code),'--design',str(out/'design.json'),'--index',str(i),'--output',str(dest/'result.json'),'--old-root',design['old_root'],'--new-root',design['new_root']]
            print('  Recording '+name,flush=True)
            with (dest/'worker.log').open('w') as f:subprocess.run(args,cwd=design['old_root'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            check=verify(orig,dest);(dest/'replay_check.json').write_text(json.dumps(check,indent=2));print('  Reproduced original:',check['reproduced'],flush=True)
            if not check['reproduced']:print('  WARNING: replay differs; interpret maps as a new diagnostic run, not the original episode.',flush=True)
        render(folder,i,a.profiles,a.playback,a.no_video)
        print('  Saved '+str(folder),flush=True)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--capture-worker':capture_worker(Path(sys.argv[2]),sys.argv[3:])
    else:main()
