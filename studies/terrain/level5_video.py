"""Fast top-down replay from measured poses and timestamped sensor snapshots."""
import os, subprocess, math, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import roaming_memory as rm
import roaming_study as rs
import terrain_study as ts
W,H=1120,630; S=500; X=(35,585); Y=78
PALETTE=np.array([[183,188,195],[221,178,89],[235,241,225],[76,161,100],[145,46,40],[155,179,198]],np.uint8)
def color_map(m):
    f=rm.fields(m,strict=True); a=np.zeros((rm.N,rm.N),np.uint8);a[(m['lidar_n']>0)|f['contact']]=5;a[f['known']&(m['sem_n']>0)]=1;a[f['firm']]=2;a[f['good']]=3;a[f['bad']]=4
    return PALETTE[a]
def panel(a):return Image.fromarray(a[::-1].copy()).resize((S,S),Image.Resampling.NEAREST)
def pix(p,j):return (int(X[j]+(p[0]+40.25)/80.5*S),int(Y+(40.25-p[1])/80.5*S))
def render(base,dest,playback):
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp.mp4');fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=ImageFont.truetype(fontpath,16) if Path(fontpath).exists() else ImageFont.load_default();big=ImageFont.truetype(fontpath,22) if Path(fontpath).exists() else font
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','10','-i','-','-an','-c:v','libx264','-preset','ultrafast','-crf','24','-pix_fmt','yuv420p','-threads','2',str(tmp)],stdin=subprocess.PIPE)
    folders=sorted((base/'exploration').glob('*'))+[base/'heldout'/'01'/'learned']; final=ts.read(base/'complete.json'); route=ts.read(base/'route_decision.json')['route']; past=[]
    try:
        for j,folder in enumerate(folders):
            tr=rs.read_trace(folder/'trace.json.gz');c=ts.read(folder/'case.json');row=ts.read(folder/'summary.json'); d=tr['log']['diagnostics']; t=np.array([d[0]['pre_t']]+[q['post_t'] for q in d]); xy=np.array([d[0]['pre_pose'][:2]]+[q['post_xy'] for q in d]); prior=rm.load(folder/'input_memory.npz'); soft=np.asarray(tr['terrain']['soft']);rgb=np.array([255,244,214])[None,None,:]*(1-soft[:,:,None])+np.array([139,61,13])[None,None,:]*soft[:,:,None];truth=panel(rgb.astype(np.uint8)); livepath=folder/'live_evidence.npz'; live=dict(np.load(livepath,allow_pickle=False)) if livepath.exists() and j<5 else None; last_idx=None; last_panel=None
            times=np.r_[np.arange(0,t[-1],playback/10),np.repeat(t[-1],15)]
            for now in times:
                k=int(np.clip(np.searchsorted(t,now,side='right')-1,0,len(t)-1)); end=now>=t[-1]; frame=Image.new('RGB',(W,H),(250,250,250));frame.paste(truth,(X[0],Y))
                idx=int(np.searchsorted(live['t'],now,side='right')-1) if live is not None else -1
                cache=(idx,end)
                if cache!=last_idx:
                    m=prior
                    if live is not None and idx>=0:
                        o=rm.empty(rm.OBS)
                        for key in ('sem_n','sem_soft','lidar_n'):o[key]=live[key][idx].astype(float)
                        # Contact evidence reconstructed from measured commands/poses only up to snapshot time.
                        n=int(np.searchsorted(t[1:],live['t'][idx],side='right'));rm.observe_trace(o,d[:n]);m=rm.merge(prior,o)
                    if end and j<5:m=rm.load(folder/'memory_after.npz')
                    last_panel=panel(color_map(m));last_idx=cache
                frame.paste(last_panel,(X[1],Y));draw=ImageDraw.Draw(frame)
                label=f'ROAM {j+1}/5' if j<5 else ('HELD-OUT | FROZEN GRID ROUTE' if final['route_found'] else 'HELD-OUT | NATIVE FALLBACK (NO SUPPORTED ROUTE)')
                draw.text((35,8),f'{base.name}   {label}   t={now:.1f}s',font=big,fill='#182536');draw.text((X[0],48),'Actual terrain (evaluator only)',font=font,fill='black');draw.text((X[1],48),'Observed evidence only' if j<5 else 'Frozen learned evidence (no final updates)',font=font,fill='black')
                for side in range(2):
                    for old in past:
                        if len(old)>1:draw.line([pix(p,side) for p in old],fill='#969da5',width=1)
                    if j==5 and route:draw.line([pix(p,side) for p in route['path']],fill='#27954a',width=2)
                    if k>0:draw.line([pix(p,side) for p in xy[:k+1]],fill='#195bb6',width=3)
                    for p,col in [(c['start'][:2],'#195bb6'),(c['goal'],'#1a8b36')]:
                        x,y=pix(p,side);draw.rectangle((x-4,y-4,x+4,y+4),fill=col,outline='white')
                    x,y=pix(xy[k],side);draw.ellipse((x-5,y-5,x+5,y+5),fill='#182536',outline='white',width=1)
                q=d[max(0,k-1)]; txt=(('SAFE GOAL' if row['safe'] else 'NOT SAFE: '+str(row['abort'] or row['failure']))+f" | {row['critical_ticks']} critical ticks" if end else f"Speed {q['proprio']['v']:.2f} m/s | slip {q['proprio']['slip_ema']:.0%}")
                draw.text((35,581),txt[:110],font=font,fill='black');draw.text((35,605),'Grey unknown | Blue-grey geometry/contact only | Tan soft/uncertain | Pale firm | Green verified contact | Red adverse contact',font=font,fill='black');proc.stdin.write(frame.tobytes())
            past.append(xy)
        proc.stdin.close();assert proc.wait()==0,'ffmpeg failed';tmp.replace(dest)
    except BaseException:
        proc.kill();proc.wait();tmp.unlink(missing_ok=True);raise
