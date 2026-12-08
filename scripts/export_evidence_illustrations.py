#!/usr/bin/env python3
"""Reproduce the four evidence footprints from the actual update functions."""
from pathlib import Path
import argparse
import json
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from omr.mapping import BeliefMap
    from omr.monitor import inject_corridor_evidence, inject_patch_evidence
    ap=argparse.ArgumentParser();ap.add_argument('--out',default=str(ROOT/'docs/figures'))
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    route=np.array([[0 if k<=5 else (k-5)*.5,k*.5] for k in range(30)])
    base=BeliefMap(81,.5)
    plan=SimpleNamespace(path_xy=route,path_ij=[base.xy_to_ij(x,y) for x,y in route])
    maps=[]
    for mode in ('local_contact','corridor','forward_patch','combined'):
        b=BeliefMap(81,.5);before=b.a_soft.copy()
        if mode=='local_contact':b.update_proprio(0,0,.6)
        elif mode=='corridor':inject_corridor_evidence(b,plan,0,.6,heading=np.pi/2,patch_kwargs={'patch_w':0})
        elif mode=='forward_patch':inject_patch_evidence(b,0,0,heading=np.pi/2)
        else:inject_corridor_evidence(b,plan,0,.6,heading=np.pi/2)
        maps.append(b.a_soft-before)
    names=['Local contact  1.5 m radius','Corridor  nominal 10 m','Forward patch  14 m radius','Corridor and forward patch']
    norm=Normalize(0,max(x.max() for x in maps))
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'svg.fonttype':'none'})
    def panel(ax,data,title):
        masked=np.ma.masked_where(data<=0,data)
        image=ax.imshow(masked,origin='lower',extent=(-20.25,20.25,-20.25,20.25),cmap='Blues',norm=norm,interpolation='nearest')
        ax.plot(route[:,0],route[:,1],color='#262626',lw=1.3,label='Committed route')
        ax.scatter([0],[0],color='#262626',s=16,zorder=3)
        ax.annotate('Current point',(0,0),xytext=(7,-15),textcoords='offset points',fontsize=9)
        ax.set(xlim=(-15,15),ylim=(-5,16),xlabel='Lateral position (m)',ylabel='Forward position (m)',title=title)
        ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
        return image
    fig,axes=plt.subplots(2,2,figsize=(10,7.8),layout='constrained')
    for ax,data,title in zip(axes.flat,maps,names):image=panel(ax,data,title)
    fig.colorbar(image,ax=list(axes.flat),shrink=.75,label='Added soft support (pseudo-count units)')
    fig.savefig(out/'omr_evidence_footprints.png',dpi=220)
    fig.savefig(out/'omr_evidence_footprints.svg')
    plt.close(fig)
    for mode,data,title in zip(('local_contact','corridor','forward_patch','combined'),maps,names):
        fig,ax=plt.subplots(figsize=(6.4,4.8),layout='constrained')
        image=panel(ax,data,title);fig.colorbar(image,ax=ax,shrink=.8,label='Added soft support')
        fig.savefig(out/f'{mode}.png',dpi=220);fig.savefig(out/f'{mode}.svg');plt.close(fig)
    (out/'illustration_notes.json').write_text(json.dumps(dict(source='Actual mapping and monitor update functions',
        resolution_m=.5,scope='Illustrative route, not a robot trajectory or measured result',
        interpretation='Added soft pseudo-counts; not terrain truth, roughness, or calibrated probability',
        nominal_corridor_note='20 route entries; diagonal physical distance exceeds nominal axial length',
        overlap='Corridor and patch contributions add in overlapping cells'),indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
