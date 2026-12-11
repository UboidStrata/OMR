"""Procedural development cases. Truth is used solely by simulator/evaluator."""
import hashlib
import numpy as np

SPECS={
 'mild_narrow':(.40,2.0,4.0,False),
 'mild_wide':(.45,6.0,11.0,False),
 'mild_hidden':(.45,3.0,7.0,True),
 'moderate_narrow':(.60,2.5,6.0,False),
 'severe_visible':(.92,5.0,9.0,False),
 'severe_hidden':(.92,5.0,9.0,True),
}
def make(stress,seed,family):
    from omr.terrain import add_soft_patch
    t=stress.make('mild_shortcut',seed); t.soft.fill(0);t.hidden.fill(False)
    core,rx,ry,hidden=SPECS[family];rng=np.random.default_rng(seed+84231)
    X,Y=t.world_grid();cx=float(rng.uniform(-2,2));cy=float(rng.uniform(-.8,.8));angle=float(rng.uniform(-.15,.15))
    add_soft_patch(t.soft,X,Y,cx,cy,rx,ry,angle,core=core,edge=min(1.5,rx*.65))
    if hidden:t.hidden[:]=t.soft>0
    t.name='selective_'+family;t.notes.update(selective_recipe='severity_ladder_v1',selective_family=family)
    return t

def cases(seed0,n):
    from omr import terrain_experiments as stress,calibration
    out=[]
    for seed in range(seed0,seed0+n):
        for family in SPECS:
            t=make(stress,seed,family)
            # Visible and concealed severe twins share a physical world and are blocked by seed in statistics.
            label='ladder:'+family; key=f'selective-ladder-v1:{seed}:{family}'
            out.append(dict(recipe='selective_ladder',family=family,label=label,seed=seed,world_block=str(seed),id=hashlib.sha256(key.encode()).hexdigest()[:16],sensor_seed=int(hashlib.sha256((key+':sensor').encode()).hexdigest()[:8],16),physical_sha256=calibration.physical_identity(t),hidden_sha256=hashlib.sha256(t.hidden.tobytes()).hexdigest()))
    return out
