"""Versioned synthetic stress families, separate from historical terrain recipes.

Spatial heterogeneity is a test assumption, not a measured desert-soil model.
Existing nominal/large/mild/two-patch cases retain their physical identities.
"""
import numpy as np
from .terrain import make_terrain,add_soft_patch,add_bump,add_ridge,fractal_noise

FAMILIES=("firm_crest","mild_shortcut","severe_hidden","heterogeneous","offset_core","u_turn")
RECIPE_VERSION="traction_stress_v1"


def make(family, seed):
    if family not in FAMILIES:
        raise ValueError(f"Unknown stress family: {family}")
    t=make_terrain("feshfesh",seed)
    t.name=family
    if family=="severe_hidden":
        t.notes.update(stress_recipe=RECIPE_VERSION,stress_family=family)
        return t
    rng=np.random.default_rng(seed+9173)
    X,Y=t.world_grid()
    t.H[:]=(.02*fractal_noise(t.N,rng)).astype(np.float32)
    t.H-=t.H.min()
    t.soft.fill(0);t.rock.fill(False);t.hidden.fill(False)
    t.start=(-24.,0.,0.);t.goal=(24.,0.)
    if family=="firm_crest":
        add_bump(t.H,X,Y,-10.,0.,3.,.55)
    elif family=="mild_shortcut":
        add_soft_patch(t.soft,X,Y,0.,0.,6.,12.,.15,core=.45,edge=2.5)
    elif family=="heterogeneous":
        add_soft_patch(t.soft,X,Y,-8.,-2.,4.,7.,.25,core=.45,edge=1.8)
        add_soft_patch(t.soft,X,Y,7.,1.,6.,10.,-.3,core=.9,edge=2.5)
        # Correlated heterogeneity and a firmer island break the universal
        # centre-is-worst assumption. np.maximum preserves nonnegative severity.
        modulation=np.clip(.85+.2*fractal_noise(t.N,rng),.55,1.)
        t.soft*=modulation
        island=np.exp(-.5*(((X-7.)/1.7)**2+((Y-1.)/2.)**2))
        t.soft*=1-.8*island
        t.hidden[:]=(t.soft>0)&(X>1.)
    elif family=="offset_core":
        add_soft_patch(t.soft,X,Y,0.,0.,10.,12.,0.,core=.35,edge=3.)
        add_soft_patch(t.soft,X,Y,5.,-3.,3.,4.,.5,core=.9,edge=1.)
    elif family=="u_turn":
        t.start=(-2.,0.,0.);t.goal=(-12.,0.)
        for p0,p1 in (((-5.,-4.),(3.,-4.)),((-5.,4.),(3.,4.)),((3.,-4.),(3.,4.))):
            add_ridge(t.H,X,Y,p0,p1,half_width=.65,height=1.2,taper=.5)
    t.notes.pop("slope",None)
    t.notes.update(stress_recipe=RECIPE_VERSION,stress_family=family,
                   interpretation="Synthetic traction/geometry stress; no physical desert calibration")
    return t
