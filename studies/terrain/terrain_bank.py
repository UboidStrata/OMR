#!/usr/bin/env python3
"""Frozen geometry/softness bank. Only evaluator/simulator access the arrays."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from scipy.ndimage import map_coordinates
N=161; RES=.5; HALF=40.; BANK_SEED=20261211; VERSION='sand_bank_v2_large'
SHAPES=('ellipse','rectangle','hexagon','irregular_blob','crescent','lobed_blob')
GRID=np.linspace(-HALF,HALF,N); X,Y=np.meshgrid(GRID,GRID)
ROOT=Path(__file__).resolve().parent; BANK=ROOT/'bank'
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest_bytes(Path(p).read_bytes())
def stable(obj):return digest_bytes(json.dumps(obj,sort_keys=True,separators=(',',':')).encode())
def field_hash(a):return digest_bytes(np.ascontiguousarray(a).tobytes())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def smooth(t):t=np.clip(t,0,1);return t*t*(3-2*t)
# V1 metadata is bundled for strict size comparison; its arrays are not used.
REFERENCE=json.loads((ROOT/'v1_reference_manifest.json').read_text())
BASELINE={m['id']:m for m in REFERENCE['maps']}
AREA_FACTOR={'ellipse':math.pi,'rectangle':4.,'hexagon':2.598,'irregular_blob':3.25,'crescent':1.85,'lobed_blob':2.6}

def shape_mask(shape,rx,ry,angle,phases):
    ca,sa=np.cos(angle),np.sin(angle);u=(X*ca+Y*sa)/rx;v=(-X*sa+Y*ca)/ry
    theta=np.arctan2(v,u);rho=np.hypot(u,v)
    if shape=='ellipse':return rho<=1
    if shape=='rectangle':return np.maximum(abs(u),abs(v))<=1
    if shape=='hexagon':return np.maximum.reduce([abs(u),abs(.5*u+.8660254*v),abs(-.5*u+.8660254*v)])<=.8660254
    if shape=='irregular_blob':return rho<=1+.16*np.cos(3*theta+phases[0])+.11*np.sin(5*theta+phases[1])+.06*np.cos(7*theta+phases[2])
    if shape=='crescent':return (rho<=1)&(np.hypot(u-.55,v-.04)>.67)
    if shape=='lobed_blob':return (np.hypot(u+.35,v+.10)<.68)|(np.hypot(u-.30,v-.14)<.76)|(np.hypot(u-.02,v+.28)<.68)
    raise ValueError(shape)

def template(shape,target,level,rng):
    # Local y is the long axis for rectangles. Rotate at most 7 degrees
    # from global vertical, instead of the old arbitrary orientations.
    ratio=float(rng.uniform(2.5,3.1) if shape=='rectangle' else rng.uniform(.82,1.35))
    angle=float(rng.uniform(-math.radians(7),math.radians(7)) if shape=='rectangle' else rng.uniform(-np.pi,np.pi))
    phases=rng.uniform(0,2*np.pi,3);rx=math.sqrt(target/(AREA_FACTOR[shape]*ratio));ry=rx*ratio
    for _ in range(6):
        mask=shape_mask(shape,rx,ry,angle,phases);area=mask.sum()*RES**2
        factor=math.sqrt(target/area)
        if abs(factor-1)<.007:break
        rx*=factor;ry*=factor
    yy,xx=np.nonzero(mask);require(xx.min()>0 and xx.max()<N-1 and yy.min()>0 and yy.max()<N-1,'Template clipped')
    edge=float(rng.uniform(3.,4.6) if level<=3 else rng.uniform(2.3,3.5));edge=min(edge,.65*min(rx,ry))
    return mask,dict(shape=shape,radii=[rx,ry],angle_rad=angle,fade_m=edge,phases=phases.tolist(),target_area_m2=target)

def valid_endpoint_regions(soft):
    clear=distance_transform_edt(soft<=.08)*RES>=2.5
    start=clear&(X>=-33)&(X<=-23)&(abs(Y)<=30)
    goal=clear&(X>=-12)&(X<=33)&(abs(Y)<=31)
    safe=distance_transform_edt(soft<=.85)*RES>1 if (soft>.85).any() else np.ones_like(soft,bool)
    labs,_=label(safe);main=labs[0,0]
    # Firm regions must remain connected around severe terrain with a one-metre margin.
    return bool(start.sum()*RES**2>=160 and goal.sum()*RES**2>=500 and main>0 and np.all(labs[clear]==main)),start,goal

def generate_one(level,j):
    idx=(level-1)*12+j;seed=BANK_SEED*100+idx;old=BASELINE[f'L{level}_{j+1:02d}'];rng=np.random.default_rng(seed)
    H=gaussian_filter(rng.normal(size=(N,N)),sigma=6);H=(H-H.min())/max(float(np.ptp(H)),1e-8)*.045;H=H.astype(np.float32)
    count=len(old['patches']); specs=[]
    for k,p in enumerate(old['patches']):
        if level<=3: target=max(float(rng.uniform(790,1080)),p['area_m2']*2.7)
        elif level==4:target=max(float(rng.uniform(475,665)),p['area_m2']*2.2)
        else:target=max(float(rng.uniform(255,325)),p['area_m2']*2.12)
        specs.append((k,p['shape'],float(p['peak']),target,float(p['area_m2'])))
    sectors=[(-17,15),(0,15),(17,15),(-17,-15),(0,-15),(17,-15)]
    perm=np.random.default_rng(BANK_SEED+level).permutation(12)
    # Rejection sampling acts only on map geometry and endpoint-space availability,
    # never on simulated outcomes. Place largest footprints first, keep original IDs.
    for restart in range(800):
        soft=np.zeros((N,N),np.float32);ids=np.zeros((N,N),np.uint8);patches=[];occupied=np.zeros((N,N),bool);ok=True
        for k,shape,peak,target,oldarea in sorted(specs,key=lambda q:-q[3]):
            mask,p=template(shape,target,level,rng);yy,xx=np.nonzero(mask);ix0=8-int(xx.min());ix1=152-int(xx.max());iy0=8-int(yy.min());iy1=152-int(yy.max())
            # Indices are shifts from the center cell, so all boundaries stay at +/-36 m.
            if ix0>ix1 or iy0>iy1:ok=False;break
            blocked=distance_transform_edt(~occupied)*RES<1.5 if patches else occupied
            for attempt in range(850):
                if count==1:
                    sx,sy=sectors[int(perm[j])%6];dx=int(np.clip(round((sx+rng.uniform(-6,6))/RES),ix0,ix1));dy=int(np.clip(round((sy+rng.uniform(-6,6))/RES),iy0,iy1))
                else:
                    dx=int(rng.integers(ix0,ix1+1));dy=int(rng.integers(iy0,iy1+1))
                yy2,xx2=yy+dy,xx+dx
                if blocked[yy2,xx2].any():continue
                moved=np.zeros_like(mask);moved[yy2,xx2]=True
                d=np.maximum(0,distance_transform_edt(moved)*RES-RES*.65);ramp=smooth(d/min(p['fade_m'],max(float(d.max()),RES)))
                noise=gaussian_filter(rng.normal(size=(N,N)),sigma=5);noise/=max(float(noise.std()),1e-8)
                # Broad core with gentle nonuniformity, not an isolated high peak.
                raw=ramp*np.clip(.955+.035*noise,.87,1.);raw*=peak/raw.max();a=raw.astype(np.float32)
                area=float((a>0).sum()*RES**2)
                if area<2*oldarea:continue
                ids[a>0]=k+1;soft=np.maximum(soft,a);occupied|=moved
                p.update(id=k+1,center=[dx*RES,dy*RES],peak=peak,area_m2=area,actual_peak=float(a.max()),v1_area_m2=oldarea,area_ratio=area/oldarea,bbox_width_m=float((xx.max()-xx.min()+1)*RES),bbox_height_m=float((yy.max()-yy.min()+1)*RES));patches.append(p);break
            else:ok=False;break
        if not ok:continue
        valid,st,go=valid_endpoint_regions(soft)
        if not valid:continue
        rock=np.zeros_like(soft,dtype=bool);hidden=np.zeros_like(rock)
        arrays=dict(H=H,soft=soft,rock=rock,hidden=hidden,patch_id=ids)
        # Ensure the optional crossing sampler has feasible endpoints on this map.
        try:endpoints(arrays,np.random.default_rng(seed+717),'crossing')
        except RuntimeError:continue
        return arrays,dict(id=old['id'],level=level,number=j+1,map_seed=seed,patches=sorted(patches,key=lambda p:p['id']),v1_soft_area_m2=old['soft_area_m2'],start_eligible_m2=float(st.sum()*RES**2),goal_eligible_m2=float(go.sum()*RES**2),placement_restart=restart)
    raise RuntimeError(f'Placement failed for L{level}/{j+1}; no valid frozen layout')
def generate(dest=BANK):
    dest=Path(dest);require(not (dest/'manifest.json').exists(),'Bank is already frozen; do not overwrite.');dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for level in range(1,6):
        for j in range(12):
            a,m=generate_one(level,j);p=dest/(m['id']+'.npz');np.savez_compressed(p,**a)
            m.update(file=p.name,sha256=sha(p),fields={k:field_hash(v) for k,v in a.items()},soft_area_m2=float((a['soft']>0).sum()*RES**2),critical_area_m2=float((a['soft']>.85).sum()*RES**2));records.append(m)
    manifest=dict(version=VERSION,reference_bank_id=REFERENCE['bank_id'],bank_seed=BANK_SEED,N=N,res=RES,extent=[-40,40,-40,40],maps=records);manifest['bank_id']=stable(manifest);dump(dest/'manifest.json',manifest);return manifest

def load_map(m,bank=BANK):
    p=Path(bank)/m['file'];require(sha(p)==m['sha256'],f'File checksum mismatch {p}')
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    require({k:field_hash(v) for k,v in a.items()}==m['fields'],'Array integrity mismatch');return a

def manifest(bank=BANK):
    m=json.loads((Path(bank)/'manifest.json').read_text());require(m['bank_id']==stable({k:v for k,v in m.items() if k!='bank_id'}),'Manifest integrity mismatch');return m

def validate(bank=BANK):
    b=manifest(bank);require(b['version']==VERSION and b['reference_bank_id']==REFERENCE['bank_id'],'Wrong bank version/reference');maps=b['maps'];require(len(maps)==60 and len({m['fields']['soft'] for m in maps})==60,'Map count/uniqueness')
    rows=[]
    for level in range(1,6):require(sum(m['level']==level for m in maps)==12,'Level imbalance')
    for m in maps:
        a=load_map(m,bank);s=a['soft'];ids=a['patch_id'];level=m['level'];n=len(m['patches']);pks=[p['peak'] for p in m['patches']]
        require(all(v.shape==(N,N) for v in a.values()) and np.isfinite(s).all() and s.min()>=0 and s.max()<=1,m['id']+' grid/range')
        require(set(np.unique(ids))==set(range(n+1)) and np.array_equal(ids>0,s>0),m['id']+' patch labels')
        require(not np.any((s>0)&((abs(X)>36)|(abs(Y)>36))),m['id']+' edge margin')
        require(n==1 if level<=3 else (2<=n<=4 if level==4 else 5<=n<=8),m['id']+' count')
        require((.32<=s.max()<=.49 if level==1 else .59<=s.max()<=.79 if level==2 else .90<=s.max()<=1 if level==3 else True),m['id']+' severity')
        if level==4:require(min(pks)<.5 and max(pks)>.59,m['id']+' mixed severity')
        if level==5:require(sum(x>.85 for x in pks)>n/2 and min(pks)<.79,m['id']+' severe majority/mixed')
        for p in m['patches']:
            vals=s[ids==p['id']];require(abs(float(vals.max())-p['peak'])<1e-6 and (vals<p['peak']*.5).any() and (vals>p['peak']*.75).any(),m['id']+' graded edge/core')
        require(not a['rock'].any() and not a['hidden'].any() and np.isfinite(a['H']).all(),'Unexpected obstacle/hidden data')
        # Check that the severe ground + margin does not disconnect firm terrain (not a guarantee of physical traversability).
        safe=distance_transform_edt(s<=.85)*RES>1 if (s>.85).any() else np.ones_like(s,bool)
        labs,nc=label(safe);main=labs[0,0];eligible=distance_transform_edt(s<=.08)*RES>=2.5;require(main>0 and np.all(labs[eligible]==main),m['id']+' disconnected eligible firm endpoint')
        valid,st,go=valid_endpoint_regions(s);require(valid,m['id']+' endpoint-space capacity')
        for p in m['patches']:
            yy,xx=np.nonzero(ids==p['id']);area=len(xx)*RES**2;require(area>=2*p['v1_area_m2'],m['id']+' patch not twice as large')
            require(abs(area-p['area_m2'])<1e-8,m['id']+' patch area metadata')
            if p['shape']=='rectangle':
                require(abs(p['angle_rad'])<=math.radians(7)+1e-8 and (yy.max()-yy.min()+1)>=1.8*(xx.max()-xx.min()+1),m['id']+' not a vertical barrier')
        rows.append(dict(map=m['id'],level=level,patches=n,shapes=';'.join(p['shape'] for p in m['patches']),peak=float(s.max()),v1_sand_area_m2=m['v1_soft_area_m2'],sand_area_m2=m['soft_area_m2'],area_ratio=m['soft_area_m2']/m['v1_soft_area_m2'],sand_coverage_pct=100*m['soft_area_m2']/(80*80),critical_area_m2=m['critical_area_m2'],start_eligible_m2=float(st.sum()*RES**2),goal_eligible_m2=float(go.sum()*RES**2),pass_all=True))
    return rows

def endpoints(a,rng,mode='random'):
    # Clear firm disks of radius 2.5 m, and at least 30 m separation.
    s=a['soft'];clear=distance_transform_edt(s<=.08)*RES>=2.5
    def good(p):
        ix,iy=np.rint((np.array(p)+HALF)/RES).astype(int);return bool(clear[iy,ix])
    for _ in range(20000):
        start=[float(rng.uniform(-33,-23)),float(rng.uniform(-30,30))]
        # Goal can be middle/right and anywhere vertically, not just due east.
        goal=[float(rng.uniform(-12,33)),float(rng.uniform(-31,31))]
        dx,dy=np.subtract(goal,start);dist=float(np.hypot(dx,dy))
        if dist<30 or not good(start) or not good(goal):continue
        q=np.linspace(start,goal,max(2,int(dist/.25)+1));ij=np.rint((q+HALF)/RES).astype(int);line=s[ij[:,1],ij[:,0]]
        if mode=='crossing' and (line>.18).sum()<8:continue
        # Initial heading roughly toward goal with independent perturbation.
        yaw=float(math.atan2(dy,dx)+rng.uniform(-.55,.55));yaw=math.atan2(math.sin(yaw),math.cos(yaw))
        return start+[yaw],goal,dict(straight_m=dist,direct_max_soft=float(line.max()),direct_intersects=bool((line>.15).any()),direct_critical=bool((line>.85).any()))
    raise RuntimeError('No eligible endpoints; map bank remains unchanged')
def physical_hash(a,start,goal):
    h=hashlib.sha256()
    for k in ('H','soft','rock'):h.update(np.ascontiguousarray(a[k]).tobytes())
    h.update(json.dumps([N,RES,list(start),list(goal)]).encode());return h.hexdigest()
def missions(seed,mode='random',bank=BANK):
    b=manifest(bank);out=[]
    mixed_ids={12*l+int(j) for l in range(5) for j in np.random.default_rng(np.random.SeedSequence([seed,l,881])).choice(12,6,replace=False)} if mode=='mixed' else set()
    for i,m in enumerate(b['maps']):
        a=load_map(m,bank);rng=np.random.default_rng(np.random.SeedSequence([seed,i,671]));rule=('crossing' if i in mixed_ids else 'random') if mode=='mixed' else mode;st,g,geo=endpoints(a,rng,rule)
        sensor=int(rng.integers(0,2**32,dtype=np.uint64));c=dict(recipe='frozen_sand_bank',family=m['id'],label=m['id'],map_id=m['id'],level=m['level'],endpoint_rule=rule,seed=m['map_seed'],sensor_seed=sensor,start=st,goal=g,bank_id=b['bank_id'],map_sha=m['sha256'],physical_sha256=physical_hash(a,st,g),hidden_sha256=field_hash(a['hidden']),**geo);c['id']=stable(c)[:20];out.append(c)
    return out

def native_terrain(case,bank=BANK):
    from omr.terrain import Terrain
    b=manifest(bank);require(case['bank_id']==b['bank_id'],'Bank mismatch');m=next(x for x in b['maps'] if x['id']==case['map_id']);a=load_map(m,bank);require(case['map_sha']==m['sha256'],'Map mismatch')
    return Terrain(name=m['id'],seed=case['seed'],N=N,res=RES,H=a['H'],soft=a['soft'],rock=a['rock'],hidden=a['hidden'],start=tuple(case['start']),goal=tuple(case['goal']),notes={'bank_id':b['bank_id'],'map_id':m['id']})
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');p.add_argument('--bank',type=Path,default=BANK);a=p.parse_args()
    if a.generate:generate(a.bank)
    for r in validate(a.bank):print('PASS',r['map'],r['patches'],r['shapes'],flush=True)
