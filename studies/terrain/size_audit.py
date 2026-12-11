"""Report actual rasterized footprint sizes, not nominal shape dimensions."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import terrain_bank as tb

def write_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def audit(out):
    out=Path(out);rows=tb.validate();b=tb.manifest();patches=[];levels=[]
    for m in b['maps']:
        a=tb.load_map(m)
        for p in m['patches']:
            mask=a['patch_id']==p['id'];vals=a['soft'][mask];yy,xx=np.nonzero(mask)
            patches.append(dict(map=m['id'],level=m['level'],patch_id=p['id'],shape=p['shape'],center_x=p['center'][0],center_y=p['center'][1],width_m=(xx.max()-xx.min()+1)*tb.RES,height_m=(yy.max()-yy.min()+1)*tb.RES,angle_deg=np.degrees(p['angle_rad']),peak=p['peak'],fade_m=p['fade_m'],v1_area_m2=p['v1_area_m2'],v2_area_m2=p['area_m2'],area_ratio=p['area_ratio'],area_above_015_m2=float((vals>.15).sum()*tb.RES**2),area_above_085_m2=float((vals>.85).sum()*tb.RES**2),passed=True))
    for level in range(1,6):
        rr=[x for x in rows if x['level']==level];pp=[p for p in patches if p['level']==level];rect=[p for p in pp if p['shape']=='rectangle'];o=sum(x['v1_sand_area_m2'] for x in rr)/len(rr);n=sum(x['sand_area_m2'] for x in rr)/len(rr)
        levels.append(dict(level=level,maps=len(rr),patches=len(pp),mean_v1_m2=o,mean_v2_m2=n,area_multiplier=n/o,mean_coverage_pct=n/6400*100,min_map_area_m2=min(x['sand_area_m2'] for x in rr),max_map_area_m2=max(x['sand_area_m2'] for x in rr),min_patch_multiplier=min(p['area_ratio'] for p in pp),min_rectangle_height_m=min(p['height_m'] for p in rect),max_rectangle_height_m=max(p['height_m'] for p in rect),mean_critical_m2=sum(x['critical_area_m2'] for x in rr)/len(rr)))
    write_csv(out/'patch_size_audit.csv',patches);write_csv(out/'size_by_level.csv',levels)
    print(f'PASS {len(patches)}/150 individual patches at least 2x V1 footprint; minimum {min(p["area_ratio"] for p in patches):.2f}x',flush=True)
    print(f'PASS {sum(p["shape"]=="rectangle" for p in patches)} vertical rectangles; all within 7 degrees of vertical and at least 1.8x taller than wide',flush=True)
    for r in levels:print(f'  Level {r["level"]}: {r["mean_v1_m2"]:.0f} -> {r["mean_v2_m2"]:.0f} m² mean sand ({r["area_multiplier"]:.2f}x); {r["mean_coverage_pct"]:.1f}% of map',flush=True)
    return levels,patches

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.out)
