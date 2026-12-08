"""Offline Stage 2A forensics and prospective development gates; no physics runs."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from . import calibration as c, configuration, missions, runtime, stack_experiments as stacks

SENTINEL=(0,5,12,20,24,29,34,44,52,63,64,98)
RETENTION=(1,13,21,32,35,43,46,76,10,15,22,30)
DEV_INDICES=tuple(sorted(SENTINEL+RETENTION))
PROTOCOL='omr_development_gate_v1'


def load_campaign(path):
    path=Path(path)
    if path.is_dir():path=path/'design.json'
    plan=c.read_json(path);stacks.validate(plan)
    rows=[json.loads(line) for line in (path.parent/'episodes.jsonl').read_text().splitlines() if line.strip()]
    stacks.summarize(plan,rows)
    return path,plan,list({r['job_key']:r for r in rows}.values())


def development_gate(candidate,reference,profile,reference_profile='reference'):
    """Fixed 24-case gate, with paired-safe efficiency and retention controls."""
    cp,design,rows=load_campaign(candidate);rp,baseline,old=load_campaign(reference)
    policies=('omr','reactive','periodic');expected={f'saved_{i:03d}' for i in DEV_INDICES}
    for plan,name in ((design,profile),(baseline,reference_profile)):
        if name not in plan['profiles']:raise ValueError('Selected profile absent')
        if {v['family'] for v in plan['cases']}!=expected or len(plan['cases'])!=24:
            raise ValueError('Gate requires exactly the fixed stratified 24 saved cases')
        if not set(policies)<=set(plan['strategies']) or plan['horizon_s']!=160.:
            raise ValueError('Gate requires OMR, Reactive and Periodic at 160 s')
    if {x['id'] for x in design['cases']}!={x['id'] for x in baseline['cases']}:
        raise ValueError('Candidate and reference saved case identities differ')
    def cohort(values,name):
        selected=[r for r in values if r['profile']==name and r['strategy'] in policies]
        if len(selected)!=72 or any(r['status']!='complete' for r in selected):
            raise ValueError('Gate requires all 72 completed error-free executions per selected profile')
        if len({r.get('actual_source_sha256') for r in selected})!=1 or not selected[0].get('actual_source_sha256'):
            raise ValueError('Mixed or missing execution source in cohort')
        return {(r['case']['family'],r['strategy']):r for r in selected}
    new,previous=cohort(rows,profile),cohort(old,reference_profile)
    for key,row in new.items():
        other=previous[key]
        if not row.get('environment') or row['environment']!=other.get('environment'):
            raise ValueError('Efficiency gate requires matched recorded environments')
        if not row.get('physical_sha256') or row['physical_sha256']!=other.get('physical_sha256'):
            raise ValueError('Gate requires matched recorded physical identities')
    def safe(row):
        result=row['result']
        if type(result.get('success')) is not bool or type(result.get('violations')) is not int:
            raise ValueError('Missing explicit safety evidence')
        return result['success'] and result['violations']==0
    count=sum(safe(v) for (case,p),v in new.items() if p=='omr')
    lost=[dict(index=i,policy=p) for i in RETENTION for p in policies
          if safe(previous[(f'saved_{i:03d}',p)]) and not safe(new[(f'saved_{i:03d}',p)])]
    paired=[(previous[k]['result'],v['result']) for k,v in new.items()
            if k[1]=='periodic' and safe(previous[k]) and safe(v)]
    def ratio(field):
        a=[];b=[]
        for before,after in paired:
            x=before['time'] if field=='time' else (before.get('energy') or {}).get('positive_work_j')
            y=after['time'] if field=='time' else (after.get('energy') or {}).get('positive_work_j')
            if any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or v<0 for v in (x,y)):return None
            a.append(x);b.append(y)
        return sum(b)/sum(a) if a and sum(a)>0 else None
    time_ratio,work_ratio=ratio('time'),ratio('work')
    criteria=dict(omr_safe_22_of_24=count>=22,no_retention_safe_losses=not lost,
        periodic_paired_safe_time=time_ratio is not None and time_ratio<=1.05,
        periodic_paired_safe_work=work_ratio is not None and work_ratio<=1.05)
    hashes={}
    for prefix,path in (('candidate',cp),('reference',rp)):
        for name in ('design.json','episodes.jsonl'):
            hashes[prefix+'/'+name]=hashlib.sha256((path.parent/name).read_bytes()).hexdigest()
    result=dict(protocol=PROTOCOL,passed=all(criteria.values()),criteria=criteria,
        failed_gates=[k for k,v in criteria.items() if not v],omr_safe=count,denominator=24,
        retention_losses=lost,periodic_both_safe=len(paired),periodic_time_ratio=time_ratio,
        periodic_work_ratio=work_ratio,cfg_sha256=c.digest(design['profiles'][profile]),
        candidate_profile=profile,candidate_cfg=design['profiles'][profile],
        candidate=str(cp.resolve()),reference=str(rp.resolve()),evidence_sha256=hashes,
        cases=design['cases'],environment=next(iter(new.values()))['environment'],
        scope='Development evidence only; no checkpoint or population success guarantee')
    result['id']=c.digest(result)
    return result


def verify_gate(path,cfg):
    gate=c.read_json(path)
    if gate.get('protocol')!=PROTOCOL or gate.get('id')!=c.digest({k:v for k,v in gate.items() if k!='id'}):
        raise ValueError('Invalid development gate manifest')
    required={'omr_safe_22_of_24','no_retention_safe_losses','periodic_paired_safe_time','periodic_paired_safe_work'}
    if (gate.get('passed') is not True or set(gate.get('criteria',{}))!=required
            or any(v is not True for v in gate['criteria'].values())):
        raise ValueError('Development gate is BLOCKED; preservation must not run')
    if gate.get('cfg_sha256')!=c.digest(cfg):raise ValueError('Gate configuration differs from checkpoint candidate')
    return dict(id=gate['id'],file=str(Path(path).resolve()),cfg_sha256=gate['cfg_sha256'],passed=True,
                cases=gate['cases'],environment=gate['environment'])


def geometry_audit(cfg,res=.5):
    """Primitive collision envelopes at zero joints; visual meshes excluded.

    Envelope radii are not the inscribed radius of a 3-D collision union.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    root=ET.parse(missions.ROOT/'assets/husky/husky_payload.urdf').getroot()
    parents={j.find('child').get('link'):(j.find('parent').get('link'),j.find('origin'))
             for j in root.findall('joint') if j.find('child') is not None}
    def origin(node):
        t=np.eye(4)
        if node is not None:
            t[:3,3]=[float(x) for x in node.get('xyz','0 0 0').split()]
            t[:3,:3]=Rotation.from_euler('xyz',[float(x) for x in node.get('rpy','0 0 0').split()]).as_matrix()
        return t
    def transform(link):
        if link not in parents:return np.eye(4)
        parent,node=parents[link];return transform(parent)@origin(node)
    shapes=[]
    for link in root.findall('link'):
        for collision in link.findall('collision'):
            t=transform(link.get('name'))@origin(collision.find('origin'));rot=t[:3,:3]
            g=collision.find('geometry');box=g.find('box');cylinder=g.find('cylinder')
            if box is not None:extent=np.abs(rot)@(np.array(box.get('size').split(),float)/2)
            elif cylinder is not None:
                extent=float(cylinder.get('radius'))*np.sqrt(rot[:,0]**2+rot[:,1]**2)+abs(rot[:,2])*float(cylinder.get('length'))/2
            else:raise ValueError('Unsupported URDF collision shape; must not omit it')
            shapes.append(dict(link=link.get('name'),minimum=(t[:3,3]-extent).tolist(),maximum=(t[:3,3]+extent).tolist()))
    lo=np.min([s['minimum'] for s in shapes],axis=0);hi=np.max([s['maximum'] for s in shapes],axis=0)
    half=np.maximum(abs(lo[:2]),abs(hi[:2]));tracker=np.array([cfg.get('footprint_length_m',1.2),cfg.get('footprint_width_m',.85)])/2
    margin=cfg.get('footprint_margin_m',.08);radius=float(np.linalg.norm(tracker+margin))
    return dict(resolution_m=res,urdf_collision_shapes=shapes,urdf_planar_bounds=[lo[:2].tolist(),hi[:2].tolist()],
        urdf_envelope_half_extents=half.tolist(),urdf_envelope_inradius_m=float(min(half)),
        urdf_envelope_circumradius_m=float(np.linalg.norm(half)),tracker_half_extents=tracker.tolist(),
        turn_margin_m=margin,padded_tracker_circumradius_m=radius,
        edt_center_threshold_m=radius+res/math.sqrt(2),edt_anywhere_in_cell_threshold_m=radius+res*math.sqrt(2),
        present_dilation='Manhattan radius 2 cells; does not include diagonal offset (2,2)',
        conclusion='Inflation and footprint contracts differ. EDT must account for obstacle cell area and continuous pose location. No geometry changed.')


def case5_audit(folder):
    import numpy as np
    from scipy import ndimage
    from .snapshots import load_query
    findings=[]
    for path in sorted(Path(folder).rglob('*_first_critical.npz')):
        meta=c.read_json(path.with_suffix('.json'))
        if not meta['tick'].get('critical_causes',{}).get('rock') or not math.isclose(meta['tick']['post_t'],26.1,abs_tol=.001):continue
        b,meta,_=load_query(path);cell=b.xy_to_ij(*meta['tick']['post_pose'][:2]);b.refresh()
        idx=ndimage.distance_transform_edt(~(b.n_obs>0),return_distances=False,return_indices=True)
        size=max(3,int(round(b.cfg.get('obstacle_neighborhood_m',3.)/b.res))|1)
        background=ndimage.median_filter(b.h_mean[tuple(idx)],size=size,mode='nearest')
        w=float(b.w_sum[cell]);mean=float(b.wh_sum[cell]/w)
        row=dict(snapshot=str(path),cell=list(cell),n_returns=int(b.n_obs[cell]),weighted_z_mean_m=mean,
            weighted_z_std_m=float(np.sqrt(max(0,b.wh2_sum[cell]/w-mean**2))),
            median_background_m=float(background[cell]),positive_relief_m=float(b.h_mean[cell]-background[cell]),
            threshold_m=b.cfg.get('obstacle_height_m'),slope_deg=float(b.slope[cell]),
            slope_probability=float(b.p_lethal_slope()[cell]),detected_obstacle=bool(b.measured_obstacles()[cell]),
            evaluator_rule='rock: distance to generated bump center < 0.8 * radius',
            raw_percentiles='unavailable from weighted moments; capture raw returns at entered cell',
            conclusion='Detector rejection localized; this does not establish which physical hazard definition should change.')
        with np.load(path,allow_pickle=False) as saved:
            key=f'lidar.{cell[0]}.{cell[1]}'
            if key in saved:
                raw=saved[key];z=raw[:,1]
                row['raw_returns']=dict(n=len(z),minimum=float(z.min()) if len(z) else None,
                    maximum=float(z.max()) if len(z) else None,std=float(z.std()) if len(z) else None,
                    p95_p05=float(np.percentile(z,95)-np.percentile(z,5)) if len(z) else None)
        findings.append(row)
    return findings


def periodic_audit(folder):
    path=Path(folder)/'sentinel'
    if not (path/'design.json').exists():return dict(available=False,reason='Sentinel design/ledger absent')
    _,plan,rows=load_campaign(path)
    by={(r['profile'],r['case']['id']):r for r in rows if r['strategy']=='periodic' and r['status']=='complete'}
    paired=[]
    for (profile,case),row in by.items():
        if profile!='stage1_candidate':continue
        old=by.get(('reference',case));a=old['result'] if old else {};b=row['result']
        if not(a.get('safe_success') and b.get('safe_success')):continue
        paired.append(dict(case=row['case']['family'],reference_time=a['time'],candidate_time=b['time'],
            reference_distance=a['distance'],candidate_distance=b['distance'],
            reference_work=(a.get('energy') or {}).get('positive_work_j'),candidate_work=(b.get('energy') or {}).get('positive_work_j')))
    return dict(available=True,both_safe=len(paired),pairs=paired,
        stopped_turning_time='Not recoverable from E-only sentinel logs; event gaps are not stopped durations',
        conclusion='Distance and duration are paired; residual time is not automatically turning time.')


def forensics(folder):
    if not Path(folder).is_dir():raise ValueError('Existing extracted results folder required')
    return dict(schema=1,scope='Offline evidence; zero new native missions',
        geometry=geometry_audit(configuration.load(missions.ROOT/'configs/experiments/stage1_candidate.json')),
        case5=case5_audit(folder),periodic=periodic_audit(folder),new_native_missions=0,case5_capture_required=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('forensics',help='Existing geometry, Case 5 and Periodic evidence; zero missions')
    f.add_argument('--input',required=True);f.add_argument('--out',required=True)
    g=sub.add_parser('gate',help='Evaluate completed 24-case development evidence; zero missions')
    g.add_argument('--candidate',required=True);g.add_argument('--reference',required=True)
    g.add_argument('--profile',required=True);g.add_argument('--reference-profile',default='reference');g.add_argument('--out',required=True)
    a=p.parse_args(argv)
    result=forensics(a.input) if a.command=='forensics' else development_gate(a.candidate,a.reference,a.profile,a.reference_profile)
    out=runtime.destination(a.out);c.write_json(out/('forensics.json' if a.command=='forensics' else 'gate.json'),result)
    print(out.resolve());return 1 if result.get('passed') is False else 0
