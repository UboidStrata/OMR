"""Offline release checks and smoke-based budget estimates; no native physics.

The independent sparse-graph solver is a verification oracle only. Production
planning continues to use skimage MCP_Geometric. Saved terminal beliefs cannot
reconstruct an earlier decision's sensor state or a closed-loop outcome.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import calibration as c, configuration, feasibility as f, missions
from .control import FootprintValidator
from .snapshots import load_query

ROOT=Path(__file__).resolve().parents[1]


def sparse_search(cost,start,goals,**kwargs):
    """Independent eight-neighbour graph with MCP's trapezoidal edge weight."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n,m=cost.shape;ids=np.arange(n*m).reshape(n,m);src=[];dst=[];weights=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        ya=slice(max(0,-dy),min(n,n-dy));xa=slice(max(0,-dx),min(m,m-dx))
        yb=slice(max(0,dy),min(n,n+dy));xb=slice(max(0,dx),min(m,m+dx))
        a,b=cost[ya,xa],cost[yb,xb];ok=(a>=0)&(b>=0)&np.isfinite(a)&np.isfinite(b)
        u,v=ids[ya,xa][ok],ids[yb,xb][ok];w=(a[ok]+b[ok])*.5*math.hypot(dy,dx)
        src.extend((u,v));dst.extend((v,u));weights.extend((w,w))
    graph=coo_matrix((np.concatenate(weights),(np.concatenate(src),np.concatenate(dst))),shape=(n*m,n*m)).tocsr()
    distance,previous=dijkstra(graph,directed=False,indices=start[0]*m+start[1],return_predecessors=True)
    class Result:
        def traceback(self,goal):
            node=goal[0]*m+goal[1];path=[]
            while node>=0:
                path.append(divmod(int(node),m))
                if path[-1]==tuple(start):return path[::-1]
                node=previous[node]
            raise ValueError("Unreachable verification goal")
    return Result(),distance.reshape(n,m)


def frozen(directory,*,search=False):
    """Replay geometry at the actual saved poses; optionally query full routes."""
    directory=Path(directory);manifest=c.read_json(directory/'frozen_manifest.json')
    profile=configuration.load(ROOT/'configs/experiments/consolidated_candidate.json')
    rows=[];failures=[]
    for entry in manifest['snapshots']:
        path=directory/entry['file']
        digest=hashlib.sha256(path.read_bytes()+path.with_suffix('.json').read_bytes()).hexdigest()
        if digest!=entry['sha256']:raise ValueError('Frozen evidence identity mismatch')
        b,meta,committed=load_query(path);b.cfg.update(profile);b.invalidate_reads()
        pose=meta['tick']['pre_pose'];b.execution_pose=tuple(pose)
        bare=FootprintValidator(b,dict(b.cfg,footprint_margin_m=0.),include_exclusion=False)
        padded=FootprintValidator(b,b.cfg,include_exclusion=False)
        hard,distance,penalty=f.rock_geometry(b)
        row=dict(index=entry['index'],origin=entry['origin'],file=entry['file'],
                 body_clear=bool(bare.valid([pose])[0]),padding_clear=bool(padded.valid([pose])[0]),
                 rounded_node_hard=bool(hard[b.xy_to_ij(*pose[:2])]),
                 raw_clearance_m=bare.clearance(pose),scope='saved '+meta['reason']+' belief')
        cost=np.where(b.lethal_mask(),-1.,b.cost_maps()[0])
        options=f.connector_options(b,pose,cost,incoming_yaw=pose[2],allow_start_exit=True)
        row['start_connectors']=len(options)
        # A connector is optional; every admitted connector must satisfy the
        # unpadded body contract and end outside the hard node mask.
        if options and (not row['body_clear'] or any(cost[cell]<0 for _,cell,_ in options)):
            failures.append(dict(file=entry['file'],reason='invalid_connector'))
        if search and entry['origin']=='stage2a' and entry['index'] in (1,13,21,32,35,43,63,64):
            from . import planner
            suite=missions.load_suite();index=entry['index']
            with patch('omr.planner._mcp_search',side_effect=sparse_search):
                plan=planner.plan_path(b,pose[:2],meta['goal_xy'],lam=b.cfg['lam_plan'],allow_start_exit=True)
            row['route_found']=plan is not None;row['search_detail']=getattr(b,'last_search',None)
            row['backend']='independent SciPy sparse graph; production MCP parity not asserted'
            if plan is not None:
                row['screen']=vars(f.screen_path(b,plan.path_xy,pose,allow_start_exit=True,goal_xy=meta['goal_xy']))
                if not row['screen']['ok']:failures.append(dict(file=entry['file'],reason='route_screen'))
                # Truth is obtained only after policy output, for this evaluator.
                terrain,_=c.make_world(suite[index]['case'])
                length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(plan.path_xy,axis=0),axis=1))]
                prefix=plan.path_xy[length<=5.]
                cells=np.array([terrain.xy_to_ij(*xy) for xy in prefix])
                softness=terrain.soft[tuple(cells.T)]
                row['first_5m_softness']=dict(min=float(softness.min()),max=float(softness.max()),
                    last=float(softness[-1]),interpretation='continuous evaluator softness, no binary desert safety threshold')
                row['cost']=dict(zip(('mean_s','std_s','stuck_surrogate','blocked'),planner.evaluate_path(b,plan.path_xy)))
            contacts_path=directory/'local_contacts.json'
            contact=c.read_json(contacts_path).get(str(index)) if contacts_path.exists() else None
            if contact is not None:
                terrain,_=c.make_world(suite[index]['case'])
                start=contact['pose'];b.execution_pose=tuple(start)
                accepted=b.local_traction_observation(start,contact['proprio'],contact['time_s'])
                with patch('omr.planner._mcp_search',side_effect=sparse_search):
                    revised=planner.plan_path(b,start[:2],meta['goal_xy'],lam=b.cfg['lam_plan'],allow_start_exit=True)
                local=dict(qualified_evidence_applied=accepted,route_found=revised is not None,
                    scope='Earlier contact paired with later terminal map; hindsight query, not the original Case 13 acceptance state')
                if revised is not None:
                    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(revised.path_xy,axis=0),axis=1))]
                    prefix=revised.path_xy[length<=5.];cells=np.array([terrain.xy_to_ij(*xy) for xy in prefix])
                    soft=terrain.soft[tuple(cells.T)]
                    local.update(first_5m_min_softness=float(soft.min()),first_5m_last_softness=float(soft[-1]),
                        sampled_exit_from_patch=bool((soft<=1e-6).any()),
                        cost=dict(zip(('mean_s','std_s','stuck_surrogate','blocked'),planner.evaluate_path(b,revised.path_xy))))
                else:local['search_detail']=getattr(b,'last_search',None)
                row['local_cost_hypothesis']=local
        rows.append(row)
    hard,dist=f.lattice_geometry(profile,.5);k=len(dist)//2
    return dict(schema=1,passed=not failures,snapshots=len(rows),failures=failures,rows=rows,
        lattice=dict(hard_nodes=int(hard.sum()),axial_2_m=float(dist[k,k+2]),diagonal_21_m=float(dist[k+1,k+2])),
        native_physics_executed=False,route_search_requested=search,
        limits='No earlier Case 13 belief was captured. Terminal-map route queries do not establish that the first revision escaped or that a mission succeeds.')


def estimate(path,workers):
    from scripts.compare_stack import read_rows,design_path
    path=design_path(path);rows=read_rows(path.parent/'episodes.jsonl')
    values=[r['wall_s'] for r in rows if r.get('status')=='complete' and isinstance(r.get('wall_s'),(float,int))]
    if not values:raise ValueError('A completed native smoke ledger with wall_s is required')
    if workers<1:raise ValueError('workers must be positive')
    median=float(np.median(values));slow=float(np.percentile(values,90))
    return dict(completed=len(values),workers=workers,median_mission_s=median,p90_mission_s=slow,
        campaigns={str(n):dict(median_minutes=n*median/workers/60,p90_minutes=n*slow/workers/60) for n in (27,40,72,100,144,200,300)},
        interpretation='Budget estimates from observed per-job time, not promises. Parallel memory contention and different case mixes can increase duration.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    replay=sub.add_parser('frozen',help='Zero-physics stored-pose/body/connector checks')
    replay.add_argument('--input',default=str(ROOT/'evidence/consolidated'))
    replay.add_argument('--search',action='store_true',help='Also run independent sparse-graph route queries; no production backend claim')
    replay.add_argument('--out',required=True)
    eta=sub.add_parser('eta',help='Estimate optional budgets from completed native jobs')
    eta.add_argument('--smoke',required=True);eta.add_argument('--workers',type=int,default=1);eta.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    result=frozen(args.input,search=args.search) if args.command=='frozen' else estimate(args.smoke,args.workers)
    target=Path(args.out);target.parent.mkdir(parents=True,exist_ok=True);c.write_json(target,result)
    print(f'Saved {target}; '+(f"{result['snapshots']} snapshots; passed={result['passed']}" if args.command=='frozen' else f"{result['completed']} timed native jobs"))
    return 1 if result.get('passed') is False else 0


if __name__=='__main__':raise SystemExit(main())
