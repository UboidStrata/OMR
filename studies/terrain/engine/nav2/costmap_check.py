#!/usr/bin/env python3
"""Real ROS/Nav2 positive control. Artificial map only, NO scored mission.
Tests static cost transfer into both costmaps and update of a graded region.
"""
import argparse,json,os,signal,socket,subprocess,sys,time,select
from pathlib import Path
import numpy as np
from nav2_episode import send
HERE=Path(__file__).resolve().parent

def sample(path,xy):
    with np.load(path,allow_pickle=False) as f:
        a=f['data'];origin=f['origin'];res=float(f['resolution']);i=np.floor((np.asarray(xy)-origin)/res).astype(int)
        x,y=i
        if not (1<=x<a.shape[1]-1 and 1<=y<a.shape[0]-1):raise ValueError('Probe outside sampled map')
        return float(np.median(a[y-1:y+2,x-1:x+2])),float(f['sim_t'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--params',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--domain',type=int,required=True);a=p.parse_args()
    o=a.out.resolve();o.mkdir(parents=True,exist_ok=True)
    for q in o.glob('*.npz'):q.unlink()
    if (o/'paths.jsonl').exists():(o/'paths.jsonl').unlink()
    env={**os.environ,'ROS_DOMAIN_ID':str(a.domain),'NAV2_PROBE_DIR':str(o),'NAV2_MAP_SAMPLE_INTERVAL':'1.0'}
    n=81;res=.25;xy=(np.arange(n)-(n-1)/2)*res;X,Y=np.meshgrid(xy,xy)
    def frame(t,seq,kind='step',grade=65):
        g=np.zeros((n,n),dtype=int);g[(X>=-4)&(X<=-1.5)&(Y>=-4)&(Y<=-1.5)]=grade
        g[(X>=2)&(X<=3.5)&(Y>=2)&(Y<=3.5)]=100
        return dict(kind=kind,pose=[0.,0.,0.],linear=0.,angular=0.,scan=[26.]*181,map_seq=seq,lidar_seq=int(round(t*5)),sim_t=t,risk_map=g.ravel().tolist(),cloud=[],contact={},goal=[4.,-4.],size=n,resolution=res)
    s=None
    with (o/'bridge.log').open('w') as w:
        b=subprocess.Popen(['/usr/bin/python3',str(HERE/'ros_nav2_bridge.py'),'--params',str(a.params),'--log',str(o/'nav2.log')],env=env,stdout=subprocess.PIPE,stderr=w,text=True,start_new_session=True)
        try:
            if not select.select([b.stdout],[],[],35)[0]:raise RuntimeError('Probe bridge startup timed out')
            line=b.stdout.readline().strip();assert line.startswith('BRIDGE_READY:'),line
            s=socket.create_connection(('127.0.0.1',int(line.split(':')[1])),timeout=15)
            st=send(s,frame(0,1,'init'));t0=time.monotonic()
            while not st['goal_accepted']:
                if not st['nav2_process_alive'] or st['goal_status'] is not None or time.monotonic()-t0>120:raise RuntimeError('Probe goal/lifecycle startup failed: '+repr(st))
                time.sleep(.1);st=send(s,{'kind':'poll'})
            for k in range(1,81):
                t=k/10.;st=send(s,frame(t,1 if t<4 else 2,grade=65 if t<4 else 85))
                if not st['nav2_process_alive']:raise RuntimeError('Nav2 died during cost transfer probe')
                time.sleep(.1)
            # More than two samples before and after update, away from inflation and footprint.
            report={}
            for scope in ('global','local'):
                series=[]
                for f in sorted(o.glob(scope+'_*.npz')):
                    try:
                        mid,t=sample(f,(-2.75,-2.75));lethal,_=sample(f,(2.75,2.75));firm,_=sample(f,(-2.75,2.75))
                    except (ValueError,OSError):continue
                    series.append(dict(t=t,grade=mid,lethal=lethal,firm=firm))
                before=[q for q in series if 1.0<=q['t']<=3.5];after=[q for q in series if q['t']>=5.]
                ok=bool(before and after and any(120<q['grade']<200 and q['lethal']>=253 and q['firm']<20 for q in before) and any(190<q['grade']<253 and q['lethal']>=253 and q['firm']<20 for q in after))
                report[scope]=dict(passed=ok,samples=series)
            result=dict(passed=all(x['passed'] for x in report.values()),scope=report,note='Artificial positive control; excluded from navigation statistics.')
            (o/'costmap_probe.json').write_text(json.dumps(result,indent=2))
            if not result['passed']:raise RuntimeError('Graded or lethal transfer/update not demonstrated in BOTH costmaps; inspect costmap_probe.json and nav2 logs. Do not score benchmark.')
            print('Costmap transfer and dynamic-update positive control PASS (global and local)',flush=True)
        finally:
            if s:
                try:send(s,{'kind':'end'})
                except Exception:pass
                s.close()
            try:b.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:os.killpg(b.pid,signal.SIGINT)
                except ProcessLookupError:pass
                try:b.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(b.pid,signal.SIGKILL);b.wait()
if __name__=='__main__':main()
