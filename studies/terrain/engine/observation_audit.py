"""Passive, deterministic initial-observation and physical contract audit.
Never generates additional sensor samples. Quantization only affects the audit hash.
"""
import hashlib,json,math
import numpy as np

def canonical(o):
    if isinstance(o,np.ndarray):return canonical(o.tolist())
    if isinstance(o,np.generic):return canonical(o.item())
    if isinstance(o,(tuple,list)):return [canonical(x) for x in o]
    if isinstance(o,dict):return {str(k):canonical(v) for k,v in sorted(o.items())}
    if isinstance(o,float):return round(o,7) if math.isfinite(o) else str(o)
    return o

def fingerprint(o):
    return hashlib.sha256(json.dumps(canonical(o),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def install_sensor_audit(cls):
    a={'first':{},'counts':{},'vehicle':{},'commands':{'min_v':0.,'max_v':0.,'max_abs_w':0.,'out_of_envelope':0}}
    orig_init=cls.__init__
    def init(self,*args,**kwargs):
        orig_init(self,*args,**kwargs)
        a['vehicle']={k:canonical(getattr(self,k)) for k in ('mass','wheel_radius','track','max_torque','physics_dt','control_dt','sub','lidar_every','lidar_range')}
        a['vehicle']['initial_pose']=canonical(self.state())
        a['vehicle']['contact_argument']=kwargs.get('terrain_contact_mode')
    cls.__init__=init
    for name in ('lidar','semantic_obs','proprio'):
        orig=getattr(cls,name)
        def wrap(orig,name):
            def f(self,*args,**kwargs):
                x=orig(self,*args,**kwargs)
                a['counts'][name]=a['counts'].get(name,0)+1
                limit=1 if name=='proprio' else 2
                if a['counts'][name]<=limit:
                    a['first'].setdefault(name,[]).append(fingerprint(x))
                return x
            return f
        setattr(cls,name,wrap(orig,name))
    orig_cmd=cls.set_cmd
    def cmd(self,v,w):
        q=a['commands'];v=float(v);w=float(w)
        q['min_v']=min(q['min_v'],v);q['max_v']=max(q['max_v'],v);q['max_abs_w']=max(q['max_abs_w'],abs(w))
        q['out_of_envelope']+=int(v<-.800001 or v>2.000001 or abs(w)>1.300001)
        return orig_cmd(self,v,w)
    cls.set_cmd=cmd
    return a

def compare(a,b):
    return dict(vehicle_match=a['vehicle']==b['vehicle'],initial_sensor_match=bool(a['first'] and a['first']==b['first']),
                envelope_match=a['commands']['out_of_envelope']==b['commands']['out_of_envelope']==0)
