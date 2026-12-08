"""Read-only AVLite interchange, independent of AVLite and native physics.

OMR owns simulation time and actuation. These packets expose a planar display
projection, never terrain truth or fabricated LiDAR. Acquisition timestamps
remain separate when a post-step pose accompanies a pre-step speed sample.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gzip
import json
import math
from pathlib import Path
import sys

PROTOCOL = 'omr_avlite_observation_v1'


def observer_arguments(parser):
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--trace',help='Native diagnostic .jsonl[.gz] or observation stream')
    inputs.add_argument('--live',action='store_true',help='Observe native OMR with this same Python environment')
    inputs.add_argument('--native-python',help='Optional interpreter override for an explicit cross-environment comparison')
    inputs.add_argument('--check-api',action='store_true',help='Check installed AVLite models and AppStrategy without running physics')
    parser.add_argument('--config');parser.add_argument('--seed',type=int,default=330000)
    parser.add_argument('--case-file',help='Exact exported stack-comparison case; native sensing/control remain in OMR')
    parser.add_argument('--kind',default='feshfesh');parser.add_argument('--strategy',default='omr')
    parser.add_argument('--horizon',type=float,default=160.);parser.add_argument('--every',type=int,default=5)
    parser.add_argument('--headless',action='store_true',help='Validate model conversion without opening a window')


def native_command(args, root):
    """Keep the venv entry point intact; resolving its symlink loses the venv.

    A separate process retains native output handling and lifecycle ownership,
    while --live uses the exact interpreter that launched the observer.
    """
    interpreter=Path(args.native_python or sys.executable).expanduser().absolute()
    command=[str(interpreter),str(Path(root)/'scripts/avlite_stream.py'),
             '--kind',args.kind,'--seed',str(args.seed),'--horizon',str(args.horizon),
             '--every',str(args.every),'--strategy',args.strategy]
    if args.config:command+=['--config',str(Path(args.config).expanduser().resolve())]
    if getattr(args,'case_file',None):command+=['--case-file',str(Path(args.case_file).expanduser().resolve())]
    return command


@dataclass(frozen=True)
class Observation:
    time_s: float
    x: float
    y: float
    theta: float
    speed_m_s: float
    speed_time_s: float
    linear_command_m_s: float
    angular_command_rad_s: float
    command_time_s: float
    path_xy: tuple = ()
    event: str | None = None

    def __post_init__(self):
        for name in ('time_s','x','y','theta','speed_m_s','speed_time_s',
                     'linear_command_m_s','angular_command_rad_s','command_time_s'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite numeric data')
        if not 0 <= self.speed_time_s <= self.time_s or not 0 <= self.command_time_s <= self.time_s:
            raise ValueError('Acquisition timestamps must precede or equal pose time')
        if len(self.path_xy)>256 or any(len(p)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in p) for p in self.path_xy):
            raise ValueError('path_xy must contain at most 256 finite XY pairs')
        if self.event is not None and not isinstance(self.event,str):
            raise ValueError('event must be text or null')

    def packet(self):
        return dict(protocol=PROTOCOL,type='observation',**asdict(self))

    @classmethod
    def from_packet(cls,packet):
        if packet.get('protocol')!=PROTOCOL or packet.get('type')!='observation':
            raise ValueError('Unsupported observation protocol')
        fields={k:v for k,v in packet.items() if k not in ('protocol','type')}
        fields['path_xy']=tuple(tuple(p) for p in fields.get('path_xy',()))
        return cls(**fields)


def from_diagnostic(row):
    """Replay the synchronized pre-decision sample from a native trace.

    Older diagnostic traces record post XY without post yaw. Combining those
    with pre yaw would invent a pose, so replay deliberately uses pre_pose.
    """
    x,y,theta=row['pre_pose'];t=row['pre_t']
    v,w=row['final_command']
    return Observation(t,x,y,theta,row['proprio']['v'],t,v,w,t,event=row.get('event'))


def observations(path):
    """Stream plain/gzip diagnostic JSONL or exported observation packets."""
    path=Path(path);opener=gzip.open if path.suffix=='.gz' else open
    previous=-1.
    count=0
    with opener(path,'rt',encoding='utf-8') as stream:
        for line_number,line in enumerate(stream,1):
            if not line.strip():continue
            row=json.loads(line)
            if row.get('protocol')==PROTOCOL:
                if row.get('type')!='observation':continue
                value=Observation.from_packet(row)
            else:
                try:value=from_diagnostic(row)
                except (KeyError,TypeError,ValueError) as error:
                    raise ValueError(f'{path}:{line_number}: expected a diagnostic JSONL row') from error
            if value.time_s<=previous:raise ValueError('Observation times must increase strictly')
            previous=value.time_s;count+=1
            yield value
    if not count:raise ValueError('No observations in input')


def to_avlite(value):
    """Project into AVLite models in the combined base environment.

    The returned command is an observation of OMR actuation. It must never be
    fed back as an Ackermann command or applied to the native simulator again.
    """
    from avlite.c10_perception.c11_perception_model import EgoState,AgentType
    from avlite.c30_control.c31_control_model import DiffDriveControlCommand
    ego=EgoState(x=value.x,y=value.y,theta=value.theta,velocity=value.speed_m_s,
                 agent_type=AgentType.DIFF_DRIVE)
    command=DiffDriveControlCommand(linear=value.linear_command_m_s,angular=value.angular_command_rad_s)
    return ego,command
