"""Bounded parameter adaptation using the production episode stepping engine.

The core task needs NumPy only. Gymnasium/SB3 are imported by the optional
adapter. Neither actions nor observations expose evaluator terrain truth.
"""
import math
import numpy as np
from .contracts import ParameterRequest, PARAMETER_BOUNDS

OBSERVATION_VERSION="repaired_parameter_history_v2_validity"
TASK_VERSION="bounded_parameters_repaired_v1"
FEATURE_NAMES=("forward_speed","lateral_speed","yaw_rate","slip","slip_valid",
               "roll","pitch","goal_distance","soft_belief","class_uncertainty",
               "observed_fraction","anchor_distance","recovering","remaining_time",
               "risk_weight","switch_margin","commit_age","cooldown")


def world_identities(cases):
    """Split by physical seed families, independent of user-facing case labels.

    Appearances, repeated sensor observations and terrain variants derived from
    one seed must stay in one partition. Keep declared blocks as an additional
    constraint, including for externally supplied cases without layout metadata.
    """
    identities=set()
    for case in cases:
        if "world_block" in case:identities.add(("block",str(case["world_block"])))
        layout=case.get("layout",{})
        seed=layout.get("seed",case.get("seed"))
        if seed is not None:
            identities.add(("seed",str(seed)))
        elif "world_block" not in case:
            raise ValueError("Cases need a physical seed or world_block for split validation")
    return identities


def require_disjoint_worlds(training, evaluation):
    if world_identities(training)&world_identities(evaluation):
        raise ValueError("Evaluation worlds overlap training worlds (including physical seed families)")


def decode_action(action):
    action=np.asarray(action,float)
    if action.shape!=(2,) or not np.isfinite(action).all() or np.any(np.abs(action)>1+1e-6):
        raise ValueError("Expected two normalized parameter actions in [-1,1]")
    values=[round(lo+(float(np.clip(a,-1,1))+1)*.5*(hi-lo),6) for a,(lo,hi) in zip(action,PARAMETER_BOUNDS)]
    return ParameterRequest(*values)


def observation(frame,horizon_s):
    pose=frame["pose"];p=frame["proprio"];s=frame["strategy"];b=frame["belief"];g=frame["recovery"]
    iy,ix=b.xy_to_ij(*pose[:2])
    anchor=1. if g.anchor is None else float(np.linalg.norm(np.asarray(pose[:2])-g.anchor))/8.
    values=[p["v"]/2.,p.get("v_lat",0.)/2.,p.get("yaw_rate",0.)/1.3,p["slip_ema"],
            float(p.get("slip_valid",False)),p["roll"]/math.pi,p["pitch"]/math.pi,
            np.linalg.norm(np.asarray(pose[:2])-s.goal)/80.,b.p_soft[iy,ix],b.p_soft_var[iy,ix],
            float(np.mean(b.n_obs>0)),anchor,float(g.state!="driving"),
            max(0.,1-frame["sim"].time/horizon_s),s.lam_plan/1.4,s.cfg.get("switch_margin_s",3.)/6.,
            max(0.,frame["sim"].time-(s.plan.t_commit if s.plan is not None else 0.))/horizon_s,
            getattr(s,"cooldown",0.)/10.]
    if not np.isfinite(values).all():raise ValueError("Nonfinite deployable observation")
    return np.clip(values,-10,10).astype(np.float32)


class ParameterTask:
    def __init__(self,cases,cfg,*,training_seed=0,horizon_s=160.,interval_s=2.,
                 history=3,energy_coefficient=0.,work_scale_j=None,training_cutoff_s=None,session_factory=None,
                 reward_mode="legacy"):
        if reward_mode not in ("legacy","capped_time"):raise ValueError("Unknown reward mode")
        self.reward_mode=reward_mode
        if cfg.get("information_mode","normal")!="normal":raise ValueError("Learning cannot use privileged information")
        if (not cases or not isinstance(history,int) or isinstance(history,bool) or history<1
                or not math.isfinite(horizon_s) or horizon_s<=0
                or not math.isclose(horizon_s/.1,round(horizon_s/.1))
                or not math.isfinite(interval_s) or interval_s<=0
                or not math.isclose(interval_s/.1,round(interval_s/.1))):
            raise ValueError("Invalid parameter task")
        if (not math.isfinite(energy_coefficient) or energy_coefficient<0
                or (work_scale_j is not None and (not math.isfinite(work_scale_j) or work_scale_j<=0))
                or (energy_coefficient and work_scale_j is None)):
            raise ValueError("Energy reward requires a positive fixed work scale")
        if training_cutoff_s is not None and not 0<training_cutoff_s<horizon_s:
            raise ValueError("Artificial cutoff must precede the mission deadline")
        initial_risk=cfg.get("lam_plan",.7)
        ParameterRequest(initial_risk,cfg.get("switch_margin_s",3.))
        if cfg.get("lam",initial_risk) not in (None,initial_risk):
            raise ValueError("The learning task starts with shared planning and response risk weights")
        self.cases=list(cases);self.cfg=dict(cfg);self.training_seed=training_seed
        self.horizon_s,self.interval_s,self.history=horizon_s,interval_s,history
        self.energy_coefficient,self.work_scale_j=energy_coefficient,work_scale_j
        self.training_cutoff_s=training_cutoff_s;self.session_factory=session_factory
        self.session=None;self.index=0;self.frames=[];self.pending=None;self.finished=True
        self.resume_index=None

    @property
    def shape(self):return (self.history*len(FEATURE_NAMES),)

    def reset(self,seed=None):
        self.close()
        if seed is not None:
            self.training_seed=int(seed);self.index=0
        if self.resume_index is not None:
            self.index=self.resume_index;self.resume_index=None
        case=self.cases[(self.index+self.training_seed)%len(self.cases)];self.index+=1
        self.current_case=case
        if self.session_factory is None:
            from .calibration import make_world
            from .runner import EpisodeSession
            terrain,_=make_world(case)
            self.session=EpisodeSession(terrain,seed=case["sensor_seed"],cfg=self.cfg,horizon_s=self.horizon_s)
        else:self.session=self.session_factory(case,self.cfg,self.horizon_s)
        self.finished=False;self.pending=None;self.episode_return=0.;self.episode_steps=0
        first=observation(self.session.frame,self.horizon_s)
        self.frames=[np.zeros_like(first) for _ in range(self.history-1)]+[first]
        return np.concatenate(self.frames),dict(observation_version=OBSERVATION_VERSION)

    def step(self,action):
        if self.finished or self.session is None:raise RuntimeError("Reset before stepping")
        request=decode_action(action);frame=self.session.frame;s=frame["strategy"]
        self.pending=request
        applied=False
        if frame["recovery"].state=="driving":
            current=ParameterRequest(float(s.lam_plan),float(s.cfg.get("switch_margin_s",3.)))
            requested=np.array([request.risk_weight,request.switch_margin_s])
            current_values=np.array([current.risk_weight,current.switch_margin_s])
            limited=current_values+np.clip(requested-current_values,[-.35,-1.5],[.35,1.5])
            effective=ParameterRequest(*limited)
            applied=effective.apply(s,frame["recovery"].state)
        before_t=self.session.sim.time;before_work=self.session.sim.work.positive_j
        before_versions=s.plan_version
        for _ in range(int(round(self.interval_s/.1))):
            last_frame=self.session.frame
            self.session.tick()
            if self.session.done:break
            if self.training_cutoff_s is not None and self.session.sim.time>=self.training_cutoff_s-1e-9:break
        after_t=self.session.sim.time
        work=self.session.sim.work.positive_j-before_work
        terminal=self.session.done
        truncated=bool(not terminal and self.training_cutoff_s is not None and after_t>=self.training_cutoff_s-1e-9)
        final=self.session.outcome[0] if terminal else None
        components=dict(time=-(after_t-before_t)/self.horizon_s,
                        route_change=-.01*max(0,s.plan_version-before_versions),
                        energy=-self.energy_coefficient*work/self.work_scale_j if self.energy_coefficient else 0.,
                        outcome=(10. if final["safe_success"] else -10.) if terminal else 0.)
        if self.reward_mode=="capped_time" and terminal and not final["safe_success"]:
            components["time"]-=max(0.,self.horizon_s-after_t)/self.horizon_s
        reward=sum(components.values())
        self.episode_return+=reward;self.episode_steps+=1
        projection=self.session.frame if not terminal else getattr(self.session,"terminal_frame",None)
        if projection is None:
            # Compatibility for simple external session adapters. Production
            # EpisodeSession supplies fresh terminal proprioception as well.
            projection={**last_frame,"pose":self.session.sim.state()}
        self.frames=(self.frames+[observation(projection,self.horizon_s)])[-self.history:]
        self.finished=terminal or truncated
        info=dict(parameter_applied=applied,requested=[request.risk_weight,request.switch_margin_s],
                  effective=[s.lam_plan,s.cfg.get("switch_margin_s",3.)],
                  simulation_s=after_t,positive_work_increment_j=work,case=self.current_case,
                  reward_components=components)
        if self.finished:info.update(episode_return=self.episode_return,episode_decisions=self.episode_steps)
        if final is not None:info["result"]=final
        return np.concatenate(self.frames),float(reward),terminal,truncated,info

    def close(self):
        if self.session is not None:
            self.session.close();self.session=None
        self.finished=True


def gym_environment(task):
    import gymnasium as gym
    class ParameterEnv(gym.Env):
        metadata={"render_modes":[]}
        def __init__(self):
            self.action_space=gym.spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
            self.observation_space=gym.spaces.Box(-10.,10.,shape=task.shape,dtype=np.float32)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            return task.reset(seed=seed)
        def step(self,action):return task.step(action)
        def close(self):task.close()
    return ParameterEnv()
