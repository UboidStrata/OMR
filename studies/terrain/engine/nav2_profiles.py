"""Eight predeclared Nav2 variants; two families are frozen on seen development cases."""
import copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE/'nav2'/'archived_jazzy.yaml'

def profile(frontend,soft_cost,hard_contact=False,hard_semantic=False,speed=2.):
    return dict(frontend=frontend,soft_cost=soft_cost,unknown_cost=20.,hard_contact=hard_contact,hard_semantic=hard_semantic,desired_speed=speed)

BANK={
 'nav2_ind_graded':profile('independent',85.),
 'nav2_ind_severe_lethal':profile('independent',95.,True),
 'nav2_ind_soft_lethal':profile('independent',85.,True,True),
 'nav2_ind_slow':profile('independent',95.,True,speed=1.5),
 'nav2_shared_graded':profile('shared',85.),
 'nav2_shared_severe_lethal':profile('shared',95.,True),
 'nav2_shared_soft_lethal':profile('shared',85.,True,True),
 'nav2_shared_slow':profile('shared',95.,True,speed=1.5),
}

def params(p):
    import yaml
    d=yaml.safe_load(BASE.read_text())
    ctl=d['controller_server']['ros__parameters'];ctl['FollowPath']['desired_linear_vel']=float(p['desired_speed']);ctl['controller_frequency']=10.
    # Preserve known-good Jazzy RPP and full collision checking.
    assert ctl['FollowPath']['use_rotate_to_heading'] is False and ctl['FollowPath']['use_collision_detection']
    sm=d['velocity_smoother']['ros__parameters'];sm['max_velocity']=[2.,0.,1.3];sm['min_velocity']=[-.8,0.,-1.3]
    for k in ('local_costmap','global_costmap'):
        c=d[k][k]['ros__parameters'];assert c['trinary_costmap'] is False and c['lethal_cost_threshold']==100
        assert c['update_frequency']==5.0
        c['always_send_full_costmap']=True
    cm=d['collision_monitor']['ros__parameters'];assert cm['enabled'] and cm['cmd_vel_out_topic']=='cmd_vel'
    # The same simulator goal tolerance is authoritative; Nav2 keeps its stricter native 1.4 m checker.
    return d

def dump_params(p,path):
    import yaml
    Path(path).write_text(yaml.safe_dump(params(p),sort_keys=False))
