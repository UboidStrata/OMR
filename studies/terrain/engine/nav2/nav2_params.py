#!/usr/bin/env python3
"""Create Nav2 Jazzy params from its *installed* upstream example, not a fake controller.
Runs with the ROS system Python (/usr/bin/python3) after sourcing ROS Jazzy.
"""
import argparse
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory

def create(path):
    source=Path(get_package_share_directory('nav2_bringup'))/'params'/'nav2_params.yaml'
    d=yaml.safe_load(source.read_text())
    def rp(name):return d[name]['ros__parameters']
    for section in d.values():
        if isinstance(section,dict) and 'ros__parameters' in section:
            section['ros__parameters']['use_sim_time']=True
    bt=rp('bt_navigator');bt.update(global_frame='map',robot_base_frame='base_link',odom_topic='/odom')
    ctl=rp('controller_server')
    ctl.update(controller_frequency=10.0, min_y_velocity_threshold=0.001, failure_tolerance=0.4)
    # Pose progress is appropriate for skid-steer turns; still fails truly stationary motion.
    # Predeclare parameters on development worlds; NEVER tune on held-out cases.
    ctl['progress_checker']={'plugin':'nav2_controller::PoseProgressChecker',
         'required_movement_radius':0.25,'required_movement_angle':0.30,
         'movement_time_allowance':20.0}
    ctl['general_goal_checker'].update(xy_goal_tolerance=1.4,yaw_goal_tolerance=3.14)
    ctl['FollowPath']={
      'plugin':'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController',
      'desired_linear_vel':1.2,'lookahead_dist':1.5,'min_lookahead_dist':0.8,
      'max_lookahead_dist':2.5,'lookahead_time':1.2,
      'use_velocity_scaled_lookahead_dist':True,'use_collision_detection':True,
      'max_allowed_time_to_collision_up_to_carrot':1.0,'min_approach_linear_velocity':0.1,
      'rotate_to_heading_angular_vel':0.9,'use_rotate_to_heading':True,
      'regulated_linear_scaling_min_radius':0.9,'regulated_linear_scaling_min_speed':0.3,
      'use_regulated_linear_velocity_scaling':True,
      'max_robot_pose_search_dist':20.0,'transform_tolerance':0.5
    }
    footprint='[[0.49, 0.35], [0.49, -0.35], [-0.49, -0.35], [-0.49, 0.35]]'
    for key in ('local_costmap','global_costmap'):
        c=d[key][key]['ros__parameters']
        c.update(use_sim_time=True,robot_base_frame='base_link',robot_radius=0.52,footprint=footprint,
                 resolution=0.10,update_frequency=5.0,publish_frequency=2.0,
                 transform_tolerance=0.5,track_unknown_space=False)
        c['plugins']=(['terrain_layer','obstacle_layer','inflation_layer'] if key=='local_costmap' else
                      ['static_layer','obstacle_layer','inflation_layer'])
        # A genuinely informed Nav2 comparator: same sensor-derived terrain beliefs
        # on BOTH local and global costmaps, not an all-free synthetic world.
        c.update(trinary_costmap=False,lethal_cost_threshold=100)
        c['obstacle_layer']={
          'plugin':'nav2_costmap_2d::ObstacleLayer','enabled':True,
          'observation_sources':'scan',
          'scan':{'topic':'/scan','data_type':'LaserScan','clearing':True,'marking':True,
                  'raytrace_min_range':0.0,'raytrace_max_range':25.0,
                  'obstacle_min_range':0.0,'obstacle_max_range':22.0,'max_obstacle_height':4.0}
        }
        c['inflation_layer']={'plugin':'nav2_costmap_2d::InflationLayer',
                              'inflation_radius':0.75,'cost_scaling_factor':3.0}
        if key=='global_costmap':
            c['static_layer']={'plugin':'nav2_costmap_2d::StaticLayer',
                                'map_topic':'/map','map_subscribe_transient_local':True,
                                'resize_master':True}
            c.update(global_frame='map',rolling_window=False,width=81,height=81)
        else:
            c['terrain_layer']={'plugin':'nav2_costmap_2d::StaticLayer',
                                  'map_topic':'/map','map_subscribe_transient_local':True,
                                  'resize_master':False}
            c.update(global_frame='odom',rolling_window=True,width=12,height=12)
    pp=rp('planner_server');pp.update(expected_planner_frequency=2.0)
    pp['GridBased'].update(use_astar=True,allow_unknown=False,tolerance=1.4)
    # Keep Jazzy cmd_vel types consistent through controller -> smoother -> collision monitor.
    for name in ('controller_server','velocity_smoother','collision_monitor','behavior_server'):
        if name in d:
            rp(name)['enable_stamped_cmd_vel']=False
    sm=rp('velocity_smoother')
    sm.update(smoothing_frequency=10.0,feedback='OPEN_LOOP',
              max_velocity=[1.8,0.0,1.2],min_velocity=[-0.6,0.0,-1.2],
              max_accel=[2.0,0.0,3.0],max_decel=[-3.0,0.0,-4.0],velocity_timeout=0.6)
    # Keep Nav2 CollisionMonitor active; its scan is projected only from the shared 3-D LiDAR cloud.
    if 'collision_monitor' in d:
        rp('collision_monitor').update(enabled=True,base_frame_id='base_link',
                                        odom_frame_id='odom',cmd_vel_in_topic='cmd_vel_smoothed',
                                        cmd_vel_out_topic='cmd_vel',
                                        # Disable latency-dependent shift of an already stamped scan.
                                        # Keep collision filtering and stop polygons fully active.
                                        base_shift_correction=False,
                                        transform_tolerance=0.4,source_timeout=0.6)
        if isinstance(rp('collision_monitor').get('scan'),dict):
            rp('collision_monitor')['scan']['source_timeout']=0.6
    # Explicit one-message type on all path legs: Jazzy's default Twist.
    # Diagnose changes to the installed Nav2 example instead of silently changing types.
    for name in ('controller_server','velocity_smoother','collision_monitor','behavior_server'):
        if name in d:
            assert rp(name)['enable_stamped_cmd_vel'] is False
    assert ctl['progress_checker']['plugin']=='nav2_controller::PoseProgressChecker'
    assert rp('collision_monitor')['enabled'] is True
    out=Path(path);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(yaml.safe_dump(d,sort_keys=False))
    print('Nav2 parameter file:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');create(p.parse_args().output)
