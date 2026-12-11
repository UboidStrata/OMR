#!/usr/bin/env python3
"""REAL ROS2/Nav2 bridge: map, TF, odom, LaserScan, NavigateToPose, cmd_vel.
Runs with /usr/bin/python3 (ROS Jazzy Python 3.12), separate from PyBullet venv.
Uses localhost line-delimited JSON for the PyBullet driver. Never reads soft-ground truth.
"""
import argparse, json, math, os, socket, subprocess, threading, time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from lifecycle_msgs.msg import State
from geometry_msgs.msg import TransformStamped, Twist, TwistStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import Costmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Header, Float32MultiArray
from sensor_msgs_py import point_cloud2
from rosgraph_msgs.msg import Clock
from builtin_interfaces.msg import Time as RosTime
from sim_clock import SynchronizedClock
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

class Bridge(Node):
    def __init__(self):
        super().__init__('omr_bullet_nav2_bridge')
        self.lock=threading.Lock();self.frame=None;self.goal=None;self.sent=False
        self.probe_dir=Path(os.environ['NAV2_PROBE_DIR']);self.probe_dir.mkdir(parents=True,exist_ok=True)
        self.probe_seq={};self.probe_last={}
        self.probe_path_sub=self.create_subscription(NavPath,'/plan',lambda msg:self.probe_path(msg,'/plan'),10)
        self.clock_sim=SynchronizedClock(initial=1.0)
        self.clock_pub=self.create_publisher(Clock,'/clock',10)
        self.frame_serial=0;self.published_serial=-1
        self.last_scan_seq=-1;self.last_scan_pub=-1.0
        self.nonzero_cmd_counts={topic:0 for topic in ('/cmd_vel_nav','/cmd_vel_smoothed','/cmd_vel')}
        self.last_cmd_by_stage={topic:(0.0,0.0) for topic in self.nonzero_cmd_counts}
        self.action_error_code=None;self.action_error_msg=None
        self.costmap_counts={'global':0,'local':0}
        self.costmap_graded_counts={'global':0,'local':0}
        self.accepted=False;self.finished=None;self.cmd=(0.,0.);self.cmd_at=0.;self.navproc=None
        self.map_pub=self.create_publisher(OccupancyGrid,'/map',QoSProfile(depth=1,
              reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.odom_pub=self.create_publisher(Odometry,'/odom',10)
        self.scan_pub=self.create_publisher(LaserScan,'/scan',10)
        self.cloud_pub=self.create_publisher(PointCloud2,'/terrain_points',10)
        self.contact_pub=self.create_publisher(Float32MultiArray,'/traction_observation',10)
        self.map_generation=-1;self.cloud_messages=0;self.terrain_map_messages=0
        self.cmd_sources={topic:0 for topic in ('/cmd_vel_nav','/cmd_vel_smoothed','/cmd_vel')}
        self.tf=TransformBroadcaster(self);self.stf=StaticTransformBroadcaster(self)
        # Observe Nav2-generated costmaps, not just our input OccupancyGrid publisher.
        self.global_costmap_sub=self.create_subscription(
            Costmap,'/global_costmap/costmap_raw',
            lambda m:self.on_costmap(m,'global'),10)
        self.local_costmap_sub=self.create_subscription(
            Costmap,'/local_costmap/costmap_raw',
            lambda m:self.on_costmap(m,'local'),10)
        # Instrument each stage and obey ONLY the final collision-screened /cmd_vel.
        self.subs=[]
        for topic in self.cmd_sources:
            # Jazzy's entire Nav2 velocity pipeline is configured for UNSTAMPED Twist.
            # Never create simultaneous Twist and TwistStamped subscriptions to one topic.
            self.subs.append(self.create_subscription(
                Twist,topic,lambda m,topic=topic:self.on_stage_cmd(m,topic),10))
        self.action=ActionClient(self,NavigateToPose,'navigate_to_pose')
        # An action server may be discoverable while its lifecycle node is inactive.
        # Wait for Nav2's BT navigator, planner and controller to be ACTIVE first.
        self.lifecycle_names=('planner_server','controller_server','bt_navigator')
        self.lifecycle_clients={name:self.create_client(GetState,'/'+name+'/get_state')
                                for name in self.lifecycle_names}
        self.lifecycle_states={name:'service_unavailable' for name in self.lifecycle_names}
        self.lifecycle_pending={}
        self.last_lifecycle_poll=0.0
        self.create_timer(0.08,self.tick)
        self.last_map=0.;self.map=None
        self.publish_static()
    @staticmethod
    def quat(yaw):return (0.,0.,math.sin(yaw/2.),math.cos(yaw/2.))
    def stamp(self):
        seconds,nanosec=self.clock_sim.stamp_parts()
        m=RosTime();m.sec=seconds;m.nanosec=nanosec
        return m
    def publish_static(self):
        t=TransformStamped();t.header.stamp=self.stamp();t.header.frame_id='map';t.child_frame_id='odom'
        t.transform.rotation.w=1.;self.stf.sendTransform(t)
        l=TransformStamped();l.header.stamp=self.stamp();l.header.frame_id='base_link';l.child_frame_id='laser'
        l.transform.translation.x=0.1;l.transform.translation.z=0.72;l.transform.rotation.w=1.
        self.stf.sendTransform(l)
    def probe_save(self,scope,data,origin,res,width,height):
        import numpy as np
        t=float((self.frame or {}).get('sim_t',0.));n=self.probe_seq.get(scope,0)
        interval=float(os.environ.get('NAV2_MAP_SAMPLE_INTERVAL','5'))
        if n and t<self.probe_last[scope]+interval-1.e-8:return
        self.probe_seq[scope]=n+1;self.probe_last[scope]=t
        dest=self.probe_dir/('%s_%04d.npz'%(scope,n))
        np.savez_compressed(dest,data=np.asarray(data,dtype=np.uint8).reshape(height,width),origin=np.asarray(origin,float),resolution=float(res),sim_t=t)
    def probe_path(self,msg,topic):
        q=dict(topic=topic,sim_t=float((self.frame or {}).get('sim_t',0.)),frame=msg.header.frame_id,xy=[[float(p.pose.position.x),float(p.pose.position.y)] for p in msg.poses])
        with (self.probe_dir/'paths.jsonl').open('a') as f:f.write(json.dumps(q,allow_nan=False)+'\n')
    def on_costmap(self, msg, scope):
        # A positive count proves Nav2 produced a costmap; it does not prove
        # numerically identical objectives to OMR (these algorithms differ).
        data=msg.data
        md=msg.metadata
        self.probe_save(scope,data,(md.origin.position.x,md.origin.position.y),md.resolution,md.size_x,md.size_y)
        graded=sum(0<int(x)<253 for x in data)
        with self.lock:
            self.costmap_counts[scope]+=1
            self.costmap_graded_counts[scope]=graded

    def on_stage_cmd(self, m, topic):
        msg=m.twist if hasattr(m,'twist') else m
        with self.lock:
            self.cmd_sources[topic]+=1
            cmd=(float(msg.linear.x),float(msg.angular.z))
            self.last_cmd_by_stage[topic]=cmd
            if abs(cmd[0])>0.01 or abs(cmd[1])>0.01:
                self.nonzero_cmd_counts[topic]+=1
            if topic == '/cmd_vel':
                self.cmd=cmd
                self.cmd_at=self.clock_sim.seconds
    def ingest(self,obj):
        with self.lock:
            kind=obj.get('kind')
            if kind=='poll':
                # Do not throw away full sensor state with a partial poll packet.
                return
            if kind not in ('init','step'):
                raise ValueError('Unknown bridge message kind: '+repr(kind))
            if kind=='init':
                self.goal=obj['goal'];self.sent=False;self.accepted=False;self.finished=None
                n=int(obj['size']);res=float(obj['resolution']);self.map=(n,res)
                self.cmd=(0.,0.);self.cmd_at=0.0
            else:
                self.clock_sim.episode_time(float(obj['sim_t']))
            self.frame=obj
            self.frame_serial+=1

    def on_goal_response(self,future):
        try:
            gh=future.result()
            with self.lock:self.accepted=bool(gh.accepted)
            if gh.accepted:gh.get_result_async().add_done_callback(self.on_result)
            else:
                with self.lock:
                    self.finished='rejected'
                    state=dict(self.lifecycle_states)
                self.get_logger().error('Nav2 rejected goal even though lifecycle gate passed: %s' % state)
        except Exception as e:
            with self.lock:self.finished='goal_exception:'+str(e)
    def on_result(self,future):
        try:
            answer=future.result();code=answer.status
            v='succeeded' if code==GoalStatus.STATUS_SUCCEEDED else 'failed:'+str(code)
            r=answer.result
            self.action_error_code=getattr(r,'error_code',None)
            self.action_error_msg=getattr(r,'error_msg',None)
        except Exception as e:v='result_exception:'+str(e)
        with self.lock:self.finished=v
    def on_lifecycle_response(self,name,future):
        try:
            state=future.result().current_state
            label=state.label or ('active' if state.id == State.PRIMARY_STATE_ACTIVE else str(state.id))
        except Exception as exc:
            label='error:'+str(exc)
        with self.lock:
            previous=self.lifecycle_states[name]
            self.lifecycle_states[name]=label
        if label != previous:
            self.get_logger().info('Nav2 lifecycle %s: %s -> %s' % (name,previous,label))

    def poll_lifecycle(self):
        now=time.monotonic()
        if now-self.last_lifecycle_poll < 0.5:
            return
        self.last_lifecycle_poll=now
        for name in self.lifecycle_names:
            client=self.lifecycle_clients[name]
            if not client.service_is_ready():
                continue
            previous=self.lifecycle_pending.get(name)
            if previous is not None and not previous.done():
                continue
            future=client.call_async(GetState.Request())
            self.lifecycle_pending[name]=future
            future.add_done_callback(lambda f,name=name:self.on_lifecycle_response(name,f))

    def tick(self):
        # Drive /clock with virtual startup time, then freeze/advance with PyBullet time.
        # The bridge itself stays on wall clock to avoid lifecycle startup deadlocks.
        with self.lock:
            self.clock_sim.heartbeat(time.monotonic())
            stamp=self.stamp()
            clock=Clock();clock.clock=stamp;self.clock_pub.publish(clock)
            frame=self.frame;serial=self.frame_serial
            active=all(self.lifecycle_states[k]=='active' for k in self.lifecycle_names)
            do_send=(frame is not None and self.goal is not None and not self.sent
                     and active and self.map_generation>=0 and self.action.server_is_ready())
            mp=self.map
            if do_send:self.sent=True
        self.poll_lifecycle()
        if frame is None:return
        if serial==self.published_serial and self.clock_sim.episode_started:
            return
        self.published_serial=serial
        x,y,yaw=[float(v) for v in frame['pose']]
        q=self.quat(yaw)
        # TF and odometry are published BEFORE the sensor messages stamped at that time.
        # CollisionMonitor previously extrapolated scan -> base_link into the future.
        tr=TransformStamped();tr.header.stamp=stamp
        tr.header.frame_id='odom';tr.child_frame_id='base_link'
        tr.transform.translation.x=x;tr.transform.translation.y=y
        tr.transform.rotation.x=q[0];tr.transform.rotation.y=q[1]
        tr.transform.rotation.z=q[2];tr.transform.rotation.w=q[3]
        self.tf.sendTransform(tr)
        o=Odometry();o.header.stamp=stamp;o.header.frame_id='odom';o.child_frame_id='base_link'
        o.pose.pose.position.x=x;o.pose.pose.position.y=y
        o.pose.pose.orientation.z=q[2];o.pose.pose.orientation.w=q[3]
        o.twist.twist.linear.x=float(frame['linear']);o.twist.twist.angular.z=float(frame['angular'])
        self.odom_pub.publish(o)
        generation=int(frame.get('map_seq',-1))
        if mp is not None and generation>=0 and generation!=self.map_generation:
            n,res=mp;cost=frame.get('risk_map')
            if cost is None or len(cost)!=n*n or any(not(0<=int(v)<=100) for v in cost):
                self.get_logger().error('Invalid sensor-derived terrain map (no truth map allowed)')
                return
            m=OccupancyGrid();m.header.frame_id='map';m.header.stamp=stamp
            m.info.resolution=res;m.info.width=n;m.info.height=n
            m.info.origin.position.x=-(n-1)*res/2-res/2
            m.info.origin.position.y=-(n-1)*res/2-res/2
            m.info.origin.orientation.w=1.
            m.data=[int(v) for v in cost]
            self.map_pub.publish(m)
            self.probe_save('input',m.data,(m.info.origin.position.x,m.info.origin.position.y),res,n,n)
            self.map_generation=generation;self.terrain_map_messages+=1
        # Publish the *actual* shared laser only when fresh LiDAR exists.
        lidar_seq=int(frame.get('lidar_seq',-1))
        if lidar_seq>=0 and lidar_seq!=self.last_scan_seq:
            self.last_scan_seq=lidar_seq
            s=LaserScan();s.header.stamp=stamp;s.header.frame_id='laser'
            s.angle_min=-math.pi;s.angle_max=math.pi
            s.angle_increment=math.pi/90.0;s.range_min=0.15;s.range_max=25.0
            s.scan_time=0.2;s.time_increment=0.0
            s.ranges=[float(a) for a in frame['scan']]
            if len(s.ranges)!=181:
                self.get_logger().error('Scan has wrong number of beams')
                return
            self.scan_pub.publish(s)
            hd=Header();hd.frame_id='map';hd.stamp=stamp
            cloud=frame.get('cloud') or []
            if cloud:
                self.cloud_pub.publish(point_cloud2.create_cloud_xyz32(hd,cloud))
                self.cloud_messages+=1
        c=frame.get('contact') or {}
        if c:
            msg=Float32MultiArray()
            msg.data=[float(c.get('v_wheel',0.)),float(c.get('slip_ema',0.)),
                      float(bool(c.get('slip_valid',False))),float(c.get('roll',0.)),
                      float(c.get('pitch',0.)),float(c.get('slip_age_s',0.))]
            self.contact_pub.publish(msg)
        if do_send:
            g=NavigateToPose.Goal();g.pose.header.frame_id='map';g.pose.header.stamp=stamp
            g.pose.pose.position.x=float(self.goal[0]);g.pose.pose.position.y=float(self.goal[1])
            g.pose.pose.orientation.w=1.0
            self.action.send_goal_async(g).add_done_callback(self.on_goal_response)

    def snapshot(self):
        with self.lock:
            age=max(0.0,self.clock_sim.seconds-self.cmd_at) if self.cmd_at else None
            # Missing commands are a genuine stop; never bypass collision monitor.
            v,w=self.cmd if age is not None and age<0.8 else (0.0,0.0)
            return dict(cmd=[v,w],cmd_age_sim_s=age,sim_clock_s=self.clock_sim.seconds,
                        action_sent=self.sent,goal_accepted=self.accepted,goal_status=self.finished,
                        nav2_error_code=self.action_error_code,nav2_error_msg=self.action_error_msg,
                        lifecycle_states=dict(self.lifecycle_states),
                        cmd_source_counts=dict(self.cmd_sources),
                        cmd_nonzero_counts=dict(self.nonzero_cmd_counts),
                        stage_last_cmd={k:list(v) for k,v in self.last_cmd_by_stage.items()},
                        terrain_map_messages=self.terrain_map_messages,
                        lidar_3d_cloud_messages=self.cloud_messages,
                        costmap_counts=dict(self.costmap_counts),
                        costmap_graded_counts=dict(self.costmap_graded_counts))

def recvline(f):
    line=f.readline()
    if not line:raise EOFError()
    return json.loads(line)

def main():
    a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=0)
    a.add_argument('--params',required=True);a.add_argument('--log',required=True)
    args=a.parse_args();rclpy.init();b=Bridge()
    t=threading.Thread(target=rclpy.spin,args=(b,),daemon=True);t.start()
    sock=socket.socket();sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    sock.bind(('127.0.0.1',args.port));sock.listen(1);sock.settimeout(120)
    print('BRIDGE_READY:'+str(sock.getsockname()[1]),flush=True)
    navproc=None
    try:
        conn,_=sock.accept();conn.settimeout(15)
        with conn,conn.makefile('rwb',buffering=0) as f:
            while True:
                msg=recvline(f)
                if msg.get('kind')=='end':break
                b.ingest(msg)
                if msg['kind']=='init' and navproc is None:
                    env=os.environ.copy();env['RCUTILS_LOGGING_BUFFERED_STREAM']='1'
                    args_cmd=['ros2','launch','nav2_bringup','navigation_launch.py',
                              'params_file:='+str(args.params),'use_sim_time:=True',
                              'autostart:=True','use_composition:=False', 'log_level:=info']
                    lf=Path(args.log);lf.parent.mkdir(parents=True,exist_ok=True)
                    logfh=lf.open('w',buffering=1)
                    navproc=subprocess.Popen(args_cmd,env=env,stdout=logfh,stderr=subprocess.STDOUT,
                                             start_new_session=True)
                result=b.snapshot();result['nav2_process_alive']=navproc is not None and navproc.poll() is None
                f.write((json.dumps(result,allow_nan=False)+'\n').encode())
    finally:
        if navproc is not None:
            import signal
            try:os.killpg(navproc.pid,signal.SIGINT)
            except ProcessLookupError:pass
            try:navproc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:os.killpg(navproc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            try:logfh.close()
            except Exception:pass
        sock.close();b.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
