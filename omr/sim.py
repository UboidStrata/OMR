"""
PyBullet software-in-the-loop off-road world.

  * terrain  : heightfield built from terrain.Terrain, textured for the camera
  * vehicle  : Clearpath-Husky-class skid-steer UGV (pybullet_data husky.urdf) with a
               sensor mast / payload on top
  * sensors  : 3D LiDAR (ray casting), appearance/semantic sensor (camera-based terrain
               classifier abstraction with range-dependent confusion), IMU, wheel odometry
               (slip), RGB camera (software rasteriser, no GPU needed)
  * terrain interaction : soft sand = velocity-dependent drag + reduced wheel friction,
               so the wheels spin while the hull slows (the slip the robot can feel)
  * failure detection : stuck, rollover, off-map, and ground-truth safety violations

The robot never reads terrain.soft / terrain.H directly; it only gets what the sensors
return. The ground truth is used by the sensor models and by the evaluation.
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
from .native_output import startup_output
with startup_output("import"):
    import pybullet as p
import pybullet_data
from PIL import Image

from .terrain import Terrain, appearance_texture
from .energy import MechanicalWork
from .instrumentation import timed, span

G = 9.81


def yaw_to_quat(yaw):
    return p.getQuaternionFromEuler([0, 0, yaw])


class SemanticSensor:
    """Camera-based terrain-class sensor abstraction.
    P(report 'soft' | truly soft, range r)  = p_tp(r): high near, poor far (sand looks like firm
    ground once texture is lost), P(report 'soft' | firm) = p_fp. Each report carries an
    evidence weight that the belief uses; repeated far views of the same cell are nearly
    uninformative, which mirrors real classifiers whose errors are viewpoint-correlated."""

    def __init__(self, rng, fov_deg=100.0, max_range=20.0, p_fp=0.08):
        self.rng, self.fov, self.max_range, self.p_fp = rng, math.radians(fov_deg), max_range, p_fp

    def p_tp(self, r):
        return 0.92 - 0.72 * np.clip((r - 3.0) / 10.0, 0, 1)      # 0.92 at <=3 m -> 0.20 at >=13 m

    def weight(self, r):
        return np.where(r < 5.0, 1.0, np.where(r < 10.0, 0.5, 0.15))

    def observe(self, pts_world, origin, yaw, terrain: Terrain):
        """pts_world: lidar hit points (M,3). Returns (iy, ix, label_soft, weight) for the
        visible terrain cells inside the camera frustum."""
        if len(pts_world) == 0:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
        d = pts_world[:, :2] - origin[None, :2]
        r = np.hypot(d[:, 0], d[:, 1])
        ang = np.arctan2(d[:, 1], d[:, 0]) - yaw
        ang = (ang + np.pi) % (2 * np.pi) - np.pi
        vis = (np.abs(ang) < self.fov / 2) & (r < self.max_range) & (r > 0.5)
        iy, ix = terrain.xy_to_ij(pts_world[vis, 0], pts_world[vis, 1])
        # one report per cell per frame
        key = iy * terrain.N + ix
        _, first = np.unique(key, return_index=True)
        iy, ix, r = iy[first], ix[first], r[vis][first]
        truly_soft = (terrain.soft[iy, ix] > 0.35) & (~terrain.hidden[iy, ix])
        p_soft = np.where(truly_soft, self.p_tp(r), self.p_fp)
        label = (self.rng.random(len(r)) < p_soft).astype(float)
        return iy, ix, label, self.weight(r)


class OffroadSim:
    def __init__(self, terrain: Terrain, seed=0, physics_hz=120, control_hz=10, lidar_hz=5,
                 lidar_channels=16, lidar_az_step_deg=2.0, lidar_range=25.0, with_texture=True, energy_model=None,
                 terrain_contact_mode="center", record_body_contacts=False, relative_stuck_speed=False):
        if terrain_contact_mode not in ("center","wheels"):
            raise ValueError("Unknown terrain contact mode")
        self.terrain_contact_mode=terrain_contact_mode
        self.max_contact_soft=0.
        self.wheel_soft={}
        self.texture_enabled=False
        self.t = terrain
        self.rng = np.random.default_rng(seed)
        self.physics_dt = 1.0 / physics_hz
        self.control_dt = 1.0 / control_hz
        self.sub = int(round(physics_hz / control_hz))
        self.lidar_every = int(round(control_hz / lidar_hz))
        self.lidar_range = lidar_range
        self.semantic = SemanticSensor(self.rng)
        self.time = 0.0
        self.k_step = 0
        self.cid = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -G)
        p.setPhysicsEngineParameter(fixedTimeStep=self.physics_dt, numSolverIterations=30)
        self._build_terrain(with_texture)
        self._build_vehicle()
        self.body_contacts = None
        if record_body_contacts:
            from .escape import BodyContacts
            self.body_contacts = BodyContacts(self.left + self.right)
            self.body_contacts.initial_contact = bool(self.body_contacts.links(self._terrain_contacts()))
        self._lidar_dirs(lidar_channels, lidar_az_step_deg)
        # Terrain is fixed for the episode. Evaluator-only truth masks are copied
        # once instead of being rebuilt over the whole grid at every control tick.
        # No policy or sensor reads them.
        self._truth_lethal = terrain.lethal.copy()
        self._truth_hazard = terrain.hazard.copy()
        self.work = MechanicalWork(electrical_model=energy_model)
        self._wheel_velocity = tuple(s[1] for s in p.getJointStates(self.robot, self.left + self.right))
        self.v_cmd, self.w_cmd = 0.0, 0.0
        self.stuck_timer = 0.0
        self.relative_stuck_speed = relative_stuck_speed
        self.last_soft = -1.0
        self.failure = None
        self.violations = 0
        self.hazard_time = 0.0
        self.max_roll = 0.0
        self.slip_ema = 0.0

    # ------------------------------------------------------------------ world
    def _build_terrain(self, with_texture):
        t = self.t
        N, res = t.N, t.res
        H = t.H.astype(np.float32)
        # PyBullet heightfield: data index = x + y*cols (verified empirically in _calibrate)
        data = H.ravel(order="C").tolist()
        shape = p.createCollisionShape(shapeType=p.GEOM_HEIGHTFIELD, meshScale=[res, res, 1.0],
                                       heightfieldTextureScaling=(N - 1) / 2.0,
                                       heightfieldData=data, numHeightfieldRows=N, numHeightfieldColumns=N)
        self.terrain_id = p.createMultiBody(0, shape)
        # Bullet centres the heightfield vertically on (min+max)/2; shift so the ground truth matches
        p.resetBasePositionAndOrientation(self.terrain_id, [0, 0, (H.min() + H.max()) / 2.0], [0, 0, 0, 1])
        p.changeDynamics(self.terrain_id, -1, lateralFriction=1.0, restitution=0.0)
        self.z_offset = 0.0
        self._calibrate()
        if with_texture:
            img = appearance_texture(t, upsample=4)
            # Native load copies the texture; a private file prevents same-seed
            # parallel runs from overwriting one another's image.
            with tempfile.NamedTemporaryFile(prefix="omr_tex_",suffix=".png",delete=False) as tmp:
                self.tex_path=tmp.name
                Image.fromarray(img).save(tmp,format="PNG")
            try:
                tex = p.loadTexture(self.tex_path)
            finally:
                os.unlink(self.tex_path)
            if tex<0:
                raise RuntimeError("Terrain texture loading failed")
            p.changeVisualShape(self.terrain_id, -1, rgbaColor=[1, 1, 1, 1], textureUniqueId=tex)
            self.texture_enabled=True

    def _calibrate(self):
        """Check the heightfield against the ground-truth array at a few points and fix the
        vertical offset (and detect a transposed layout)."""
        t = self.t
        pts = [(-20.0, 7.0), (12.0, -15.0), (5.0, 22.0), (-3.0, -4.0), (25.0, 3.0)]
        errs_ok, errs_T = [], []
        for x, y in pts:
            hit = p.rayTest([x, y, 50.0], [x, y, -50.0])[0]
            z = hit[3][2] if hit[0] == self.terrain_id else np.nan
            errs_ok.append(z - float(t.height_at(x, y)))
            errs_T.append(z - float(t.height_at(y, x)))
        e_ok, e_T = np.nanstd(errs_ok), np.nanstd(errs_T)
        self.layout_transposed = bool(e_T < e_ok)
        off = float(np.nanmean(errs_T if self.layout_transposed else errs_ok))
        pos, orn = p.getBasePositionAndOrientation(self.terrain_id)
        p.resetBasePositionAndOrientation(self.terrain_id, [pos[0], pos[1], pos[2] - off], orn)
        self.calib_residual = float(min(e_ok, e_T))

    def ground_z(self, x, y):
        hit = p.rayTest([x, y, 60.0], [x, y, -60.0])[0]
        return hit[3][2]

    def _build_vehicle(self):
        t = self.t
        x, y, yaw = t.start
        z = self.ground_z(x, y) + 0.25
        urdf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "husky", "husky_payload.urdf")
        with startup_output("Husky URDF"):
            self.robot = p.loadURDF(urdf, [x, y, z], yaw_to_quat(yaw), flags=p.URDF_MERGE_FIXED_LINKS)
        self.wheels = []
        for j in range(p.getNumJoints(self.robot)):
            info = p.getJointInfo(self.robot, j)
            name = info[1].decode()
            if "wheel" in name:
                self.wheels.append((j, name))
        self.left = [j for j, n in self.wheels if "left" in n]
        self.right = [j for j, n in self.wheels if "right" in n]
        self.wheel_radius = 0.17775
        self.track = 0.555 * 1.60          # effective skid-steer track (ICR offset), calibrated
        self.max_torque = 40.0
        self.mass = sum(p.getDynamicsInfo(self.robot, j)[0] for j in range(-1, p.getNumJoints(self.robot)))
        self.set_friction(0.9)
        for j in self.left + self.right:
            # tyres: lower friction across the wheel (local y = axle) than along it, so skid-steer turns work
            p.changeDynamics(self.robot, j, rollingFriction=0.003, spinningFriction=0.003,
                             anisotropicFriction=[1.0, 0.3, 1.0])
        p.setJointMotorControlArray(self.robot, self.left + self.right, p.VELOCITY_CONTROL,
                                    targetVelocities=[0] * 4, forces=[0] * 4)
        for _ in range(60):           # settle
            p.stepSimulation()

    def set_friction(self, mu):
        for j in self.left + self.right:
            p.changeDynamics(self.robot, j, lateralFriction=mu)
        self.mu = mu

    def _lidar_dirs(self, channels, az_step):
        el = np.radians(np.linspace(-26.0, 4.0, channels))
        az = np.radians(np.arange(-100.0, 100.0 + 1e-6, az_step))
        EL, AZ = np.meshgrid(el, az, indexing="ij")
        self.dirs_body = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], -1).reshape(-1, 3)
        self.sensor_offset = np.array([0.1, 0.0, 0.72])

    # ------------------------------------------------------------------ state
    def pose(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        roll, pitch, yaw = p.getEulerFromQuaternion(orn)
        return np.array(pos), np.array([roll, pitch, yaw]), orn

    def state(self):
        pos, rpy, _ = self.pose()
        return float(pos[0]), float(pos[1]), float(rpy[2])

    def body_velocity(self):
        v, w = p.getBaseVelocity(self.robot)
        pos, rpy, _ = self.pose()
        yaw = rpy[2]
        vf = v[0] * math.cos(yaw) + v[1] * math.sin(yaw)
        vl = -v[0] * math.sin(yaw) + v[1] * math.cos(yaw)
        return vf, vl, w[2]

    # ------------------------------------------------------------------ sensors
    @timed("sensor.lidar")
    def lidar(self):
        with span('sensor.lidar.transform'):
            pos, rpy, orn = self.pose()
            R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
            origin = pos + R @ self.sensor_offset
            dirs = self.dirs_body @ R.T
            to = origin[None, :] + dirs * self.lidar_range
        with span('sensor.lidar.native_batch'):
            res = p.rayTestBatch(np.repeat(origin[None, :], len(to), 0).tolist(), to.tolist())
        with span('sensor.lidar.filter_noise'):
            hits = np.array([r[0] for r in res])
            frac = np.array([r[2] for r in res])
            ok = (hits == self.terrain_id)
            rng = frac[ok] * self.lidar_range
            rng_noisy = rng + self.rng.normal(0, 0.02 + 0.004 * rng)
            pts = origin[None, :] + dirs[ok] * rng_noisy[:, None]
            return pts, origin

    def nearfield_lidar(self):
        """Supplementary short-range geometry rays from the simulated mast."""
        if not hasattr(self, "nearfield_dirs"):
            elevation, azimuth = np.meshgrid(np.radians(np.arange(-78., -17., 4.)),
                                            np.radians(np.arange(0., 360., 5.)))
            self.nearfield_dirs = np.column_stack((
                (np.cos(elevation)*np.cos(azimuth)).ravel(),
                (np.cos(elevation)*np.sin(azimuth)).ravel(), np.sin(elevation).ravel()))
        pos, _, orn = self.pose()
        rotation = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        origin = pos + rotation @ self.sensor_offset
        ends = origin + 4.*(self.nearfield_dirs @ rotation.T)
        hits = p.rayTestBatch(np.broadcast_to(origin, ends.shape).tolist(), ends.tolist())
        # A self hit or a miss does not supply ground evidence. This separate
        # geometry channel does not consume the seed-driven perception RNG.
        points = np.asarray([hit[3] for hit in hits if hit[0] == self.terrain_id], float)
        return points.reshape(-1, 3), origin

    @timed("sensor.semantic")
    def semantic_obs(self, pts, origin):
        yaw = self.state()[2]
        return self.semantic.observe(pts, origin, yaw, self.t)

    @timed("sensor.proprioception")
    def proprio(self):
        """Wheel odometry + IMU: forward speed, wheel speed, slip ratio, roll, pitch, rates."""
        vf, vl, wz = self.body_velocity()
        js = p.getJointStates(self.robot, self.left + self.right)
        w_wheel = np.mean([s[1] for s in js])
        v_wheel = w_wheel * self.wheel_radius
        slip = 0.0
        if abs(v_wheel) > 0.25:
            slip = float(np.clip(1.0 - vf / v_wheel, 0.0, 1.0))
        slip_valid=abs(v_wheel)>.25
        if slip_valid:self._last_valid_slip_s=self.time
        self.slip_age_s=max(0.,self.time-getattr(self,"_last_valid_slip_s",0.))
        self.slip_ema = 0.7 * self.slip_ema + 0.3 * slip
        pos, rpy, _ = self.pose()
        noise = self.rng.normal(0, 0.005, 3)
        return dict(v=vf + self.rng.normal(0, 0.02), v_wheel=v_wheel, slip=slip, slip_ema=self.slip_ema,
                    slip_valid=slip_valid,slip_age_s=self.slip_age_s,
                    roll=rpy[0] + noise[0], pitch=rpy[1] + noise[1], yaw_rate=wz + noise[2],
                    v_lat=vl)

    @timed("render.camera")
    def camera(self, width=320, height=240, mode="onboard", target=None):
        pos, rpy, orn = self.pose()
        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        if mode == "onboard":
            eye = pos + R @ np.array([0.25, 0.0, 0.75])
            at = eye + R @ np.array([3.0, 0.0, -0.6])
            up = R @ np.array([0, 0, 1.0])
            fov = 80
        else:  # chase
            yaw = rpy[2]
            eye = pos + np.array([-6.0 * math.cos(yaw), -6.0 * math.sin(yaw), 3.5])
            at = pos + np.array([2.0 * math.cos(yaw), 2.0 * math.sin(yaw), 0.3])
            up = np.array([0, 0, 1.0])
            fov = 60
        view = p.computeViewMatrix(eye.tolist(), at.tolist(), up.tolist())
        proj = p.computeProjectionMatrixFOV(fov, width / height, 0.1, 80.0)
        _, _, rgb, depth, seg = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER,
                                                 flags=p.ER_NO_SEGMENTATION_MASK)
        rgb = np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)
        return rgb

    # ------------------------------------------------------------------ control + physics
    def set_cmd(self, v, w):
        self.v_cmd, self.w_cmd = float(v), float(w)
        wl = (v - w * self.track / 2) / self.wheel_radius
        wr = (v + w * self.track / 2) / self.wheel_radius
        p.setJointMotorControlArray(self.robot, self.left, p.VELOCITY_CONTROL,
                                    targetVelocities=[wl] * len(self.left), forces=[self.max_torque] * len(self.left))
        p.setJointMotorControlArray(self.robot, self.right, p.VELOCITY_CONTROL,
                                    targetVelocities=[wr] * len(self.right), forces=[self.max_torque] * len(self.right))

    def _terrain_interaction(self):
        if self.terrain_contact_mode=="wheels":
            return self._wheel_terrain_interaction()
        x, y, _ = self.state()
        s = float(self.t.soft_at(x, y))
        if abs(s - self.last_soft) > 0.03:
            self.set_friction(0.9 - 0.5 * s)
            self.last_soft = s
        if s > 0.02:
            # drag chosen so that the friction-limited steady speed at full command (2 m/s)
            # is v = 2 (1 - s): slip ratio ~ softness, and s >= 0.88 bogs the vehicle down
            mu = 0.9 - 0.5 * s
            k = mu * self.mass * G / (2.0 * max(1.0 - s, 0.04))
            v, _ = p.getBaseVelocity(self.robot)
            F = [-k * v[0] / 4.0, -k * v[1] / 4.0, 0.0]
            # sand resistance acts at the wheel-ground contacts, not at the chassis
            for j in self.left + self.right:
                wp = p.getLinkState(self.robot, j)[0]
                p.applyExternalForce(self.robot, j, F, [wp[0], wp[1], wp[2] - self.wheel_radius], p.WORLD_FRAME)

    def _wheel_terrain_interaction(self):
        """Spatial drag/friction proxy at each wheel, still not deformable soil.

        The equal-load approximation matches the old four-way drag split on
        homogeneous ground. It does not model sinkage or redistributed loads.
        """
        for j in self.left+self.right:
            state=p.getLinkState(self.robot,j,computeLinkVelocity=1)
            position,velocity=state[0],state[6]
            s=float(self.t.soft_at(position[0],position[1]))
            self.max_contact_soft=max(self.max_contact_soft,s)
            mu=.9-.5*s
            if j not in self.wheel_soft or abs(s-self.wheel_soft[j])>.03:
                p.changeDynamics(self.robot,j,lateralFriction=mu)
                self.wheel_soft[j]=s
            if s>.02:
                k=mu*self.mass*G/(8*max(1-s,.04))
                force=[-k*velocity[0],-k*velocity[1],0.]
                contact=[position[0],position[1],position[2]-self.wheel_radius]
                p.applyExternalForce(self.robot,j,force,contact,p.WORLD_FRAME)

    @timed("simulator.physics_block")
    def _terrain_contacts(self):
        return p.getContactPoints(bodyA=self.robot, bodyB=self.terrain_id, physicsClientId=self.cid)

    def step(self):
        """Advance one control period. Returns the failure string or None."""
        for _ in range(self.sub):
            with span("simulator.terrain_forces"):
                self._terrain_interaction()
            with span("simulator.native_step"):
                p.stepSimulation()
            if self.body_contacts is not None:
                self.body_contacts.record(self._terrain_contacts())
            with span("simulator.energy_sampling"):
                joints = p.getJointStates(self.robot, self.left + self.right)
                velocity = tuple(j[1] for j in joints)
                self.work.add([j[3] for j in joints], self._wheel_velocity, velocity, self.physics_dt)
                self._wheel_velocity = velocity
        self.time += self.control_dt
        self.k_step += 1
        self._check_failures()
        return self.failure

    @timed("simulator.failure_checks")
    def _check_failures(self):
        pos, rpy, _ = self.pose()
        x, y = pos[0], pos[1]
        half = (self.t.N - 1) * self.t.res / 2
        self.max_roll = max(self.max_roll, abs(math.degrees(rpy[0])), abs(math.degrees(rpy[1])))
        if abs(math.degrees(rpy[0])) > 45 or abs(math.degrees(rpy[1])) > 45:
            self.failure = "rollover"
        if abs(x) > half - 0.5 or abs(y) > half - 0.5:
            self.failure = "off_map"
        vf, _, _ = self.body_velocity()
        # stuck: the vehicle is commanded to move (forward OR reverse) but does not; turn-in-place
        # commands (|v| < 0.4) are not counted, for every policy alike
        speed = abs(vf)
        floor = .25
        if self.relative_stuck_speed:
            speed = math.copysign(1.,self.v_cmd)*vf
            floor = min(floor,.25*abs(self.v_cmd))
        if abs(self.v_cmd) >= 0.4 and speed < floor:
            self.stuck_timer += self.control_dt
        else:
            self.stuck_timer = 0.0
        if self.stuck_timer > 6.0 and (not self.relative_stuck_speed or self.failure is None):
            self.failure = "stuck"
        iy, ix = self.t.xy_to_ij(x, y)
        if self._truth_hazard[iy, ix]:
            self.hazard_time += self.control_dt
        if self._truth_lethal[iy, ix]:
            self.violations += 1

    def close(self):
        p.disconnect(self.cid)
