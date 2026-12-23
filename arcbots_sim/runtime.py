"""Physics runtime: owns the model, the integer clock and all mutable state.

Order within one tick (time t to t + dt):
  1. mj_step1: contacts and velocities at t.
  2. Every input period, latch commands. Every control period, sample sensors
     and update PWM. Motor torque is evaluated every tick.
  3. Traction at t. The load is the normal force solved in the PREVIOUS tick,
     used only if the wheel touches the floor NOW. Loads clear on reset, so the
     first tick has no traction.
  4. mj_step2: solve contacts and integrate (semi-implicit Euler).
  5. Read solved contact forces, stamped with this tick.

Free-joint velocity in MuJoCo is linear in the world frame and angular in the
body frame. Snapshots state the frame in each field name.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .assembly import Assembly, Instance, assemble, yaw_quat
from .config import ArenaConfig, SimConfig
from .drive import (Command, SensorObservation, WheelSpeedController, cross, effective_voltage,
                    motor_torque, traction_forces)


class SimulationError(RuntimeError):
    """The physics became invalid. The run must not be trusted past this tick."""


@dataclass(frozen=True)
class Spawn:
    x: float
    y: float
    yaw: float
    lift: float = 0.0   # extra height above standing


@dataclass(frozen=True)
class RobotState:
    build_id: str
    position: np.ndarray             # chassis origin, world, m
    quat_wxyz: np.ndarray
    yaw: float
    velocity_world: np.ndarray       # chassis origin, m/s
    velocity_body: np.ndarray        # same velocity in chassis axes
    angular_velocity_body: np.ndarray
    yaw_rate: float                  # world z, rad/s
    wheel_speeds: np.ndarray         # rad/s, positive propels along z x radial
    wheel_targets: np.ndarray
    motor_torque: np.ndarray         # N m
    pwm: np.ndarray
    wheel_load: np.ndarray           # N, solved in the last tick
    wheel_slip: np.ndarray           # m/s, (driven, passive), last tick
    wheel_force: np.ndarray          # N, world, last tick
    drive_yaw: float                 # world direction of the drive frame's +x (yaw at reset)
    spin_target: float               # default spin of the build, rad/s
    ring_angle: float                # relative to chassis
    ring_speed: float                # relative to chassis, rad/s
    coasting: float                  # s of hit coast left
    recoiling: bool                  # driving itself along the last knock
    dashing: bool
    dash_wait: float                 # s until the next dash is allowed


@dataclass(frozen=True)
class Snapshot:
    tick: int
    time: float
    robots: Mapping[str, RobotState]


@dataclass(frozen=True)
class ContactSample:
    """Solved contact between two robots, or a robot and a wall ("wall"), for one tick."""
    tick: int
    a: str                           # pair is sorted; the normal points from a to b
    b: str
    normal_force: float              # N, scalar sum over contact points
    force_on_b: Tuple[float, float, float]   # N, world, vector sum of normal forces
    closing_speed: float             # m/s before the solve, positive when approaching
    share_a: float                   # fraction of the closing speed brought by a, 0..1
    position: Tuple[float, float, float]     # force-weighted
    part_a: str
    part_b: str


class Simulation:
    def __init__(self, instances: Sequence[Instance], arena: ArenaConfig = ArenaConfig(),
                 config: SimConfig = SimConfig(), seed: int = 0,
                 spawns: Optional[Mapping[str, Spawn]] = None, jitter: float = 0.0):
        self.config, self.arena = config, arena
        self.spawns = dict(spawns or {})
        self.jitter = jitter
        self._install(assemble(instances, arena, config))
        self.reset(seed)

    # ------------------------------------------------------------- lifecycle

    def rebuild(self, instances: Sequence[Instance], seed: Optional[int] = None) -> None:
        """Swap builds between rounds. If assembly fails, the old model stays usable."""
        self._install(assemble(instances, self.arena, self.config))
        self.reset(self.seed if seed is None else seed)

    def _install(self, asm: Assembly) -> None:
        self.assembly, self.model = asm, asm.model
        self._data = mujoco.MjData(asm.model)
        cfg, robots = self.config, asm.robots
        self.instance_ids = tuple(r.id for r in robots)
        self._index = {r.id: n for n, r in enumerate(robots)}
        self._input_ticks = cfg.ticks(cfg.input_period)
        self._control_ticks = cfg.ticks(cfg.control_period)
        if self._input_ticks % self._control_ticks:
            raise ValueError("input period must be a multiple of the control period")
        self._controllers = [WheelSpeedController(i.build, cfg.controller, cfg.control_period)
                             for i in asm.instances]
        # Flat per-wheel arrays across all robots.
        self._slices, start = [], 0
        for r in robots:
            self._slices.append(slice(start, start + len(r.wheel_bodies)))
            start += len(r.wheel_bodies)
        self._n = start
        self._wheel_body = np.concatenate([r.wheel_bodies for r in robots])
        self._wheel_dof = np.concatenate([r.wheel_dofs for r in robots])
        self._wheel_act = np.concatenate([r.actuators for r in robots])
        self._wheel_root = self.model.body_rootid[self._wheel_body]

        def per_wheel(get):
            return np.concatenate([np.full(len(r.wheel_bodies), get(i.build))
                                   for r, i in zip(robots, asm.instances)])
        self._rated = per_wheel(lambda b: b.motor["rated_voltage_v"])
        self._rpm = per_wheel(lambda b: b.motor["no_load_rpm"])
        self._stall = per_wheel(lambda b: b.motor["stall_torque_nm"])
        self._limit = per_wheel(lambda b: b.motor["torque_limit_nm"])
        self._supply = per_wheel(lambda b: b.battery["voltage_v"])
        self._drop = per_wheel(lambda b: b.driver["voltage_drop_v"])
        self._deadband = per_wheel(lambda b: b.driver["pwm_deadband"])
        self._mu = np.stack([per_wheel(lambda b, k=k: b.wheel["traction"][k])
                             for k in ("mu_driven", "mu_passive")], axis=1)
        self._gain = np.stack([per_wheel(lambda b, k=k: b.wheel["traction"][k])
                               for k in ("slip_gain_driven", "slip_gain_passive")], axis=1)

    def spawn_of(self, instance_id: str) -> Spawn:
        if instance_id in self.spawns:
            return self.spawns[instance_id]
        n = self._index[instance_id]
        if n > 1:
            raise ValueError(f"no default spawn for a third robot, {instance_id}")
        return Spawn(-self.arena.spawn_x, 0.0, 0.0) if n == 0 else Spawn(self.arena.spawn_x, 0.0, math.pi)

    def reset(self, seed: Optional[int] = None) -> Snapshot:
        """Restore the initial round. The same seed gives the same start."""
        if seed is not None:
            self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        d = self._data
        mujoco.mj_resetData(self.model, d)
        for r in self.assembly.robots:
            s = self.spawn_of(r.id)
            dx, dy, dyaw = rng.uniform(-1, 1, 3) * self.jitter
            d.qpos[r.root_qpos:r.root_qpos + 3] = [s.x + dx, s.y + dy, r.spawn_height + s.lift]
            d.qpos[r.root_qpos + 3:r.root_qpos + 7] = yaw_quat(s.yaw + 5 * dyaw)
        for c in self._controllers:
            c.restart()
        self._last_velocity: List[Optional[np.ndarray]] = [None] * len(self._controllers)
        self.tick = 0
        self._latched = [Command() for _ in self._controllers]
        self._pending: Dict[int, Command] = {}
        self._coast = np.zeros(self._n, dtype=bool)
        for name in ("_pwm", "_targets", "_torque", "_load"):
            setattr(self, name, np.zeros(self._n))
        self._slip, self._force = np.zeros((self._n, 2)), np.zeros((self._n, 3))
        self._samples: List[ContactSample] = []
        mujoco.mj_forward(self.model, d)
        self._drive_yaw = [self._yaw(r) for r in self.assembly.robots]
        self._check_spawn()
        return self.snapshot()

    def _yaw(self, robot) -> float:
        w, x, y, z = self._data.qpos[robot.root_qpos + 3:robot.root_qpos + 7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _check_spawn(self) -> None:
        c, asm = self._data.contact, self.assembly
        for k in range(self._data.ncon):
            g1, g2 = c.geom[k]
            if max(asm.geom_wheel[g1], asm.geom_wheel[g2]) >= 0 and c.dist[k] > -1e-6:
                continue   # wheels resting on the floor
            raise SimulationError(f"initial penetration between {self.model.geom(g1).name} and "
                                  f"{self.model.geom(g2).name} ({c.dist[k] * 1000:.2f} mm)")

    # -------------------------------------------------------------- stepping

    @property
    def input_ticks(self) -> int:
        return self._input_ticks

    @property
    def time(self) -> float:
        return self.tick * self.config.timestep

    def step(self, commands: Optional[Mapping[str, Command]] = None, ticks: int = 1) -> None:
        """Advance whole ticks. Commands take effect at the next input tick and then hold."""
        for k, cmd in (commands or {}).items():
            self._pending[self._index[k]] = cmd
        for _ in range(ticks):
            self._step_once()

    def _step_once(self) -> None:
        m, d = self.model, self._data
        mujoco.mj_step1(m, d)
        speeds = d.qvel[self._wheel_dof]
        if self.tick % self._input_ticks == 0 and self._pending:
            for n, cmd in self._pending.items():
                self._latched[n] = cmd
            self._pending = {}
        if self.tick % self._control_ticks == 0:
            for n, (ctl, cmd, s) in enumerate(zip(self._controllers, self._latched, self._slices)):
                robot = self.assembly.robots[n]
                yaw = self._yaw(robot)
                heading = yaw - self._drive_yaw[n]
                v, last = d.qvel[robot.root_dof:robot.root_dof + 2].copy(), self._last_velocity[n]
                ax, ay = (0.0, 0.0) if last is None else (v - last) / self.config.control_period
                co, si = math.cos(yaw), math.sin(yaw)
                accel = (float(co * ax + si * ay), float(co * ay - si * ax))   # chassis axes
                self._last_velocity[n] = v
                obs = SensorObservation(self.time, tuple(speeds[s].tolist()), heading, accel)
                cmd = ctl.shape(obs, cmd)
                out = ctl.update(obs, cmd)
                self._pwm[s], self._coast[s] = out.pwm, out.coast
                self._targets[s] = 0.0 if cmd.release else ctl.targets(cmd, heading)
        volts = effective_voltage(self._pwm, self._supply, self._drop, self._deadband, self._rated)
        self._torque = motor_torque(volts, speeds, self._rated, self._rpm, self._stall, self._limit, self._coast)
        d.ctrl[self._wheel_act] = self._torque
        closing = self._pre_solve()
        mujoco.mj_step2(m, d)
        self._post_solve(closing)
        self.tick += 1
        if any(w.number for w in d.warning) or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            names = [mujoco.mjtWarning(i).name for i, w in enumerate(d.warning) if w.number]
            raise SimulationError(f"physics invalid at tick {self.tick}: {names or 'nonfinite state'}")

    def _point_velocity(self, bodies, points):
        """World velocity of material points, from com-based body velocities."""
        d = self._data
        v = d.cvel[bodies]
        return v[:, 3:] + cross(v[:, :3], points - d.subtree_com[self.model.body_rootid[bodies]])

    def _pre_solve(self):
        d, asm = self._data, self.assembly
        d.xfrc_applied[:] = 0.0
        self._force = np.zeros((self._n, 3))
        self._slip = np.zeros((self._n, 2))
        if not d.ncon:
            return None
        geom = d.contact.geom
        wheel = np.maximum(asm.geom_wheel[geom[:, 0]], asm.geom_wheel[geom[:, 1]])
        on_floor = np.flatnonzero(wheel >= 0)
        if len(on_floor):
            # Sphere on plane gives at most one contact per wheel, so the
            # load-weighted contact point is simply that contact's position.
            w = wheel[on_floor]
            points = d.contact.pos[on_floor]
            bodies = self._wheel_body[w]
            velocity = self._point_velocity(bodies, points)
            radial = d.xmat[bodies][:, [0, 3, 6]]   # wheel local +x in world
            force, slip = traction_forces(self._load[w], velocity, radial, self._mu[w], self._gain[w])
            self._force[w], self._slip[w] = force, slip
            # Force at the contact point, moved to the wheel body's centre of mass.
            d.xfrc_applied[bodies, :3] = force
            d.xfrc_applied[bodies, 3:] = cross(points - d.xipos[bodies], force)
        other = np.flatnonzero(self._scorable(geom))
        if not len(other):
            return None
        points, normal = d.contact.pos[other], d.contact.frame[other, :3]
        bodies = self.model.geom_bodyid[geom[other]]
        # Speed of each side toward the other along the contact normal (geom 1 to 2).
        toward = (self._point_velocity(bodies[:, 0], points) * normal).sum(1)
        away = (self._point_velocity(bodies[:, 1], points) * normal).sum(1)
        return other, toward, -away

    def _scorable(self, geom):
        """Contacts between different robots, or between a robot and a wall."""
        asm = self.assembly
        r1, r2 = asm.geom_robot[geom[:, 0]], asm.geom_robot[geom[:, 1]]
        robots = (r1 >= 0) & (r2 >= 0) & (r1 != r2)
        return robots | asm.geom_wall[geom[:, 0]] | asm.geom_wall[geom[:, 1]]

    def _post_solve(self, closing) -> None:
        d, asm = self._data, self.assembly
        self._load = np.zeros(self._n)
        if not d.ncon:
            return
        address = d.contact.efc_address
        # Elliptic cones: the first constraint row of a contact is its normal force.
        normal = np.where(address >= 0, d.efc_force[np.maximum(address, 0)], 0.0) if d.nefc else np.zeros(d.ncon)
        geom = d.contact.geom
        wheel = np.maximum(asm.geom_wheel[geom[:, 0]], asm.geom_wheel[geom[:, 1]])
        floor = wheel >= 0
        np.add.at(self._load, wheel[floor], normal[floor])
        if closing is None:
            return
        groups: Dict[Tuple[str, str], list] = {}
        for k, v1, v2 in zip(*closing):
            g = geom[k]
            names = [self.instance_ids[asm.geom_robot[x]] if asm.geom_robot[x] >= 0 else "wall" for x in g]
            # Robots sort by ID; a wall is always second.
            flip = names[0] == "wall" or (names[1] != "wall" and names[0] > names[1])
            a, b = (1, 0) if flip else (0, 1)
            groups.setdefault((names[a], names[b]), []).append(
                (k, float(v1 + v2), g[a], g[b], -1.0 if flip else 1.0, float(v2 if flip else v1)))
        for (a, b), rows in groups.items():
            k = [row[0] for row in rows]
            f = normal[k]
            total = float(f.sum())
            weights = f / total if total > 0 else np.full(len(k), 1 / len(k))
            sign = np.array([row[4] for row in rows])
            vector = ((f * sign)[:, None] * d.contact.frame[k, :3]).sum(0)
            top = rows[int(np.argmax(f))]
            fastest = max(rows, key=lambda row: row[1])
            va, vb = max(fastest[5], 0.0), max(fastest[1] - fastest[5], 0.0)
            share = va / (va + vb) if va + vb > 0 else 0.5
            self._samples.append(ContactSample(
                self.tick, a, b, total, tuple(vector.tolist()), fastest[1], share,
                tuple((weights @ d.contact.pos[k]).tolist()), asm.geom_part[top[2]], asm.geom_part[top[3]]))

    # --------------------------------------------------------------- outputs

    def drain_contacts(self) -> List[ContactSample]:
        out, self._samples = self._samples, []
        return out

    def snapshot(self) -> Snapshot:
        d, robots = self._data, {}
        for n, (r, inst, s) in enumerate(zip(self.assembly.robots, self.assembly.instances, self._slices)):
            q = d.qpos[r.root_qpos:r.root_qpos + 7].copy()
            v = d.qvel[r.root_dof:r.root_dof + 6].copy()
            m = np.zeros(9)
            mujoco.mju_quat2Mat(m, q[3:])
            rot = m.reshape(3, 3)
            passive = r.ring_qpos >= 0
            robots[r.id] = RobotState(
                build_id=inst.build.id, position=q[:3], quat_wxyz=q[3:],
                yaw=math.atan2(rot[1, 0], rot[0, 0]), velocity_world=v[:3], velocity_body=rot.T @ v[:3],
                angular_velocity_body=v[3:], yaw_rate=float(rot[2] @ v[3:]),
                wheel_speeds=d.qvel[r.wheel_dofs].copy(), wheel_targets=self._targets[s].copy(),
                motor_torque=self._torque[s].copy(), pwm=self._pwm[s].copy(), wheel_load=self._load[s].copy(),
                wheel_slip=self._slip[s].copy(), wheel_force=self._force[s].copy(),
                drive_yaw=self._drive_yaw[n], spin_target=inst.build.spin,
                ring_angle=float(d.qpos[r.ring_qpos]) if passive else 0.0,
                ring_speed=float(d.qvel[r.ring_dof]) if passive else 0.0,
                coasting=max(0.0, self._controllers[n].coast_until - self.time),
                recoiling=self._controllers[n].coast_until <= self.time < self._controllers[n].recoil_until,
                dashing=self.time < self._controllers[n].dash_until,
                dash_wait=max(0.0, self._controllers[n].dash_ready_at - self.time))
        return Snapshot(self.tick, self.time, robots)

    def masses(self) -> Dict[str, float]:
        return {r.id: float(self.model.body_subtreemass[r.chassis]) for r in self.assembly.robots}

    def qpos(self) -> np.ndarray:
        """Copy of the generalized position, for recording and rendering."""
        return self._data.qpos.copy()

    def push(self, instance_id: str, velocity_world) -> None:
        """Set a chassis velocity. Only for initializing isolated tests at tick 0."""
        if self.tick:
            raise SimulationError("push() is only allowed before the first tick")
        r = self.assembly.robots[self._index[instance_id]]
        self._data.qvel[r.root_dof:r.root_dof + 3] = velocity_world
