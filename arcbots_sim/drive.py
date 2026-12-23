"""Omniwheel kinematics, wheel-speed control, motor model and ground traction.

For a wheel at angle a: radial p = (cos a, sin a, 0), drive direction t = z x p.
Positive wheel speed propels the chassis along t, so the joint axis is -p.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .assembly import axle_position
from .catalog import Build
from .config import ControllerConfig

RPM = 2 * math.pi / 60


@dataclass(frozen=True)
class Command:
    """Desired motion in the robot's drive frame, on top of its default spin.

    The drive frame is the chassis heading at reset and does not turn with the
    robot, so it can travel in any direction while spinning. vx, vy are m/s and
    yaw_rate (rad/s, CCW) is added to the build's spin. ``release`` cuts drive:
    the motors coast, and the spin runs down. ``dash`` asks for a short burst of
    speed along (vx, vy); it does nothing while cooling down.
    """
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    release: bool = False
    dash: bool = False

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.vx, self.vy, self.yaw_rate)):
            raise ValueError("command must be finite")


@dataclass(frozen=True)
class SensorObservation:
    """All the controller may see. No simulator truth."""
    time: float
    wheel_speeds: Tuple[float, ...]
    heading: float = 0.0   # rad since reset, as from an ideal gyro (no drift or noise)
    accel: Tuple[float, float] = (0.0, 0.0)   # m/s^2, chassis x and y, mean over the last control
                                              # period, from an ideal accelerometer


@dataclass(frozen=True)
class MotorCommand:
    pwm: Tuple[float, ...]   # normalized, -1..1
    coast: bool


def drive_matrix(axle_positions, angles, radius: float) -> np.ndarray:
    """Matrix taking (vx, vy, yaw_rate) to wheel speeds in rad/s."""
    a = np.asarray(axle_positions, dtype=float)
    t = np.stack([-np.sin(angles), np.cos(angles)], axis=1)
    lever = t[:, 0] * -a[:, 1] + t[:, 1] * a[:, 0]   # t . (z x a)
    return np.column_stack([t, lever]) / radius


def limit_targets(targets: np.ndarray, limit: float) -> np.ndarray:
    """Scale all wheels together so the direction of travel is preserved."""
    peak = float(np.abs(targets).max())
    return targets * (limit / peak) if peak > limit else targets


class WheelSpeedController:
    """Feed-forward plus PI on wheel speed, with conditional-integration anti-windup.

    It also owns the timed behaviours: dash, and coasting or recoiling after a hit. It uses
    only what the robot could sense itself.
    """

    def __init__(self, build: Build, config: ControllerConfig, period: float):
        axles = build.frame["axles"]
        self.matrix = drive_matrix([axle_position(a) for a in axles],
                                   np.radians([a["angle_deg"] for a in axles]), build.wheel["radius_m"])
        self.config, self.period, self.spin = config, period, build.spin
        # Nominal catalog values, as firmware would hold them.
        self.volts_per_speed = build.motor["rated_voltage_v"] / (build.motor["no_load_rpm"] * RPM)
        self.speed_limit = build.motor["speed_limit_radps"]
        self.drop, self.supply = build.driver["voltage_drop_v"], build.battery["voltage_v"]
        self.restart()

    def reset(self) -> None:
        self.integral = np.zeros(len(self.matrix))

    def restart(self) -> None:
        """Forget everything, for a new round."""
        self.reset()
        self.coast_until = self.recoil_until = self.dash_until = self.dash_ready_at = 0.0
        self.knock = (0.0, 0.0)   # m/s, velocity change of the current hit, drive frame

    def shape(self, obs: SensorObservation, cmd: Command) -> Command:
        """Apply hit coast, recoil and dash to the driver's command."""
        c, t = self.config, obs.time + 1e-9
        coast = c.recoil_sense if c.recoil_speed > 0 else c.hit_coast
        if t >= self.coast_until and math.hypot(*obs.accel) > c.hit_accel and coast > 0:
            self.coast_until, self.dash_until, self.knock = obs.time + coast, 0.0, (0.0, 0.0)
            self.recoil_until = self.coast_until + c.recoil_time if c.recoil_speed > 0 else 0.0
        if cmd.release:
            self.recoil_until = 0.0   # cutting power always wins
            return Command(release=True)
        if t < self.coast_until:
            (ax, ay), co, si = obs.accel, math.cos(obs.heading), math.sin(obs.heading)
            self.knock = (self.knock[0] + (co * ax - si * ay) * self.period,
                          self.knock[1] + (si * ax + co * ay) * self.period)
            return Command(release=True)
        size = math.hypot(*self.knock)
        if t < self.recoil_until and size > 0:
            k = c.recoil_speed / size
            return Command(k * self.knock[0], k * self.knock[1], cmd.yaw_rate)
        speed = math.hypot(cmd.vx, cmd.vy)
        if cmd.dash and speed > 0 and t >= self.dash_ready_at:
            self.dash_until, self.dash_ready_at = obs.time + c.dash_time, obs.time + c.dash_cooldown
        if t < self.dash_until and 0 < speed < c.dash_speed:
            k = c.dash_speed / speed
            return Command(k * cmd.vx, k * cmd.vy, cmd.yaw_rate)
        return cmd

    def targets(self, cmd: Command, heading: float = 0.0) -> np.ndarray:
        rate = self.spin + cmd.yaw_rate
        # Aim for the middle of the period this output will be held for.
        h = heading + 0.5 * rate * self.period
        c, s = math.cos(h), math.sin(h)
        twist = (c * cmd.vx + s * cmd.vy, -s * cmd.vx + c * cmd.vy, rate)
        return limit_targets(self.matrix @ twist, self.speed_limit)

    def update(self, obs: SensorObservation, cmd: Command) -> MotorCommand:
        if cmd.release:
            self.reset()
            return MotorCommand((0.0,) * len(self.integral), True)
        c = self.config
        target = self.targets(cmd, obs.heading)
        error = target - np.asarray(obs.wheel_speeds)
        feed = (target * self.volts_per_speed + np.sign(target) * self.drop) / self.supply
        raw = feed + c.kp * error + self.integral
        # Integrate only where that does not push further into saturation.
        free = (np.abs(raw) < 1.0) | (raw * error < 0)
        self.integral = np.clip(self.integral + free * c.ki * error * self.period,
                                -c.integral_limit, c.integral_limit)
        return MotorCommand(tuple(np.clip(raw, -1.0, 1.0).tolist()), False)


# --------------------------------------------------------------------- motor

def effective_voltage(pwm, supply, drop, deadband, rated):
    """Voltage at the motor after deadband, driver drop and the rated limit."""
    pwm = np.asarray(pwm, dtype=float)
    magnitude = np.minimum(np.maximum(np.abs(pwm) * supply - drop, 0.0), rated)
    return np.where(np.abs(pwm) < deadband, 0.0, np.sign(pwm) * magnitude)


def motor_torque(voltage, speed, rated, no_load_rpm, stall_torque, limit, coast=False):
    """Quasi-static output-shaft torque.

    Zero voltage while driven is active braking. Coast is zero electromagnetic
    torque. The line is extended through reversal, where the real motor current
    may exceed stall, so the torque limit matters most there.
    """
    u = np.asarray(voltage) / rated
    torque = stall_torque * (u - np.asarray(speed) / (np.asarray(no_load_rpm) * RPM))
    return np.where(coast, 0.0, np.clip(torque, -np.asarray(limit), limit))


# ------------------------------------------------------------------ traction

def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise 3D cross product; much faster than np.cross on tiny arrays."""
    out = np.empty(np.broadcast(a, b).shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def traction_forces(load, contact_velocity, radial, mu, gain):
    """Smooth directional friction on flat ground.

    load              (n,)   normal force, 0 when airborne
    contact_velocity  (n, 3) wheel surface velocity at the contact, spin included
    radial            (n, 3) wheel axis in world, pointing away from the chassis
    mu, gain          (n, 2) driven then passive direction

    Returns world force (n, 3) and slip velocity (n, 2) along (driven, passive).
    """
    n = len(load)
    driven = np.zeros((n, 3))
    driven[:, 0], driven[:, 1] = -radial[:, 1], radial[:, 0]   # z x radial
    norm = np.sqrt(driven[:, 0] ** 2 + driven[:, 1] ** 2)
    upright = norm > 1e-6                                      # axle not vertical
    driven /= np.where(upright, norm, 1.0)[:, None]
    passive = np.zeros((n, 3))
    passive[:, 0], passive[:, 1] = driven[:, 1], -driven[:, 0]
    slip = np.stack([(contact_velocity * driven).sum(1), (contact_velocity * passive).sum(1)], axis=1)
    capacity = mu * np.where(upright, np.maximum(load, 0.0), 0.0)[:, None]
    active = capacity > 0
    safe = np.where(active, capacity, 1.0)
    fraction = np.where(active, np.tanh(gain * slip / safe), 0.0)
    # Friction ellipse: shrink so the capacity fractions stay inside the unit circle.
    size = np.sqrt((fraction ** 2).sum(1))
    fraction /= np.maximum(size, 1.0)[:, None]
    f = -capacity * fraction
    return f[:, :1] * driven + f[:, 1:] * passive, slip
