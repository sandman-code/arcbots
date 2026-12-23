"""Tunable simulation, controller and scoring settings (all synthetic)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Tuple


GAME_RECOIL = 1.2   # m/s, default of the play and run commands
MAX_RECOIL = 2.0


@dataclass(frozen=True)
class ControllerConfig:
    kp: float = 0.050                 # PWM per rad/s of wheel speed error
    ki: float = 0.05                  # PWM per rad of accumulated error
    integral_limit: float = 0.5       # PWM
    # A hit is a horizontal acceleration no drive command can cause. The motors
    # then coast, so the wheels do not brake the robot out of its own knockback.
    hit_accel: float = 60.0           # m/s^2, averaged over one control period
    hit_coast: float = 0.4            # s, 0 turns it off
    # Recoil kick: after a hit, drive along the direction of the knock instead of
    # coasting. Off here so experiments measure the hit itself; games turn it on.
    recoil_speed: float = 0.0         # m/s, 0 coasts for hit_coast instead
    recoil_time: float = 0.45         # s
    recoil_sense: float = 0.04        # s of coasting first, to sense the direction
    dash_speed: float = 1.4           # m/s, in the commanded direction
    dash_time: float = 0.35           # s
    dash_cooldown: float = 2.5        # s from the start of one dash to the next

    def __post_init__(self):
        if not 0 <= self.recoil_speed <= MAX_RECOIL:
            raise ValueError(f"recoil speed must be between 0 and {MAX_RECOIL:g} m/s, got {self.recoil_speed:g}")


@dataclass(frozen=True)
class SimConfig:
    timestep: float = 0.001
    control_period: float = 0.005
    input_period: float = 0.020
    # Contact softness: (time constant s, damping ratio). Synthetic, uncalibrated.
    impact_solref: Tuple[float, float] = (0.005, 1.0)
    floor_solref: Tuple[float, float] = (0.005, 1.0)
    controller: ControllerConfig = field(default_factory=ControllerConfig)

    def ticks(self, seconds: float) -> int:
        n = int(round(seconds / self.timestep))
        if n < 1 or abs(n * self.timestep - seconds) > 1e-9:
            raise ValueError(f"{seconds} s is not a whole number of {self.timestep} s ticks")
        return n


@dataclass(frozen=True)
class ArenaConfig:
    half_size: float = 1.0
    wall_height: float = 0.10
    wall_thickness: float = 0.02
    wall_friction: float = 0.3
    wall_damping_ratio: float = 0.2   # like a ring's contact_damping_ratio
    spawn_x: float = 0.45
    min_clearance: float = 0.0004     # wheel to body and ring
    min_floor_clearance: float = 0.003


@dataclass(frozen=True)
class BattleConfig:
    """An example symmetric rule in game units. It does not predict damage.

    An impact is worth (impulse - min_impulse) * damage_per_ns, up to max_damage
    per robot. The impulse is first scaled by reference_mass / robot mass, so what
    counts is how hard a robot was knocked, and small robots fight as long as big ones. Each robot's share follows how much of the closing speed the
    OTHER one brought, so equal speeds hurt equally and ramming a parked robot
    hurts only the parked one.
    """
    round_seconds: float = 60.0
    health: float = 100.0
    encounter_gap: float = 0.020      # s without contact that closes an encounter
    impact_window: float = 0.030      # s of impulse that can score
    min_closing_speed: float = 0.15   # m/s at onset
    min_impulse: float = 0.02         # N s
    damage_per_ns: float = 9.0        # both robots combined
    max_damage: float = 25.0
    reference_mass: float = 0.82      # kg, the robot damage_per_ns was tuned on
    tie_margin: float = 0.5           # health difference that still counts as a tie


def sim_config_from_dict(d: dict) -> SimConfig:
    d = dict(d)
    d["controller"] = ControllerConfig(**d["controller"])
    for k in ("impact_solref", "floor_solref"):
        d[k] = tuple(d[k])
    return SimConfig(**d)


to_dict = asdict
