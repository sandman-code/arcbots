"""Scripted and pursuing drivers, scenarios, and the display-free match loop."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .assembly import Instance
from .battle import Battle, Event
from .catalog import Build
from .config import ArenaConfig, BattleConfig, SimConfig
from .drive import Command
from .runtime import RobotState, Simulation, Snapshot, Spawn

COAST = Command(release=True)
Policy = Callable[[Snapshot], Command]


class Script:
    """Open-loop commands: a list of (start time, Command)."""

    def __init__(self, segments: Sequence[Tuple[float, Command]]):
        self.segments = sorted(segments, key=lambda s: s[0])

    def reset(self) -> None:
        pass

    def __call__(self, snap: Snapshot) -> Command:
        now = Command()
        for start, cmd in self.segments:
            if snap.time >= start - 1e-9:
                now = cmd
        return now


class PursuitBot:
    """Charges the opponent while spinning, then backs off after pressing.

    PRIVILEGED: it reads the opponent's true pose from the simulator. A real
    robot would need its own sensing. It dashes when lined up at mid range. Its speed and the turn rate of its course
    are bounded.
    """

    def __init__(self, me: str, target: str, speed: float = 0.6, turn_rate: float = 4.0):
        self.me, self.target, self.speed, self.turn_rate = me, target, speed, turn_rate
        self.reset()

    def reset(self) -> None:
        self._close_since: Optional[float] = None
        self._retreat_until = 0.0
        self._course: Optional[float] = None
        self._last = 0.0

    def __call__(self, snap: Snapshot) -> Command:
        me, foe = snap.robots[self.me], snap.robots[self.target]
        dx, dy = foe.position[:2] - me.position[:2]
        distance = math.hypot(dx, dy)
        if distance > 0.21:
            self._close_since = None
        elif self._close_since is None:
            self._close_since = snap.time
        elif snap.time - self._close_since > 0.5:
            self._close_since, self._retreat_until = None, snap.time + 0.7
        bearing = math.atan2(dy, dx)
        if self._course is None:
            self._course = bearing
        step = self.turn_rate * (snap.time - self._last)
        self._course += max(-step, min(step, math.remainder(bearing - self._course, 2 * math.pi)))
        self._last = snap.time
        speed = -self.speed if snap.time < self._retreat_until else self.speed
        lined_up = abs(math.remainder(bearing - self._course, 2 * math.pi)) < 0.2
        dash = speed > 0 and lined_up and 0.35 < distance < 0.8
        return replace(drive_toward(me, self._course, speed), dash=dash)


def drive_toward(robot: RobotState, world_angle: float, speed: float) -> Command:
    """Command that moves a robot along a world direction, however it is turned."""
    a = world_angle - robot.drive_yaw
    return Command(speed * math.cos(a), speed * math.sin(a))


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    seconds: float
    scripts: Mapping[str, Sequence[Tuple[float, Command]]] = field(default_factory=dict)
    spawns: Mapping[str, Spawn] = field(default_factory=dict)
    pursue: bool = False


_FWD, _STOP = Command(0.6), Command()
# Reach full spin, charge, then stop translating. The spin never stops.
_CHARGE = [(0, _STOP), (0.4, _FWD), (1.8, _STOP)]
SCENARIOS: Dict[str, Scenario] = {s.name: s for s in (
    Scenario("rest", "Both robots hold position at their default spin", 2.0),
    Scenario("straight", "A drives forward, then stops", 2.0, {"A": [(0, Command(0.4)), (1.0, _STOP)]}),
    Scenario("strafe", "A strafes left, then right", 2.4,
             {"A": [(0, Command(0, 0.4)), (1.0, Command(0, -0.4)), (2.0, _STOP)]}),
    Scenario("spin", "A adds 5 rad/s to its default spin, then returns to it", 2.0,
             {"A": [(0, Command(0, 0, 5.0)), (1.5, _STOP)]}),
    Scenario("coast", "A drives, then releases the motors", 3.0, {"A": [(0, Command(0.5)), (0.8, COAST)]}),
    Scenario("head_on", "Centred collision", 4.0, {"A": _CHARGE, "B": _CHARGE}),
    Scenario("glancing", "Off-centre collision, 0.10 m lateral offset", 5.0, {"A": _CHARGE, "B": _CHARGE},
             {"A": Spawn(-0.45, -0.05, 0.0), "B": Spawn(0.45, 0.05, math.pi)}),
    Scenario("wall", "A drives backwards into the wall", 2.5, {"A": [(0, Command(-0.6)), (1.8, _STOP)]}),
    Scenario("push", "A pushes a coasting B without letting go", 2.5,
             {"A": [(0, Command(0.4))], "B": [(0, COAST)]}, {"A": Spawn(-0.45, 0, 0), "B": Spawn(-0.2, 0, math.pi)}),
    Scenario("airborne", "A is dropped from 0.3 m with its wheels driven", 1.5,
             {"A": [(0, Command(0.5)), (0.5, _STOP)]}, {"A": Spawn(-0.45, 0, 0, lift=0.3)}),
    Scenario("pursuit", "Two pursuit bots fight a full round", 60.0, pursue=True),
)}


class Match:
    """Physics, drivers and scoring for one round, advanced one input period at a time."""

    def __init__(self, builds: Mapping[str, Build], policies: Mapping[str, Policy], *, seed: int = 0,
                 config: SimConfig = SimConfig(), battle: BattleConfig = BattleConfig(),
                 arena: ArenaConfig = ArenaConfig(), spawns: Optional[Mapping[str, Spawn]] = None,
                 jitter: float = 0.0, recorder=None):
        self.sim = Simulation([Instance(k, b) for k, b in builds.items()], arena, config, seed, spawns, jitter)
        self.policies = dict(policies)
        self.battle = Battle(self.sim.instance_ids, config.timestep, battle, self.sim.masses())
        self.recorder = recorder
        self.reset()

    @classmethod
    def from_scenario(cls, name: str, builds: Mapping[str, Build], spawns=None, **kwargs) -> "Match":
        s = SCENARIOS[name]
        if s.pursue:
            policies = {"A": PursuitBot("A", "B"), "B": PursuitBot("B", "A")}
        else:
            policies = {k: Script(v) for k, v in s.scripts.items()}
        return cls(builds, policies, spawns=s.spawns if spawns is None else spawns, **kwargs)

    def reset(self, seed: Optional[int] = None) -> Snapshot:
        self.sim.reset(seed)
        return self._restart()

    def rebuild(self, builds: Mapping[str, Build]) -> Snapshot:
        """Swap builds and restart. Raises and changes nothing if a build is rejected."""
        self.sim.rebuild([Instance(k, b) for k, b in builds.items()])
        self.battle.set_masses(self.sim.masses())
        return self._restart()

    def _restart(self) -> Snapshot:
        self.battle.reset()
        self.sim.drain_contacts()
        for p in self.policies.values():
            if hasattr(p, "reset"):
                p.reset()
        self.snapshot = self.sim.snapshot()
        if self.recorder:
            self.recorder.start(self)
        return self.snapshot

    def advance(self, observe: Optional[Callable[[Snapshot], None]] = None) -> List[Event]:
        """One input period. Returns its events. ``observe`` sees a snapshot after every tick."""
        commands = {k: p(self.snapshot) for k, p in self.policies.items()}
        start = self.sim.tick
        if observe is None:
            self.sim.step(commands, self.sim.input_ticks)
        else:
            for k in range(self.sim.input_ticks):
                self.sim.step(None if k else commands)
                observe(self.sim.snapshot())
        self.battle.advance(self.sim.drain_contacts(), self.sim.tick)
        self.snapshot = self.sim.snapshot()
        events = self.battle.drain_events()
        if self.recorder:
            self.recorder.record(start, commands, self, events)
        return events

    def run(self, seconds: float) -> List[Event]:
        events, end = [], self.sim.tick + self.sim.config.ticks(seconds)
        while self.sim.tick < end and not self.battle.over:
            events += self.advance()
        self.battle.finish()
        last = self.battle.drain_events()
        if self.recorder:
            self.recorder.close(self, last)
        return events + last
