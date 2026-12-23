"""Encounters, scoring and round state. Reads contact samples; never touches physics.

Impulse is the time integral of the summed scalar normal force. The vector
integral is stored separately: the two differ whenever the normal turns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .config import BattleConfig
from .runtime import ContactSample


@dataclass(frozen=True)
class Event:
    """kind: "impact" when the scoring window ends, "encounter" when contact ends,
    "round_over" at termination. The first two share an encounter number."""
    kind: str
    tick: int
    a: str = ""
    b: str = ""
    encounter: int = 0
    start_tick: int = 0
    end_tick: int = 0                # last tick with contact
    closing_speed: float = 0.0       # m/s at onset, along the a-to-b normal
    impulse: float = 0.0             # N s, scalar sum
    impulse_on_b: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # N s, world
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)       # at onset
    part_a: str = ""
    part_b: str = ""
    damage_a: float = 0.0            # game units taken by each robot
    damage_b: float = 0.0
    result: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Encounter:
    number: int
    first: ContactSample
    last_tick: int
    impulse: float = 0.0
    window_impulse: float = 0.0
    vector: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    damage: Optional[Tuple[float, float]] = None   # to a and b, set once scored


class Battle:
    def __init__(self, robots: Sequence[str], timestep: float, config: BattleConfig = BattleConfig(),
                 masses: Optional[Mapping[str, float]] = None):
        """``masses`` in kg; robots left out count as the reference mass."""
        self.robots, self.dt, self.config = tuple(robots), timestep, config
        self._gap = max(1, round(config.encounter_gap / timestep))
        self._window = max(1, round(config.impact_window / timestep))
        self._limit = round(config.round_seconds / timestep)
        self.set_masses(masses or {})
        self.reset()

    def set_masses(self, masses: Mapping[str, float]) -> None:
        self._scale = {r: self.config.reference_mass / masses.get(r, self.config.reference_mass) for r in self.robots}

    def reset(self) -> None:
        self.health: Dict[str, float] = {r: self.config.health for r in self.robots}
        self.tick, self.over, self.result = 0, False, ""
        self.last_impact: Optional[Event] = None
        self.contact_started: Optional[int] = None   # tick of the round's first robot contact
        self._open: Dict[Tuple[str, str], _Encounter] = {}
        self._events: List[Event] = []
        self._count = 0

    @property
    def time_left(self) -> float:
        return max(0.0, (self._limit - self.tick) * self.dt)

    def drain_events(self) -> List[Event]:
        out, self._events = self._events, []
        return out

    def advance(self, samples: Iterable[ContactSample], to_tick: int) -> None:
        """Process every tick in [self.tick, to_tick)."""
        by_tick: Dict[int, List[ContactSample]] = {}
        for s in samples:
            if s.b != "wall" and s.normal_force > 0:   # walls never score
                by_tick.setdefault(s.tick, []).append(s)
        while self.tick < to_tick and not self.over:
            t = self.tick
            for s in by_tick.get(t, ()):
                self._contact(s)
            for key, e in list(self._open.items()):
                if e.damage is None and t - e.first.tick + 1 >= self._window:
                    self._score(e, t)
                if t - e.last_tick >= self._gap:
                    self._close(key, t)
            self.tick += 1
            if min(self.health.values()) <= 0 or self.tick >= self._limit:
                self.finish()

    def _contact(self, s: ContactSample) -> None:
        e = self._open.get((s.a, s.b))
        if e is None:
            self._count += 1
            if self.contact_started is None:
                self.contact_started = s.tick
            e = self._open[(s.a, s.b)] = _Encounter(self._count, s, s.tick)
        d = s.normal_force * self.dt
        e.impulse += d
        e.vector = tuple(v + f * self.dt for v, f in zip(e.vector, s.force_on_b))
        if s.tick - e.first.tick < self._window:
            e.window_impulse += d
        e.last_tick = s.tick

    def _event(self, kind: str, e: _Encounter, tick: int, impulse: float) -> Event:
        f = e.first
        event = Event(kind, tick, f.a, f.b, e.number, f.tick, e.last_tick, f.closing_speed, impulse,
                      e.vector, f.position, f.part_a, f.part_b, *(e.damage or (0.0, 0.0)))
        self._events.append(event)
        return event

    def _score(self, e: _Encounter, tick: int) -> None:
        c = self.config
        e.damage = (0.0, 0.0)
        if e.first.closing_speed >= c.min_closing_speed:
            def damage(robot, share):
                felt = e.window_impulse * self._scale[robot]
                return min(c.max_damage, max(0.0, felt - c.min_impulse) * c.damage_per_ns * share)
            share = e.first.share_a   # what a brought is what b takes
            e.damage = (damage(e.first.a, 1 - share), damage(e.first.b, share))
        for r, damage in zip((e.first.a, e.first.b), e.damage):
            self.health[r] = max(0.0, self.health[r] - damage)
        self.last_impact = self._event("impact", e, tick, e.window_impulse)

    def _close(self, key, tick: int) -> None:
        e = self._open.pop(key)
        if e.damage is None:
            self._score(e, tick)
        self._event("encounter", e, tick, e.impulse)

    def finish(self) -> None:
        """End the round now. Open encounters are scored and closed first."""
        if self.over:
            return
        for key in list(self._open):
            self._close(key, self.tick)
        best = max(self.health.values())
        winners = [r for r, h in self.health.items() if best - h <= self.config.tie_margin]
        self.result = winners[0] if len(winners) == 1 else "tie"
        self.over = True
        self._events.append(Event("round_over", self.tick, result=self.result))
