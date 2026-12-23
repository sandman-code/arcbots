from dataclasses import replace

import numpy as np
import pytest

from arcbots_sim.battle import Battle
from arcbots_sim.catalog import resolve
from arcbots_sim.config import BattleConfig
from arcbots_sim.match import SCENARIOS, Match
from arcbots_sim.runtime import ContactSample


def contact(tick, force=100.0, speed=1.0, share=0.5):
    return ContactSample(tick, "A", "B", force, (force, 0.0, 0.0), speed, share, (0.0, 0.0, 0.0), "ring", "ring")


def fight(samples, ticks=1000, **config):
    b = Battle(("A", "B"), 0.001, BattleConfig(**config))
    b.advance(samples, ticks)
    return b, b.drain_events()


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def test_sustained_push_scores_once():
    b, events = fight([contact(t, 10.0) for t in range(100, 900)])
    impact, = kinds(events, "impact")
    encounter, = kinds(events, "encounter")
    assert impact.impulse == pytest.approx(0.3) and encounter.impulse == pytest.approx(8.0)
    assert (impact.start_tick, encounter.end_tick) == (100, 899)


def test_gap_decides_one_or_two_encounters():
    _, two = fight([contact(t) for t in (*range(100, 105), *range(125, 130))])
    _, one = fight([contact(t) for t in (*range(100, 105), *range(120, 125))])
    assert len(kinds(two, "encounter")) == len(kinds(two, "impact")) == 2
    assert len(kinds(one, "encounter")) == len(kinds(one, "impact")) == 1


def test_damage_split_cap_and_threshold():
    b, _ = fight([contact(t, share=1.0) for t in range(5)])
    assert b.health["A"] == 100 and b.health["B"] < 100          # B was parked
    b, _ = fight([contact(t, 1e5) for t in range(5)])
    assert b.health == {"A": 75.0, "B": 75.0}
    b, _ = fight([contact(t, speed=0.1) for t in range(5)])
    assert b.health == {"A": 100.0, "B": 100.0}


def test_termination_flushes_and_handles_ties():
    b, events = fight([contact(t) for t in range(90, 100)], round_seconds=0.1)
    assert b.over and b.result == "tie" and [e.kind for e in events] == ["impact", "encounter", "round_over"]
    b, _ = fight([contact(t, 1e5, share=1.0) for t in range(5)], health=20.0)
    assert b.over and b.result == "A"


def test_walls_never_score():
    b, events = fight([replace(contact(5), b="wall")])
    assert not events and b.health == {"A": 100.0, "B": 100.0}


def scenario(name, a="prototype_a", b="prototype_a", spin=0.0):
    m = Match.from_scenario(name, {"A": resolve(a, spin=spin), "B": resolve(b, spin=spin)})
    peak_ring, tilt, samples = 0.0, 0.0, []
    drain = m.sim.drain_contacts
    m.sim.drain_contacts = lambda: _tee(samples, drain())
    events = []
    while m.sim.time < SCENARIOS[name].seconds:
        events += m.advance()
        r = m.snapshot.robots["A"]
        peak_ring = max(peak_ring, abs(r.ring_speed))
        tilt = max(tilt, float(np.hypot(*r.quat_wxyz[1:3])))
    m.battle.finish()
    return m, events + m.battle.drain_events(), samples, peak_ring, tilt


def _tee(store, got):
    store.extend(got)
    return got


def test_wall_hit_is_seen_but_harmless():
    m, events, samples, _, _ = scenario("wall")
    assert any(s.b == "wall" for s in samples)
    assert not kinds(events, "impact") and m.battle.health["A"] == 100


@pytest.mark.parametrize("a, spins", [("prototype_a", False), ("prototype_b", True)])
def test_glancing_hit(a, spins):
    m, events, samples, ring, tilt = scenario("glancing", a)
    # The robots may brush again while still driving; only the first hit is hard enough to score.
    assert len([e for e in kinds(events, "impact") if e.damage_a > 0]) == 1 and tilt < 0.02
    assert (ring > 1.0) == spins
    e = kinds(events, "encounter")[0]
    assert e.impulse_on_b[0] > 0 and e.part_a == "tri_arc_v1"
    assert np.linalg.norm(e.impulse_on_b) <= e.impulse + 1e-9


def test_impulse_matches_momentum_change():
    """Head-on, the contact impulse must explain A's change of momentum up to drive forces."""
    m = Match.from_scenario("head_on", {k: resolve("prototype_a", spin=0.0) for k in "AB"})
    states, samples = [m.sim.snapshot()], []
    while m.sim.time < 1.6:
        m.sim.step({k: p(m.sim.snapshot()) for k, p in m.policies.items()}, 1)
        states.append(m.sim.snapshot())
        samples += m.sim.drain_contacts()
    first = samples[0].tick
    burst = [s for s in samples if s.tick < first + 6]
    impulse = sum(s.force_on_b[0] for s in burst) * 0.001
    va, vb = states[first].robots["A"].velocity_world[0], states[first + 6].robots["A"].velocity_world[0]
    assert impulse == pytest.approx(0.82 * (va - vb), rel=0.05)


def test_sustained_push_in_physics():
    m, events, *_ = scenario("push", "prototype_a", "prototype_a")
    assert len([e for e in kinds(events, "impact") if e.damage_b > 0]) == 1
    assert m.snapshot.robots["B"].position[0] > 0
