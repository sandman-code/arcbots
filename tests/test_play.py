"""Knockback, hit coast and dash: the things that make fights lively."""
import math

import numpy as np
import pytest

from arcbots_sim.catalog import resolve
from arcbots_sim.config import ArenaConfig, ControllerConfig, SimConfig
from arcbots_sim.drive import Command
from arcbots_sim.match import Match, Script
from arcbots_sim.recording import Recorder, Run
from arcbots_sim.runtime import Spawn


def robot(sim, name="A"):
    return sim.snapshot().robots[name]


def test_hard_driving_is_not_mistaken_for_a_hit(make_sim):
    sim = make_sim(resolve("prototype_a"), spawns={"A": Spawn(0, 0, 0)})
    for k in range(30):   # full reversals, spin changes and dashes
        sign = 1 if k % 2 else -1
        for _ in range(5):
            sim.step({"A": Command(sign * 1.0, 0.3 * sign, -20.0 * (k % 3), dash=True)}, 20)
            assert robot(sim).coasting == 0


def test_wall_hit_coasts_then_recovers(make_sim):
    sim = make_sim(resolve("prototype_a"), spawns={"A": Spawn(0.4, 0, 0)})
    sim.step(None, 400)
    seen = []
    for _ in range(100):
        sim.step({"A": Command(0.6)}, 20)
        seen.append(robot(sim))
    first = next(k for k, r in enumerate(seen) if r.coasting > 0)
    assert not seen[first].pwm.any() and seen[first].coasting <= 0.4
    assert min(r.velocity_world[0] for r in seen[first:first + 5]) < -0.1   # ricochet
    assert any(r.coasting == 0 and r.pwm.any() for r in seen[first:first + 25])


def test_dash_is_faster_and_cools_down(make_sim):
    c = ControllerConfig()
    top = {}
    for dash in (False, True):
        sim = make_sim(resolve("prototype_a"), spawns={"A": Spawn(-0.8, 0, 0)})
        sim.step(None, 400)
        speeds = []
        for _ in range(50):
            sim.step({"A": Command(0.6, dash=dash)}, 20)
            speeds.append(math.hypot(*robot(sim).velocity_world[:2]))
            if dash:
                assert robot(sim).dashing == (len(speeds) * 0.02 < c.dash_time - 1e-9)
        top[dash] = max(speeds)
        assert robot(sim).yaw_rate == pytest.approx(30, rel=0.1)
    assert top[True] > 1.5 * top[False]
    assert robot(sim).dash_wait == pytest.approx(c.dash_cooldown - 1.0, abs=0.021)
    assert speeds[-1] < 0.75   # holding the key does not repeat it before the cooldown


def test_dash_without_a_direction_is_not_spent(make_sim):
    sim = make_sim()
    sim.step({"A": Command(dash=True)}, 100)
    assert robot(sim).dash_wait == 0


def thrown(hit_coast, damping):
    """Mean distance the robots travel backwards after meeting, m."""
    from dataclasses import replace
    config = replace(SimConfig(), controller=replace(ControllerConfig(), hit_coast=hit_coast))
    out = []
    for shift in (0.0, 0.013, 0.026, 0.039):
        a = resolve("prototype_a")
        d = a.to_dict()
        d["parts"]["ring"]["contact_damping_ratio"] = damping
        from arcbots_sim.catalog import Catalog
        a = Catalog().from_dict(d)
        m = Match({"A": a, "B": a}, {}, config=config, arena=ArenaConfig(),
                  spawns={"A": Spawn(-0.45, 0, 0), "B": Spawn(0.45 + shift, 0, math.pi)})

        def driver(snap):
            if snap.time < 0.4 or m.battle.contact_started is not None:
                return Command()
            return Command(0.6)
        m.policies = {"A": driver, "B": driver}
        gap, start = [], None
        while m.sim.time < 2.4 and (start is None or m.sim.time < start + 0.8):
            m.advance()
            if start is None and m.battle.contact_started is not None:
                start = m.sim.time
            if start is not None:
                r = m.snapshot.robots
                gap.append(r["B"].position[0] - r["A"].position[0])
        out.append((max(gap) - gap[0]) / 2)
    return float(np.mean(out))


def test_springy_rings_and_coasting_throw_robots_much_farther():
    today, rigid = thrown(0.4, 0.2), thrown(0.0, 1.0)
    print(f"thrown {100 * today:.0f} cm, before {100 * rigid:.0f} cm")
    assert today > 0.2 and today > 3 * rigid


def test_dash_is_recorded(tmp_path):
    a = resolve("prototype_a")
    script = Script([(0.0, Command()), (0.3, Command(0.6, dash=True))])
    Match({"A": a, "B": a}, {"A": script}, recorder=Recorder(tmp_path / "r")).run(1.0)
    run = Run(tmp_path / "r")
    assert any(c.dash for c in run.inputs["A"].values()) and run.rerun()["reproduced"]
