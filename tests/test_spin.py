"""Robots spin all the time, and still have to go where they are told."""
import numpy as np
import pytest

from arcbots_sim.catalog import resolve
from arcbots_sim.drive import Command
from arcbots_sim.experiments import robot_spin_facts, spin_hit
from arcbots_sim.runtime import Spawn


@pytest.mark.parametrize("name", ["prototype_a", "prototype_b", "alternate", "cad_example", "palm_attack"])
def test_default_spin_is_reached_and_held(make_sim, name):
    sim = make_sim(resolve(name), spawns={"A": Spawn(0, 0, 0)})
    sim.step(None, 1000)
    r = sim.snapshot().robots["A"]
    assert r.yaw_rate == pytest.approx(r.spin_target, rel=0.05) and r.spin_target != 0
    assert np.hypot(*r.position[:2]) < 0.01


@pytest.mark.parametrize("spin", [30.0, -16.0])
@pytest.mark.parametrize("angle", [0, 90, 215])
def test_travels_in_any_direction_while_spinning(make_sim, spin, angle):
    a, start = np.radians(angle), 0.7   # the drive frame is the heading at reset
    sim = make_sim("prototype_a", spin=spin, spawns={"A": Spawn(0, 0, start)})
    sim.step(None, 400)
    p = sim.snapshot().robots["A"].position
    sim.step({"A": Command(0.5 * np.cos(a), 0.5 * np.sin(a))}, 1000)
    r = sim.snapshot().robots["A"]
    d = (r.position - p)[:2]
    error = np.angle(np.exp(1j * (np.arctan2(d[1], d[0]) - a - start)))
    assert np.hypot(*d) > 0.3 and abs(np.degrees(error)) < 8
    assert r.yaw_rate == pytest.approx(spin, rel=0.1)


def test_cutting_power_is_not_a_stop_but_braking_is(make_sim):
    """The rollers hardly resist spin, so a released robot keeps turning for seconds."""
    left = {}
    for name, cmd, ticks in (("release", Command(release=True), 1000), ("brake", Command(yaw_rate=-16.0), 600)):
        sim = make_sim("prototype_a", spin=16.0)
        sim.step(None, 600)
        sim.step({"A": cmd}, ticks)
        left[name] = abs(sim.snapshot().robots["A"].yaw_rate)
    assert 10 < left["release"] < 16 and left["brake"] < 1.0


def test_spin_makes_hits_harder():
    def damage(w):
        a = resolve("prototype_a", spin=w)
        return np.mean([spin_hit((a, a, 0.05, s))["damage"] for s in (0.0, 0.013, 0.026)])
    assert damage(18.0) > 1.15 * damage(0.0)


def test_spin_facts():
    f = robot_spin_facts(resolve("prototype_a"))
    assert f["rim_m"] == pytest.approx(0.090) and 1.9e-3 < f["izz"] < 2.6e-3
