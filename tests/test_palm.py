"""The 5.5 inch robot, and scoring that is fair to light robots."""
import pytest

from arcbots_sim.assembly import Instance, assemble, mass_report
from arcbots_sim.battle import Battle
from arcbots_sim.catalog import resolve
from arcbots_sim.config import BattleConfig
from arcbots_sim.experiments import robot_spin_facts
from arcbots_sim.match import Match
from arcbots_sim.runtime import ContactSample


def test_fits_in_one_hand():
    build = resolve("palm_attack")
    assert 0.127 <= 2 * robot_spin_facts(build)["rim_m"] <= 0.1524   # 5 to 6 inches
    assert 0.2 < mass_report(assemble([Instance("A", build)]))["A"]["mass_kg"] < 0.4


def test_same_knock_hurts_the_same_at_any_weight():
    def health(mass):
        b = Battle(("A", "B"), 0.001, BattleConfig(min_impulse=0.0), {"A": mass, "B": mass})
        f = 1000.0 * mass
        b.advance([ContactSample(0, "A", "B", f, (f, 0, 0), 1.0, 0.5, (0, 0, 0), "r", "r")], 100)
        return b.health["A"]
    assert health(0.3) == pytest.approx(health(0.9)) and health(0.3) < 100


def test_rebuild_updates_the_mass():
    big, small = resolve("prototype_a"), resolve("palm_attack")
    m = Match({"A": big, "B": big}, {})
    before = dict(m.battle._scale)
    m.rebuild({"A": small, "B": big})
    assert m.battle._scale["A"] > 2 * before["A"] and m.battle._scale["B"] == before["B"]


def test_small_robots_finish_a_round():
    a = resolve("palm_attack")
    m = Match.from_scenario("pursuit", {"A": a, "B": a}, seed=1, jitter=0.02)
    m.run(45.0)
    assert m.battle.over and 8 < m.sim.time < 45
