import json

import numpy as np
import pytest

from arcbots_sim.__main__ import main
from arcbots_sim.assembly import Instance
from arcbots_sim.catalog import resolve
from arcbots_sim.config import SimConfig
from arcbots_sim.drive import Command
from arcbots_sim.experiments import CALIBRATION_COLUMNS, load_calibration, measure
from arcbots_sim.match import SCENARIOS, Match, PursuitBot
from arcbots_sim.recording import Recorder, Run
from arcbots_sim.runtime import Simulation, SimulationError, Spawn

PAIR = {"A": resolve("prototype_a"), "B": resolve("prototype_b")}


@pytest.mark.parametrize("name", sorted(set(SCENARIOS) - {"pursuit"}))
def test_every_scenario_is_stable(name):
    """Simulation raises on nonfinite state, MuJoCo warnings or initial penetration."""
    m = Match.from_scenario(name, PAIR)
    m.run(SCENARIOS[name].seconds)
    for r in m.sim.snapshot().robots.values():
        assert np.abs(r.position[:2]).max() < 1.0 and abs(r.position[2] - 0.019) < 0.002


def test_pursuit_is_bounded_and_fights():
    m = Match.from_scenario("pursuit", PAIR, seed=3, jitter=0.02)
    bot = PursuitBot("A", "B")
    events = []
    for _ in range(250):
        events += m.advance()
        c = bot(m.snapshot)
        assert np.hypot(c.vx, c.vy) <= bot.speed + 1e-9 and abs(c.yaw_rate) <= bot.turn_rate
    assert len([e for e in events if e.kind == "impact"]) >= 2


def test_reset_restores_the_round():
    m = Match.from_scenario("glancing", PAIR)
    start = m.sim.qpos()
    first = [e.to_dict() for e in m.run(1.5)]
    end = m.sim.qpos()
    m.reset()
    assert np.array_equal(m.sim.qpos(), start) and m.battle.health == {"A": 100.0, "B": 100.0}
    r = m.sim.snapshot().robots["A"]
    assert m.sim.tick == 0 and not r.pwm.any() and not r.wheel_load.any() and not r.velocity_world.any()
    assert [e.to_dict() for e in m.run(1.5)] == first and np.array_equal(m.sim.qpos(), end)


def test_seed_controls_jitter(make_sim):
    a, b, c = (make_sim(seed=s, jitter=0.02).qpos() for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_commands_wait_for_the_input_tick(make_sim):
    sim = make_sim()
    sim.step(None, 1)
    sim.step({"A": Command(0.5)}, 19)
    assert not sim.snapshot().robots["A"].wheel_targets.any()
    sim.step(None, 1)
    assert sim.snapshot().robots["A"].wheel_targets.any()


def test_overlapping_spawn_is_refused():
    with pytest.raises(SimulationError, match="initial penetration"):
        Simulation([Instance(k, b) for k, b in PAIR.items()], spawns={"A": Spawn(0, 0, 0), "B": Spawn(0.1, 0, 0)})


def test_snapshots_are_copies(make_sim):
    sim = make_sim()
    s = sim.snapshot()
    s.robots["A"].position[:] = 99
    assert sim.snapshot().robots["A"].position[0] == pytest.approx(-0.45)


def test_period_must_be_whole_ticks():
    with pytest.raises(ValueError):
        SimConfig(timestep=0.0015).ticks(0.005)


def test_record_and_rerun(tmp_path):
    Match.from_scenario("glancing", PAIR, seed=7, recorder=Recorder(tmp_path / "r", "glancing")).run(1.2)
    run = Run(tmp_path / "r")
    assert run.manifest["seed"] == 7 and run.manifest["versions"]["mujoco"] and run.manifest["build_digests"]
    assert len(run.poses) == len(run.ticks) == 61
    result = run.rerun()
    assert result["reproduced"] and result["events_match"]


def test_rerun_detects_tampering(tmp_path):
    Match.from_scenario("straight", PAIR, recorder=Recorder(tmp_path / "r")).run(0.5)
    path = tmp_path / "r" / "inputs.csv"
    path.write_text(path.read_text().replace("0.4", "0.3"))
    assert not Run(tmp_path / "r").rerun()["reproduced"]


def test_measure_marks_missed_contact():
    row = measure({"A": PAIR["A"], "B": PAIR["A"]}, "rest", seconds=0.2)
    assert row["status"] == "missed_contact" and row["impulse_ns"] is None


def test_cli(tmp_path, capsys):
    assert main(["inspect", "prototype_a", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mass"]["mass_kg"] == pytest.approx(0.82)
    out = tmp_path / "cmp"
    assert main(["compare", "--mounts", "fixed", "passive", "--seed", "7", "--out", str(out)]) == 0
    lines = (out / "comparison.csv").read_text().splitlines()
    assert len(lines) == 3 and "prototype_a+passive" in lines[2]
    assert main(["replay", str(out / "fixed"), "--headless"]) == 0
    assert main(["inspect", "nope"]) == 1
    assert "no such catalog entry" in capsys.readouterr().err


def test_calibration_import(tmp_path):
    path = tmp_path / "c.csv"
    head = "# synthetic\n" + ",".join(CALIBRATION_COLUMNS) + "\n"
    path.write_text(head + "0.0,0,0,0,7.4,0,0,0,0,0,0\n0.01,0.5,0.5,0.5,,1,1,1,,,\n")
    data = load_calibration(path)
    assert np.isnan(data["battery_v"][1]) and np.isnan(data["x_m"][1])
    path.write_text(head + "0.0,2,0,0,7.4,0,0,0,0,0,0\n")
    with pytest.raises(ValueError, match="pwm0"):
        load_calibration(path)


def test_keyboard_mapping():
    glfw = pytest.importorskip("glfw")
    from arcbots_sim.viewer import keyboard_command

    def press(*keys, **kw):
        return keyboard_command(lambda k: k in keys, **kw)
    assert press() == Command()
    assert press(glfw.KEY_W).vx > 0 and press(glfw.KEY_A).vy > 0 and press(glfw.KEY_Q).yaw_rate > 0
    both = press(glfw.KEY_W, glfw.KEY_D)
    assert np.hypot(both.vx, both.vy) == pytest.approx(0.6)
    assert press(glfw.KEY_W, glfw.KEY_SPACE).release
    # Camera looking along world +y, robot reset facing world -x: "away" is its right.
    c = press(glfw.KEY_W, camera_yaw=np.pi / 2, drive_yaw=np.pi)
    assert (c.vx, c.vy) == pytest.approx((0, -0.6), abs=1e-9)
    assert press(glfw.KEY_Q, spin=-10.0).yaw_rate < 0
