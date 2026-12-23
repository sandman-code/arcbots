"""Recoil kick: after a hit the robot drives itself the way it was knocked."""
import math
from dataclasses import replace

import numpy as np
import pytest

from arcbots_sim.__main__ import main
from arcbots_sim.catalog import resolve
from arcbots_sim.config import ControllerConfig, SimConfig
from arcbots_sim.drive import Command, SensorObservation, WheelSpeedController
from arcbots_sim.match import Match, drive_toward
from arcbots_sim.recording import Run
from arcbots_sim.runtime import Spawn


def config(speed):
    return replace(SimConfig(), controller=ControllerConfig(recoil_speed=speed))


@pytest.mark.parametrize("heading, accel", [(0.0, (-200.0, 0.0)), (math.pi / 2, (0.0, 200.0)), (math.pi, (200.0, 0.0))])
def test_direction_comes_from_the_accelerometer(heading, accel):
    """The same knock toward drive-frame -x, felt at three headings."""
    c = WheelSpeedController(resolve("palm_attack"), ControllerConfig(recoil_speed=1.2), 0.005)

    def feel(t, a=(0.0, 0.0), cmd=Command(0.6)):
        return c.shape(SensorObservation(t, (0.0,) * 3, heading, a), cmd)
    assert feel(0.0) == Command(0.6)
    assert feel(1.0, accel).release and feel(1.02).release
    out = feel(1.05)
    assert (out.vx, out.vy) == pytest.approx((-1.2, 0.0), abs=1e-9)
    assert feel(1.1, cmd=Command(release=True)).release      # cutting power cancels it
    assert feel(1.11) == Command(0.6)


def thrown(name, speed):
    out = []
    for k in range(4):
        b = resolve(name)
        m = Match({"A": b, "B": b}, {}, config=config(speed),
                  spawns={"A": Spawn(-0.32, 0, 2.4 * k), "B": Spawn(0.32, 0, 1 + 3.8 * k)})

        def charge(me, angle):
            return lambda s: (drive_toward(s.robots[me], angle, 0.6)
                              if s.time >= 0.35 and m.battle.contact_started is None else Command())
        m.policies = {"A": charge("A", 0.0), "B": charge("B", math.pi)}
        start, far = None, 0.0
        while m.sim.time < 2.2 and (start is None or m.sim.time < start + 0.7):
            m.advance()
            p = np.array([r.position[:2] for r in m.snapshot.robots.values()])
            if start is None and m.battle.contact_started is not None:
                start, origin = m.sim.time, p
            if start is not None:
                far = max(far, np.linalg.norm(p - origin, axis=1).mean())
        out.append(far)
    return float(np.mean(out))


@pytest.mark.parametrize("name", ["palm_attack", "prototype_a"])
def test_recoil_throws_farther(name):
    off, on = thrown(name, 0.0), thrown(name, 1.2)
    print(f"{name}: {100 * off:.0f} cm coasting, {100 * on:.0f} cm with recoil")
    assert on > 1.4 * off


def test_option_reaches_the_recording(tmp_path, capsys):
    for name, args, want in (("on", [], 1.2), ("off", ["--recoil", "0"], 0.0)):
        out = tmp_path / name
        assert main(["run", "--a", "palm_attack", "--b", "palm_attack", "--seconds", "1.5", "--out", str(out), *args]) == 0
        run = Run(out)
        assert run.manifest["sim_config"]["controller"]["recoil_speed"] == want and run.rerun()["reproduced"]
    assert main(["run", "--recoil", "9"]) == 1 and "between 0 and 2" in capsys.readouterr().err
