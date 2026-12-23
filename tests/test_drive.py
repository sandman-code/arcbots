import sys
from pathlib import Path

import numpy as np
import pytest

from arcbots_sim.assembly import quat_to_mat
from arcbots_sim.catalog import resolve
from arcbots_sim.config import ControllerConfig
from arcbots_sim.drive import (RPM, Command, SensorObservation, WheelSpeedController, drive_matrix,
                               effective_voltage, limit_targets, motor_torque, traction_forces)
from arcbots_sim.runtime import Spawn

ANGLES = np.radians([0, 120, 240])
AXLES = np.c_[0.055 * np.cos(ANGLES), 0.055 * np.sin(ANGLES), np.zeros(3)]
S60 = np.sqrt(3) / 2


def test_wheel_targets_by_hand():
    m = drive_matrix(AXLES, ANGLES, 0.019) * 0.019
    assert np.allclose(m @ [1, 0, 0], [0, -S60, S60])
    assert np.allclose(m @ [0, 1, 0], [1, -0.5, -0.5])
    assert np.allclose(m @ [0, 0, 1], [0.055] * 3)


def test_matches_existing_sandbox_kinematics():
    """sandbox/kinematics.py uses screen axes (y down, yaw clockwise) and puts wheel 1 at the top."""
    path = str(Path(__file__).parents[1] / "sandbox")
    sys.path.insert(0, path)
    try:
        import kinematics as old
    finally:
        sys.path.remove(path)
    angles = np.radians([-90, 30, 150])   # its wheels, seen in our y-up axes
    axles = np.c_[old.d * np.cos(angles), old.d * np.sin(angles), np.zeros(3)]
    ours = drive_matrix(axles, angles, old.r)
    for vx, vy, w in ((0.4, 0, 0), (0, 0.4, 0), (0, 0, 2.0), (0.2, -0.3, 1.5)):
        assert np.allclose(ours @ [vx, vy, w], old.fk(-w, vx, -vy))


def test_targets_scale_together():
    t = np.array([10.0, -40.0, 20.0])
    assert np.allclose(limit_targets(t, 20.0), t / 2) and np.allclose(limit_targets(t, 50.0), t)


def motor(voltage, speed, **kw):
    return float(motor_torque(voltage, speed, 6.0, 1000.0, 0.03, 0.02, **kw))


def test_motor_model():
    free = 1000 * RPM
    assert motor(6, free) == pytest.approx(0) and motor(-6, -free) == pytest.approx(0)
    assert motor(6, 0) == 0.02 and motor(-6, 0) == -0.02                 # stall, clamped
    assert motor(3, 0) == pytest.approx(0.015)
    assert motor(3, 10) == pytest.approx(-motor(-3, -10))
    assert motor(0, 30) < 0 < motor(0, -30)                              # active braking
    assert motor(6, 50, coast=True) == 0


def test_effective_voltage():
    def v(pwm):
        return float(effective_voltage(pwm, 7.4, 1.8, 0.03, 6.0))
    assert v(0.02) == 0 and v(0.1) == 0                                  # deadband, then driver drop
    assert v(1) == pytest.approx(5.6) and v(-1) == pytest.approx(-5.6)
    assert float(effective_voltage(1, 12, 1.8, 0.03, 6.0)) == 6.0


def test_controller_anti_windup_and_release():
    c = WheelSpeedController(resolve("prototype_a", spin=0.0), ControllerConfig(), 0.005)
    for k in range(2000):
        out = c.update(SensorObservation(k * 0.005, (0.0,) * 3), Command(2.0))
    assert max(np.abs(out.pwm)) <= 1 and np.abs(c.integral).max() < 0.05
    assert c.update(SensorObservation(0, (0.0,) * 3), Command(release=True)).coast
    assert not c.integral.any()


def test_nonfinite_command_rejected():
    with pytest.raises(ValueError):
        Command(float("nan"))


def test_traction_law():
    rng = np.random.default_rng(1)
    n = 500
    a = rng.uniform(0, 2 * np.pi, n)
    radial = np.c_[np.cos(a), np.sin(a), rng.uniform(-0.2, 0.2, n)]
    v = np.c_[rng.normal(0, 1, (n, 2)), np.zeros(n)]
    load, mu = rng.uniform(0, 5, n), np.tile([0.8, 0.08], (n, 1))
    f, slip = traction_forces(load, v, radial, mu, np.tile([20.0, 5.0], (n, 1)))
    assert (f * v).sum(1).max() <= 1e-12                                 # never adds power
    assert not f[:, 2].any()
    t = np.c_[-np.sin(a), np.cos(a), np.zeros(n)]
    p = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    ellipse = ((f * t).sum(1) / (0.8 * load)) ** 2 + ((f * p).sum(1) / (0.08 * load)) ** 2
    assert ellipse.max() <= 1 + 1e-9
    zero, _ = traction_forces(np.zeros(1), v[:1], radial[:1], mu[:1], np.array([[20.0, 5.0]]))
    assert not zero.any()


@pytest.mark.parametrize("cmd, axis", [(Command(0.4), 0), (Command(-0.4), 0), (Command(0, 0.4), 1),
                                       (Command(0, -0.4), 1), (Command(0, 0, 4.0), 2), (Command(0, 0, -4.0), 2)])
def test_robot_follows_each_axis(make_sim, cmd, axis):
    sim = make_sim(spawns={"A": Spawn(0, 0, 0)})
    sim.step({"A": cmd}, 1000)
    r = sim.snapshot().robots["A"]
    got = np.array([r.velocity_body[0], r.velocity_body[1], r.yaw_rate])
    want = np.array([cmd.vx, cmd.vy, cmd.yaw_rate])
    assert got[axis] == pytest.approx(want[axis], rel=0.15)
    assert np.abs(np.delete(got, axis)).max() < 0.03


def test_rest_stays_put(make_sim):
    sim = make_sim("prototype_a", "prototype_b")
    start = sim.snapshot().robots["A"].position
    sim.step(None, 1000)
    r = sim.snapshot().robots["A"]
    assert np.abs(r.position - start).max() < 5e-4 and np.abs(r.wheel_speeds).max() < 1e-2
    assert r.wheel_load.sum() == pytest.approx(0.82 * 9.81, rel=1e-3)    # no double support


def test_coast_slows_gradually_and_brake_is_faster(make_sim):
    speeds = {}
    for name, cmd in (("coast", Command(release=True)), ("brake", Command())):
        sim = make_sim()
        sim.step({"A": Command(0.5)}, 800)
        sim.step({"A": cmd}, 200)
        speeds[name] = sim.snapshot().robots["A"].velocity_body[0]
        if name == "coast":
            assert not sim.snapshot().robots["A"].motor_torque.any()
    assert 0.2 < speeds["coast"] < 0.5 and speeds["brake"] < speeds["coast"] - 0.1


def test_airborne_has_no_traction(make_sim):
    sim = make_sim(spawns={"A": Spawn(0, 0, 0, lift=0.3)})
    sim.step({"A": Command(0.5)}, 200)
    r = sim.snapshot().robots["A"]
    assert not r.wheel_load.any() and not r.wheel_force.any()
    # Spinning wheels pitch the chassis, so follow the centre of mass, 7.63 mm above the origin.
    com_offset = quat_to_mat(r.quat_wxyz) @ np.cross(r.angular_velocity_body, [0, 0, 0.00763])
    assert np.abs((r.velocity_world + com_offset)[:2]).max() < 1e-5
    assert np.abs(r.wheel_speeds).max() > 10


def test_can_be_pushed_with_zero_command(make_sim):
    sim = make_sim(spawns={"A": Spawn(0, 0, 0)})
    sim.push("A", [0.5, 0, 0])
    power = 0.0
    for _ in range(100):
        sim.step()
        r = sim.snapshot().robots["A"]
        power = max(power, float((r.wheel_slip[:, 0] * (r.wheel_force * drive_dirs(r.yaw)).sum(1)).max()))
    assert r.position[0] > 0.01 and power <= 1e-9


def drive_dirs(yaw):
    a = ANGLES + yaw
    return np.c_[-np.sin(a), np.cos(a), np.zeros(3)]


def test_path_rotates_with_the_world(make_sim):
    ends = []
    for yaw in (0.0, np.pi / 2):
        sim = make_sim(spawns={"A": Spawn(0, 0, yaw)})
        sim.step({"A": Command(0.3, 0.1, 1.0)}, 800)
        ends.append(sim.snapshot().robots["A"].position)
    x, y, z = ends[0]
    assert np.allclose(ends[1], [-y, x, z], atol=1e-6)
