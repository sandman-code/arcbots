import mujoco
import numpy as np
import pytest

from arcbots_sim.assembly import (AssemblyError, Instance, assemble, chassis_inertials, combine_inertials,
                                  mass_report, robot_xml, signed_distance)
from arcbots_sim.catalog import resolve
from arcbots_sim.config import SimConfig
from arcbots_sim.drive import Command


def pair(a, b):
    return assemble([Instance("A", resolve(a)), Instance("B", resolve(b))])


def test_identical_builds_coexist():
    asm = pair("prototype_a", "prototype_a")
    a, b = asm.robots
    assert not set(a.bodies) & set(b.bodies) and not set(a.actuators) & set(b.actuators)
    assert asm.model.nu == 6 and asm.model.njnt == 8
    ra, rb = mass_report(asm).values()
    assert ra["mass_kg"] == pytest.approx(rb["mass_kg"]) == pytest.approx(0.82)


def test_passive_ring_adds_exactly_one_hinge():
    fixed, passive = pair("prototype_a", "prototype_a").model, pair("prototype_a", "prototype_b").model
    assert passive.njnt == fixed.njnt + 1 and passive.nv == fixed.nv + 1
    hinge = passive.joint("B/ring_hinge")
    assert hinge.type[0] == mujoco.mjtJoint.mjJNT_HINGE and not passive.jnt_limited[hinge.id]
    assert np.allclose(hinge.axis, [0, 0, 1])
    assert passive.body_mass.sum() == pytest.approx(fixed.body_mass.sum())


def test_battery_mass_shifts_total(catalog, edit):
    before = mass_report(assemble([Instance("A", catalog.resolve("prototype_a"))]))["A"]
    edit("batteries/pack_est_v1.yaml", "mass_kg: 0.110", "mass_kg: 0.160")
    after = mass_report(assemble([Instance("A", catalog.resolve("prototype_a"))]))["A"]
    assert after["mass_kg"] - before["mass_kg"] == pytest.approx(0.05, abs=1e-9)
    assert after["com_m"][2] > before["com_m"][2]


def test_combined_inertia_matches_mujoco_fusion():
    """Independent check: let MuJoCo's own compiler fuse the same rigid parts."""
    items = chassis_inertials(resolve("prototype_a"))
    bodies = ""
    for mass, com, inertia, rot in items:
        i = rot @ inertia @ rot.T
        full = " ".join(map(repr, (i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2])))
        bodies += (f'<body><inertial pos="{com[0]!r} {com[1]!r} {com[2]!r}" mass="{mass}" '
                   f'fullinertia="{full}"/></body>')
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><compiler fusestatic="true"/><worldbody><body><freejoint/>'
        f'<inertial pos="0 0 0" mass="1e-9" diaginertia="1e-12 1e-12 1e-12"/>{bodies}</body></worldbody></mujoco>')
    assert m.nbody == 2
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    r = d.ximat[1].reshape(3, 3)
    mass, com, inertia = combine_inertials(items)
    assert m.body_mass[1] == pytest.approx(mass, rel=1e-6)
    assert np.allclose(d.xipos[1], com, atol=1e-8)
    assert np.allclose(r @ np.diag(m.body_inertia[1]) @ r.T, inertia, atol=1e-9)


@pytest.mark.parametrize("name", ["prototype_a", "alternate", "cad_example", "palm_attack"])
def test_visuals_add_no_mass_or_contacts(name):
    m = pair(name, name).model
    visual = m.geom_group == 1
    assert visual.any() and not m.geom_contype[visual].any() and not m.geom_conaffinity[visual].any()
    parts = resolve(name).parts
    expected = sum(p["mass_kg"] for p in parts.values()) + 2 * (parts["wheel"]["mass_kg"] + parts["motor"]["mass_kg"])
    assert m.body_mass.sum() == pytest.approx(2 * expected)


def test_oversized_wheel_is_rejected_and_old_build_survives(catalog, edit, make_sim):
    sim = make_sim(catalog.resolve("prototype_a", spin=0.0))
    edit("wheels/omni_38_v1.yaml", "radius_m: 0.019", "radius_m: 0.028")
    with pytest.raises(AssemblyError, match="omni_38_v1 does not clear"):
        sim.rebuild([Instance("A", catalog.resolve("prototype_a"))])
    sim.step({"A": Command(0.3)}, 200)
    assert sim.snapshot().robots["A"].position[0] > -0.45


def test_swap_refreshes_ids(make_sim):
    sim = make_sim("prototype_a", "prototype_a")
    sim.step({"A": Command(0.3)}, 100)
    sim.rebuild([Instance("A", resolve("alternate", spin=0.0)), Instance("B", resolve("prototype_a", spin=0.0))])
    a = sim.snapshot().robots["A"]
    assert sim.tick == 0 and a.build_id == "alternate+spin0" and a.position[2] == pytest.approx(0.022)
    sim.step({"A": Command(0.3)}, 500)
    s = sim.snapshot().robots
    assert s["A"].velocity_body[0] > 0.15 and np.abs(s["B"].velocity_world).max() < 1e-3


def test_signed_distance_known_gap():
    """Hub radius 42 mm and wheel inner face at 48 mm leave exactly 6 mm."""
    asm = assemble([Instance("A", resolve("prototype_a"))])
    d = mujoco.MjData(asm.model)
    mujoco.mj_kinematics(asm.model, d)
    hub = next(g for g in range(asm.model.ngeom) if asm.model.geom(g).name.startswith("A/chassis_col"))
    point = np.array([[0.048, 0, 0], [0.042, 0, 0], [0, 0, 0]]) + d.geom_xpos[hub]
    assert np.allclose(signed_distance(asm.model, d, hub, point), [0.006, 0, -0.010], atol=1e-9)


def test_mesh_recess_is_open_and_lobes_are_solid():
    """A probe just outside the band, beside a lobe, is free but inside the ring's convex hull."""
    asm = assemble([Instance("A", resolve("cad_example"))])
    m, d = asm.model, mujoco.MjData(asm.model)
    mujoco.mj_kinematics(m, d)
    ring = [g for g in range(m.ngeom) if asm.geom_part[g] == "tri_arc_cad_v1"]
    assert len(ring) > 20
    z = d.xpos[asm.robots[0].ring_body, 2]

    def at(r, deg):
        return np.array([[r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg)), z]])

    def gap(p):
        return min(signed_distance(m, d, g, p)[0] for g in ring)
    recess = at(0.0775, 20)
    assert gap(recess) > 0.001
    assert gap(at(0.086, 0)) < 0
    # Inside the hull: in every direction, some ring vertex reaches further than the probe.
    vertices = []
    for g in ring:
        mesh = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        vertices.append(m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    turn = np.linspace(0, 2 * np.pi, 720)
    directions = np.c_[np.cos(turn), np.sin(turn)]
    assert ((np.vstack(vertices)[:, :2] @ directions.T).max(0) > (recess[:, :2] @ directions.T)[0]).all()


def test_mesh_units_and_alignment():
    asm = assemble([Instance("A", resolve("cad_example"))])
    m, d = asm.model, mujoco.MjData(asm.model)
    mujoco.mj_kinematics(m, d)
    mesh = m.mesh("A/ring_mesh0").id
    g = int(np.flatnonzero(m.geom_dataid == mesh)[0])
    a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
    v = m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - d.xpos[asm.robots[0].ring_body]
    assert np.allclose([v[:, 2].min(), v[:, 2].max()], [-0.009, 0.009], atol=1e-5)
    assert np.hypot(v[:, 0], v[:, 1]).max() == pytest.approx(0.090, abs=5e-4)


def test_generated_mjcf_loads_alone():
    m = mujoco.MjModel.from_xml_string(robot_xml(resolve("prototype_b"), "1 0 0 1", SimConfig()))
    assert m.njnt == 5
