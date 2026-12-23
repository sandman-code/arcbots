"""Compose an arena and robot instances into one compiled MuJoCo model.

Each robot is generated as a small MJCF tree from its resolved build, then
attached to the arena with ``MjsFrame.attach_body`` under a unique prefix.

Collision categories (contype / conaffinity):
  floor 1, walls 2, robot structure 4, wheel floor proxy 8.
The visible wheel tread touches walls and opponents but never the floor, so the
condim-1 proxy sphere is the only wheel/floor contact and carries no friction.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mujoco
import numpy as np

from .catalog import UNIT_SCALE, Build, Catalog, inertia_matrix, load_obj
from .config import ArenaConfig, SimConfig

VISUAL_GROUP, COLLISION_GROUP = 1, 3
TEAM_COLORS = ("0.10 0.45 0.95 1", "0.95 0.35 0.10 1", "0.2 0.75 0.3 1", "0.7 0.3 0.8 1")


class AssemblyError(ValueError):
    """The build cannot be assembled. No previously built model is affected."""


@dataclass(frozen=True)
class Instance:
    id: str
    build: Build


@dataclass(frozen=True)
class RobotIds:
    """Runtime IDs for one robot. Valid only for the model they came with."""
    id: str
    chassis: int
    bodies: Tuple[int, ...]
    root_qpos: int
    root_dof: int
    wheel_bodies: np.ndarray
    wheel_qpos: np.ndarray
    wheel_dofs: np.ndarray
    actuators: np.ndarray
    ring_body: int
    ring_qpos: int   # -1 for a fixed ring
    ring_dof: int
    spawn_height: float


@dataclass
class Assembly:
    model: mujoco.MjModel
    instances: Tuple[Instance, ...]
    robots: Tuple[RobotIds, ...]
    arena: ArenaConfig
    config: SimConfig
    geom_robot: np.ndarray           # robot index per geom, -1 for the arena
    geom_wheel: np.ndarray           # flat wheel index for floor proxies, else -1
    geom_part: List[str]             # part ID per geom, "" for the arena
    geom_wall: np.ndarray            # bool per geom


# ------------------------------------------------------------ rigid-body math

def quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def combine_inertials(items):
    """Combine (mass, com, inertia about com, rotation) into one common frame."""
    mass = sum(m for m, *_ in items)
    com = sum(m * np.asarray(c) for m, c, *_ in items) / mass
    total = np.zeros((3, 3))
    for m, c, inertia, rot in items:
        d = np.asarray(c) - com
        total += rot @ inertia @ rot.T + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, total


def _inertial_of(part, pos, rot):
    return part["mass_kg"], pos + rot @ np.array(part["com_m"]), inertia_matrix(part["inertia_kgm2"]), rot


def chassis_inertials(build: Build):
    """Everything rigidly on the frame, including motor housings but not the ring."""
    frame = build.frame
    items = [_inertial_of(frame, np.zeros(3), np.eye(3))]
    for axle in frame["axles"]:
        rot = quat_to_mat(yaw_quat(math.radians(axle["angle_deg"])))
        mount = build.motor["mount"]
        items.append(_inertial_of(build.motor, axle_position(axle) + rot @ np.array(mount["pos_m"]),
                                  rot @ quat_to_mat(mount["quat_wxyz"])))
    for part, site in ((build.driver, "driver_mount"), (build.battery, "battery_mount")):
        mount = part["mount"]
        items.append(_inertial_of(part, np.array(frame[site]["pos_m"]) + np.array(mount["pos_m"]),
                                  quat_to_mat(mount["quat_wxyz"])))
    return items


def axle_position(axle) -> np.ndarray:
    a = math.radians(axle["angle_deg"])
    return np.array([axle["radius_m"] * math.cos(a), axle["radius_m"] * math.sin(a), axle["z_m"]])


def lobed_outline(lobes, base_r, center_r, lobe_r, arc_step=0.009) -> np.ndarray:
    """Closed CCW polyline: a circle of base_r merged with round lobes. Metres."""
    def arc(center, r, a0, a1):
        n = max(2, int(math.ceil(abs(a1 - a0) * r / arc_step)))
        n += n % 2   # even, so the tip of every lobe is a sample
        a = np.linspace(a0, a1, n, endpoint=False)
        return np.c_[center[0] + r * np.cos(a), center[1] + r * np.sin(a)]

    if lobes == 0:
        return arc((0, 0), base_r, 0, 2 * math.pi)
    cos_half = (base_r ** 2 + center_r ** 2 - lobe_r ** 2) / (2 * base_r * center_r)
    if not -1 < cos_half < 1 or center_r + lobe_r <= base_r:
        raise AssemblyError("ring tube: lobes must intersect and stick out of the base circle")
    half = math.acos(cos_half)
    pitch = 2 * math.pi / lobes
    if 2 * half >= pitch:
        raise AssemblyError("ring tube: neighbouring lobes overlap")
    swing = math.atan2(base_r * math.sin(half), base_r * math.cos(half) - center_r)
    pts = []
    for k in range(lobes):
        mid = k * pitch
        c = (center_r * math.cos(mid), center_r * math.sin(mid))
        pts += [arc(c, lobe_r, mid - swing, mid + swing),
                arc((0, 0), base_r, mid + half, mid + pitch - half)]
    return np.vstack(pts)


# ------------------------------------------------------------ MJCF generation

def _s(values) -> str:
    return " ".join(repr(float(v)) for v in np.ravel(values))


def _inertial(body, mass, com, inertia):
    i = inertia
    ET.SubElement(body, "inertial", pos=_s(com), mass=repr(float(mass)),
                  fullinertia=_s([i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]))


def _visual(body, **attrs):
    ET.SubElement(body, "geom", group=str(VISUAL_GROUP), contype="0", conaffinity="0", mass="0", **attrs)


def _structure(body, part_id, friction, solref, **attrs):
    ET.SubElement(body, "geom", name=f"{body.get('name')}_col{len(body)}:{part_id}", group=str(COLLISION_GROUP),
                  contype="4", conaffinity="4", condim="3", mass="0", friction=f"{friction} 0.001 0.0001",
                  solref=_s(solref), rgba="0.2 0.9 0.3 0.6", **attrs)


def _add_mesh(asset, name, verts, faces=None):
    el = ET.SubElement(asset, "mesh", name=name, vertex=_s(verts))
    if faces is not None:
        el.set("face", " ".join(str(int(i)) for i in np.ravel(faces)))


def _part_meshes(build, part, asset, body, color, friction, solref):
    m = part["meshes"]
    rot, pos = quat_to_mat(m["quat_wxyz"]), np.array(m["pos_m"])
    catalog = Catalog(build.root)
    for i, (rel, _) in enumerate(part.assets):
        verts, faces = load_obj(catalog.asset_path(rel, part.id))
        # Units are converted here, once. MuJoCo sees metres in the part frame.
        verts = verts * UNIT_SCALE[m["units"]] @ rot.T + pos
        name = f"{part['kind']}_mesh{i}"
        if i == 0:
            _add_mesh(asset, name, verts, faces)
            _visual(body, type="mesh", mesh=name, rgba=color)
        else:
            _add_mesh(asset, name, verts)
            _structure(body, part.id, friction, solref, type="mesh", mesh=name)


def robot_xml(build: Build, color: str, config: SimConfig) -> str:
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    frame, wheel, motor, ring = build.frame, build.wheel, build.motor, build.ring
    solref = config.impact_solref
    ring_solref = (solref[0], ring["contact_damping_ratio"])

    chassis = ET.SubElement(world, "body", name="chassis")
    ET.SubElement(chassis, "freejoint", name="root")
    _inertial(chassis, *combine_inertials(chassis_inertials(build)))
    for g in frame["geometry"]:
        shape = dict(type=g["type"], size=_s(g["size_m"]), pos=_s(g["pos_m"]), quat=_s(g["quat_wxyz"]))
        _structure(chassis, frame.id, frame["friction"], solref, **shape)
        if "meshes" not in frame.data:
            _visual(chassis, rgba="0.25 0.27 0.30 1", **shape)
    if "meshes" in frame.data:
        _part_meshes(build, frame, asset, chassis, color, frame["friction"], solref)
    top = np.array(frame["battery_mount"]["pos_m"])
    _visual(chassis, type="box", size="0.035 0.0175 0.010", pos=_s(top), rgba=color)
    for y, yaw in ((0.008, -0.7), (-0.008, 0.7)):   # heading arrow
        _visual(chassis, type="box", size="0.013 0.003 0.0015", pos=_s(top + [0.020, y, 0.0115]),
                quat=_s(yaw_quat(yaw)), rgba="1 1 1 1")
    _visual(chassis, type="box", size="0.022 0.003 0.0015", pos=_s(top + [-0.002, 0, 0.0115]), rgba="1 1 1 1")

    contact = ET.SubElement(root, "contact")
    actuator = ET.SubElement(root, "actuator")
    r, half_w = wheel["radius_m"], wheel["width_m"] / 2
    along_x = _s([math.sqrt(0.5), 0, math.sqrt(0.5), 0])   # geom z onto the axle
    for i, axle in enumerate(frame["axles"]):
        b = ET.SubElement(chassis, "body", name=f"wheel{i}", pos=_s(axle_position(axle)),
                          quat=_s(yaw_quat(math.radians(axle["angle_deg"]))))
        # Local +x is radial. Spinning about -x rolls the wheel along z cross radial.
        ET.SubElement(b, "joint", name=f"axle{i}", type="hinge", axis="-1 0 0",
                      armature=repr(motor["rotor_inertia_kgm2"]), damping=repr(motor["bearing_damping_nms"]),
                      frictionloss=repr(motor["bearing_friction_nm"]))
        _inertial(b, wheel["mass_kg"], wheel["com_m"], inertia_matrix(wheel["inertia_kgm2"]))
        ET.SubElement(b, "geom", name=f"tread{i}:{wheel.id}", type="cylinder", size=_s([r, half_w]), quat=along_x,
                      group=str(COLLISION_GROUP), contype="0", conaffinity="6", condim="3", mass="0",
                      friction=f"{wheel['friction']} 0.001 0.0001", solref=_s(solref), rgba="0.2 0.6 0.9 0.6")
        ET.SubElement(b, "geom", name=f"floor_proxy{i}:{wheel.id}", type="sphere", size=_s([r]),
                      group="4", contype="8", conaffinity="0", condim="1", priority="1", mass="0",
                      solref=_s(config.floor_solref), rgba="0.9 0.9 0.2 0.3")
        _visual(b, type="cylinder", size=_s([r, half_w]), quat=along_x, rgba="0.08 0.08 0.08 1")
        marker = ("1 0.2 0.2 1", "0.2 1 0.3 1", "0.3 0.5 1 1")[i % 3]
        _visual(b, type="box", size=_s([half_w + 0.0005, 0.002, r * 0.45]), pos=_s([0, 0, r * 0.5]), rgba=marker)
        for k in range(8):
            a = k * math.pi / 4
            _visual(b, type="sphere", size="0.002", rgba="0.75 0.75 0.75 1",
                    pos=_s([0, (r - 0.0015) * math.sin(a), (r - 0.0015) * math.cos(a)]))
        ET.SubElement(contact, "exclude", body1="ring", body2=f"wheel{i}")
        for j in range(i):
            ET.SubElement(contact, "exclude", body1=f"wheel{j}", body2=f"wheel{i}")
        ET.SubElement(actuator, "motor", name=f"motor{i}", joint=f"axle{i}", gear="1")
    ET.SubElement(contact, "exclude", body1="chassis", body2="ring")

    mount = ring["mount"]
    rb = ET.SubElement(chassis, "body", name="ring", quat=_s(mount["quat_wxyz"]),
                       pos=_s(np.array(frame["ring_mount"]["pos_m"]) + mount["pos_m"]))
    if build.mount == "passive":
        bearing = ring["passive_bearing"]
        ET.SubElement(rb, "joint", name="ring_hinge", type="hinge", axis="0 0 1", limited="false",
                      damping=repr(bearing["damping_nms"]), frictionloss=repr(bearing["friction_nm"]))
    _inertial(rb, ring["mass_kg"], ring["com_m"], inertia_matrix(ring["inertia_kgm2"]))
    if "tube" in ring.data:
        t = ring["tube"]
        pts = lobed_outline(t["lobes"], t["base_radius_m"], t["lobe_center_radius_m"], t["lobe_radius_m"])
        for z in t["row_offsets_m"]:
            for p, q in zip(pts, np.roll(pts, -1, axis=0)):
                shape = dict(type="capsule", size=_s([t["tube_radius_m"]]), fromto=_s([*p, z, *q, z]))
                _structure(rb, ring.id, ring["friction"], ring_solref, **shape)
                _visual(rb, rgba=color, **shape)
    else:
        _part_meshes(build, ring, asset, rb, color, ring["friction"], ring_solref)
    for k in range(3):   # spider that carries the ring over the deck, visual only
        a = k * 2 * math.pi / 3 + math.pi / 3
        x, y = 0.071 * math.cos(a), 0.071 * math.sin(a)
        _visual(rb, type="capsule", size="0.002", fromto=_s([0, 0, 0.056, x, y, 0.056]), rgba="0.8 0.8 0.8 1")
        _visual(rb, type="capsule", size="0.002", fromto=_s([x, y, 0, x, y, 0.056]), rgba="0.8 0.8 0.8 1")
    return ET.tostring(root, encoding="unicode")


def arena_xml(arena: ArenaConfig, config: SimConfig) -> str:
    s, h, t = arena.half_size, arena.wall_height / 2, arena.wall_thickness / 2
    walls = "".join(
        f'<geom name="wall{i}" type="box" pos="{x} {y} {h}" size="{sx} {sy} {h}" contype="2" conaffinity="4" '
        f'condim="3" friction="{arena.wall_friction} 0.001 0.0001" solref="{_s((config.impact_solref[0], arena.wall_damping_ratio))}" '
        f'rgba="0.55 0.6 0.65 0.35"/>'
        for i, (x, y, sx, sy) in enumerate((
            (s + t, 0, t, s + 2 * t), (-s - t, 0, t, s + 2 * t), (0, s + t, s, t), (0, -s - t, s, t))))
    return f"""<mujoco model="arcbots">
  <compiler angle="radian"/>
  <option timestep="{config.timestep!r}" integrator="Euler" cone="elliptic" gravity="0 0 -9.81">
    <flag autoreset="disable"/>
  </option>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.35 0.35 0.35"/>
    <map znear="0.01"/></visual>
  <statistic extent="1.5" center="0 0 0"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.74 0.76 0.79" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="10 10" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" type="plane" size="{s} {s} 0.1" material="grid" contype="1" conaffinity="12"
          condim="3" friction="0.5 0.001 0.0001" solref="{_s(config.floor_solref)}"/>
    {walls}
  </worldbody>
</mujoco>"""


# ------------------------------------------------------------------- assemble

def assemble(instances: Sequence[Instance], arena: ArenaConfig = ArenaConfig(),
             config: SimConfig = SimConfig()) -> Assembly:
    instances = tuple(instances)
    ids = [i.id for i in instances]
    if len(set(ids)) != len(ids) or not all(i.isidentifier() for i in ids):
        raise AssemblyError(f"instance ids must be unique identifiers, got {ids}")
    parent = mujoco.MjSpec()
    children = []   # specs must outlive the compile
    try:
        parent.from_string(arena_xml(arena, config))
        for n, inst in enumerate(instances):
            child = mujoco.MjSpec()
            child.from_string(robot_xml(inst.build, TEAM_COLORS[n % len(TEAM_COLORS)], config))
            children.append(child)
            parent.worldbody.add_frame().attach_body(child.find_body("chassis"), f"{inst.id}/", "")
        model = parent.compile()
    except AssemblyError:
        raise
    except ValueError as e:
        raise AssemblyError(f"MuJoCo rejected the model for {ids}: {e}") from None
    out = _map_ids(model, instances, arena, config)
    for robot, inst in zip(out.robots, instances):
        _check_clearances(out, robot, inst)
    return out


def _map_ids(model, instances, arena, config) -> Assembly:
    robots, body_robot = [], np.full(model.nbody, -1)
    geom_wheel = np.full(model.ngeom, -1)
    geom_part = [""] * model.ngeom
    n_wheels = 0
    for n, inst in enumerate(instances):
        prefix = f"{inst.id}/"
        chassis = model.body(prefix + "chassis").id
        bodies = tuple(np.flatnonzero(model.body_rootid == chassis).tolist())
        body_robot[list(bodies)] = n
        count = len(inst.build.frame["axles"])
        wheels = np.array([model.body(f"{prefix}wheel{i}").id for i in range(count)])
        joints = [model.joint(f"{prefix}axle{i}").id for i in range(count)]
        root = model.joint(prefix + "root").id
        hinge = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + "ring_hinge")
        for i, b in enumerate(wheels):
            for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]):
                if model.geom_contype[g] == 8:
                    geom_wheel[g] = n_wheels + i
        n_wheels += count
        robots.append(RobotIds(
            id=inst.id, chassis=chassis, bodies=bodies,
            root_qpos=int(model.jnt_qposadr[root]), root_dof=int(model.jnt_dofadr[root]),
            wheel_bodies=wheels, wheel_qpos=model.jnt_qposadr[joints].copy(),
            wheel_dofs=model.jnt_dofadr[joints].copy(),
            actuators=np.array([model.actuator(f"{prefix}motor{i}").id for i in range(count)]),
            ring_body=model.body(prefix + "ring").id,
            ring_qpos=int(model.jnt_qposadr[hinge]) if hinge >= 0 else -1,
            ring_dof=int(model.jnt_dofadr[hinge]) if hinge >= 0 else -1,
            spawn_height=max(inst.build.wheel["radius_m"] - a["z_m"] for a in inst.build.frame["axles"])))
    for g in range(model.ngeom):
        name = model.geom(g).name
        if ":" in name:
            geom_part[g] = name.split(":", 1)[1]
    geom_wall = np.array([model.geom(g).name.startswith("wall") for g in range(model.ngeom)])
    return Assembly(model, tuple(instances), tuple(robots), arena, config,
                    body_robot[model.geom_bodyid], geom_wheel, geom_part, geom_wall)


def lowest_point(model, data, geom: int) -> float:
    """World z of the lowest point of a geom (exact for the shapes used here)."""
    kind, size = model.geom_type[geom], model.geom_size[geom]
    z, rot = data.geom_xpos[geom, 2], data.geom_xmat[geom].reshape(3, 3)
    T = mujoco.mjtGeom
    if kind == T.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return float(z + (model.mesh_vert[a:a + n] @ rot[2]).min())
    if kind == T.mjGEOM_SPHERE:
        return float(z - size[0])
    if kind == T.mjGEOM_CAPSULE:
        return float(z - size[0] - size[1] * abs(rot[2, 2]))
    if kind == T.mjGEOM_CYLINDER:
        return float(z - size[1] * abs(rot[2, 2]) - size[0] * math.hypot(rot[2, 0], rot[2, 1]))
    return float(z - np.abs(rot[2]) @ size)   # box


def signed_distance(model, data, geom: int, points: np.ndarray) -> np.ndarray:
    """Distance from world points to a geom, negative inside.

    Exact for primitives. For a convex mesh it is the largest face-plane
    distance, which never overstates the gap. Used instead of mj_geomDistance,
    which gives wrong cylinder distances in MuJoCo 3.2.3.
    """
    p = (points - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
    kind, size, T = model.geom_type[geom], model.geom_size[geom], mujoco.mjtGeom
    if kind == T.mjGEOM_SPHERE:
        return np.linalg.norm(p, axis=1) - size[0]
    if kind == T.mjGEOM_CAPSULE:
        return np.hypot(np.hypot(p[:, 0], p[:, 1]), np.maximum(np.abs(p[:, 2]) - size[1], 0)) - size[0]
    if kind == T.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        va, vn = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        fa, fn = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        v = model.mesh_vert[va:va + vn].astype(float)
        tri = v[model.mesh_face[fa:fa + fn]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        n *= np.sign(((tri[:, 0] - v.mean(0)) * n).sum(1))[:, None]   # outward
        return (p @ n.T - (tri[:, 0] * n).sum(1)).max(1)
    if kind == T.mjGEOM_CYLINDER:
        q = np.c_[np.hypot(p[:, 0], p[:, 1]) - size[0], np.abs(p[:, 2]) - size[1]]
    else:   # box
        q = np.abs(p) - size
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def _tread_points(model, data, geom: int) -> np.ndarray:
    """World points covering a wheel cylinder (about 1 mm spacing on its rims)."""
    r, half = model.geom_size[geom][:2]
    a = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    local = [np.c_[f * r * np.cos(a), f * r * np.sin(a), np.full(len(a), z * half)]
             for z in (-1, 1) for f in (0.0, 0.33, 0.67, 1.0)]
    local += [np.c_[r * np.cos(a), r * np.sin(a), np.full(len(a), z * half)] for z in (-0.5, 0.0, 0.5)]
    return np.vstack(local) @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _check_clearances(asm: Assembly, robot: RobotIds, inst: Instance) -> None:
    m, a, d = asm.model, asm.arena, mujoco.MjData(asm.model)
    d.qpos[robot.root_qpos:robot.root_qpos + 7] = [0, 0, robot.spawn_height, 1, 0, 0, 0]
    own = np.isin(m.geom_bodyid, robot.bodies)
    structure = np.flatnonzero(own & (m.geom_contype == 4))
    treads = np.flatnonzero(own & (m.geom_contype == 0) & (m.geom_conaffinity != 0))
    # A lobed passive ring sweeps past the wheels, so sample it over one turn.
    angles = np.linspace(0, 2 * math.pi, 24, endpoint=False) if robot.ring_qpos >= 0 else [0.0]
    for step, angle in enumerate(angles):
        if robot.ring_qpos >= 0:
            d.qpos[robot.ring_qpos] = angle
        mujoco.mj_kinematics(m, d)
        points = np.vstack([_tread_points(m, d, w) for w in treads])
        for g in structure:
            if step and m.geom_bodyid[g] != robot.ring_body:
                continue
            if lowest_point(m, d, g) < a.min_floor_clearance:
                raise AssemblyError(f"{inst.build.id}: {asm.geom_part[g]} is too close to the floor")
            gap = float(signed_distance(m, d, g, points).min())
            if gap < a.min_clearance:
                raise AssemblyError(f"{inst.build.id}: wheel {inst.build.wheel.id} does not clear "
                                    f"{asm.geom_part[g]} (gap {gap * 1000:.2f} mm)")


def mass_report(asm: Assembly) -> Dict[str, dict]:
    """Mass, centre and inertia per robot at the neutral pose, in chassis axes.

    The inertia is about the robot's own centre of mass. Rotor inertia reflected
    to the axle is an armature term and is not included.
    """
    m, d, out = asm.model, mujoco.MjData(asm.model), {}
    mujoco.mj_kinematics(m, d)
    for r in asm.robots:
        origin = d.xpos[r.chassis]
        items = [(m.body_mass[b], d.xipos[b] - origin, np.diag(m.body_inertia[b]),
                  d.ximat[b].reshape(3, 3)) for b in r.bodies]
        mass, com, inertia = combine_inertials(items)
        out[r.id] = {"mass_kg": float(mass), "com_m": com.tolist(), "inertia_kgm2": inertia.tolist()}
    return out
