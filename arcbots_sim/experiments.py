"""Build comparison, timestep sensitivity, benchmark and calibration import.

These are simulation regression tools. None of them validates hardware.
"""
from __future__ import annotations

import csv
import math
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import mujoco
import numpy as np

from .assembly import Instance, assemble, mass_report
from .catalog import Build, Catalog
from .config import SimConfig
from .drive import Command
from .match import SCENARIOS, Match, Script
from .runtime import Spawn

# Recovered = velocity and spin within these of the commanded values, held this long.
RECOVERY_SPEED = 0.05      # m/s
RECOVERY_YAW_RATE = 0.20   # rad/s
RECOVERY_HOLD = 0.10       # s

COLUMNS = ["build", "opponent", "scenario", "seed", "timestep_s", "status", "first_contact_s", "closing_speed_mps",
           "impact_impulse_ns", "impulse_ns", "peak_chassis_yaw_rate_radps", "peak_ring_speed_radps", "separation_speed_mps",
           "recovery_s", "spin_change_radps"]


def measure(builds: Mapping[str, Build], scenario: str, seed: int = 0, config: SimConfig = SimConfig(),
            seconds: Optional[float] = None) -> Dict[str, object]:
    """Run a scenario and describe robot A's first encounter, sampled every tick."""
    match = Match.from_scenario(scenario, builds, seed=seed, config=config)
    rows, events = [], []

    def observe(snap):
        a, b = snap.robots["A"], snap.robots["B"]
        line = b.position[:2] - a.position[:2]
        opening = float((b.velocity_world[:2] - a.velocity_world[:2]) @ line / np.linalg.norm(line))
        cmd = match.policies["A"](snap) if "A" in match.policies else None
        want = (0.0, 0.0, 0.0) if cmd is None or cmd.release else (cmd.vx, cmd.vy, cmd.yaw_rate)
        c, s = math.cos(a.drive_yaw), math.sin(a.drive_yaw)   # command to world axes
        rows.append((a.yaw_rate, a.ring_speed, opening,
                     math.hypot(a.velocity_world[0] - (c * want[0] - s * want[1]),
                                a.velocity_world[1] - (s * want[0] + c * want[1])),
                     abs(a.yaw_rate - a.spin_target - want[2])))

    end = config.ticks(SCENARIOS[scenario].seconds if seconds is None else seconds)
    while match.sim.tick < end and not match.battle.over:
        events += match.advance(observe)
    match.battle.finish()
    events += match.battle.drain_events()

    out = {"build": builds["A"].id, "opponent": builds["B"].id, "scenario": scenario, "seed": seed,
           "timestep_s": config.timestep, "status": "missed_contact"}
    out.update({k: None for k in COLUMNS[6:]})
    first = next((e for e in events if e.kind == "encounter"), None)
    if first is None:
        return out
    data, dt = np.array(rows), config.timestep
    after = data[first.start_tick:]
    released = first.end_tick + 1   # rows[k] is the state after tick k
    # Closed by the end of the run rather than by a gap in contact.
    still_touching = first.tick - first.end_tick < config.ticks(match.battle.config.encounter_gap)
    impact = next(e for e in events if e.kind == "impact")
    calm = (data[released:, 3] <= RECOVERY_SPEED) & (data[released:, 4] <= RECOVERY_YAW_RATE)
    hold, run, recovery = config.ticks(RECOVERY_HOLD), 0, None
    for k, ok in enumerate(calm):
        run = run + 1 if ok else 0
        if run == hold:
            recovery = (k + 1 - hold) * dt
            break
    out.update(status="still_touching" if still_touching else "ok" if recovery is not None else "unrecovered",
               first_contact_s=first.start_tick * dt, closing_speed_mps=first.closing_speed,
               impact_impulse_ns=impact.impulse, impulse_ns=first.impulse, peak_chassis_yaw_rate_radps=float(np.abs(after[:, 0]).max()),
               peak_ring_speed_radps=float(np.abs(after[:, 1]).max()),
               separation_speed_mps=None if still_touching else float(data[released, 2]),
               recovery_s=recovery,
               # Largest departure from the spin just before contact.
               spin_change_radps=float(np.abs(after[:, 0] - data[max(first.start_tick - 1, 0), 0]).max()))
    return out


def write_csv(path: Path, rows: Sequence[dict], columns=COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow(["" if r[c] is None else f"{r[c]:.6g}" if isinstance(r[c], float) else r[c] for c in columns])


# ------------------------------------------------------- timestep sensitivity

# Changes below these are treated as zero when comparing timesteps.
NEAR_ZERO = {"impact_impulse_ns": 0.005, "separation_speed_mps": 0.02, "peak_chassis_yaw_rate_radps": 0.1}
CONVERGENCE_TARGET = 0.05


def timestep_study(builds: Mapping[str, Build], scenario: str, steps=(0.001, 0.0005, 0.00025),
                   seconds: float = 1.9, seed: int = 0) -> List[dict]:
    """Repeat a single encounter at several timesteps with the control periods fixed."""
    runs = [measure(builds, scenario, seed, replace(SimConfig(), timestep=h), seconds) for h in steps]
    rows = []
    for key, floor in NEAR_ZERO.items():
        values = [r[key] for r in runs]
        row = {"build": builds["A"].id, "scenario": scenario, "metric": key, "values": values}
        if any(v is None for v in values):
            missed = any(r["status"] == "missed_contact" for r in runs)
            row.update(change=None, verdict="MISSED CONTACT" if missed else "not applicable: still touching")
        else:
            delta = abs(values[-1] - values[-2])
            row["change"] = delta / max(abs(values[-1]), floor)
            row["verdict"] = ("ok" if row["change"] < CONVERGENCE_TARGET
                              else f"over 5%, but only {delta:.2g} in absolute terms" if delta <= floor
                              else "SENSITIVE")
        rows.append(row)
    return rows


# ---------------------------------------------------------------- spin sweep

def spin_hit(job) -> dict:
    """One collision between two spinning robots. ``shift`` changes where the lobes meet."""
    a, b, offset, shift = job
    spawns = {"A": Spawn(-0.45, -offset / 2, 0.0), "B": Spawn(0.45 + shift, offset / 2, math.pi)}
    # Spin up first, then drive until the robots meet.
    charge = [(0.0, Command()), (0.4, Command(0.6))]
    match = Match({"A": a, "B": b}, {"A": Script(charge), "B": Script(charge)}, spawns=spawns)
    states, events, config = [], [], match.sim.config

    def observe(snap):
        ra, rb = snap.robots["A"], snap.robots["B"]
        states.append((*ra.velocity_world[:2], *rb.velocity_world[:2], ra.yaw_rate, rb.yaw_rate,
                       *(rb.position[:2] - ra.position[:2])))
    window = config.ticks(0.30)
    first = None
    while match.sim.time < 2.4 and (first is None or match.sim.tick < first + window):
        events += match.advance(observe)
        # Contact starts are visible once the encounter opens.
        if first is None and match.battle.contact_started is not None:
            first = match.battle.contact_started
    if first is None:
        return {"missed": True}
    match.battle.finish()
    events += match.battle.drain_events()
    s = np.array(states)
    before, after = s[max(first - 1, 0)], s[first:first + window]
    gap = after[:, 6:8]
    opening = ((after[:, 2:4] - after[:, 0:2]) * gap).sum(1) / np.linalg.norm(gap, axis=1)
    change = np.linalg.norm(after[:, 0:2] - before[0:2], axis=1)
    return {"missed": False, "contact_spin": float((abs(before[4]) + abs(before[5])) / 2),
            "bounce": float(opening.max()), "velocity_change": float(change.max()),
            "spin_change": float(np.abs(after[:, 4] - before[4]).max()),
            "impulse": sum(e.impulse for e in events if e.kind == "impact"),
            "damage": 100 * 2 - sum(match.battle.health.values())}


def robot_spin_facts(build: Build) -> dict:
    """Rim radius and spin inertia (rotors included) of a build."""
    asm = assemble([Instance("A", build)])
    izz = mass_report(asm)["A"]["inertia_kgm2"][2][2]
    axle = build.frame["axles"][0]["radius_m"] / build.wheel["radius_m"]
    izz += 3 * (build.motor["rotor_inertia_kgm2"] + build.wheel["inertia_kgm2"]["ixx"]) * axle ** 2
    data = mujoco.MjData(asm.model)
    mujoco.mj_kinematics(asm.model, data)
    structure = [g for g in range(asm.model.ngeom) if asm.model.geom_bodyid[g] == asm.robots[0].ring_body
                 and asm.model.geom_contype[g]]
    centre = data.xpos[asm.robots[0].chassis][:2]
    rim = max(float(np.linalg.norm(data.geom_xpos[g][:2] - centre)) for g in structure)
    tube = build.ring.data.get("tube")
    if tube:
        rim = tube["lobe_center_radius_m"] + tube["lobe_radius_m"] if tube["lobes"] else tube["base_radius_m"]
        rim += tube["tube_radius_m"]
    return {"rim_m": rim, "izz": izz}


def spin_sweep(resolve_a, resolve_b, rates, offsets=(0.0, 0.05, 0.10), shifts=(0.0, 0.013, 0.026, 0.039),
               workers: int = 3) -> List[dict]:
    """Mean and worst collision outcome per spin rate. Resolvers take a spin and return a Build."""
    jobs = [(resolve_a(w), resolve_b(w), o, s) for w in rates for o in offsets for s in shifts]
    with ProcessPoolExecutor(workers) as pool:
        hits = list(pool.map(_spin_hit_from_dict, [(a.to_dict(), a.root, b.to_dict(), b.root, o, s)
                                                   for a, b, o, s in jobs]))
    rows, n = [], len(offsets) * len(shifts)
    for k, w in enumerate(rates):
        got = [h for h in hits[k * n:(k + 1) * n] if not h["missed"]]
        facts = robot_spin_facts(resolve_a(w))
        row = {"spin_radps": w, "rpm": w * 60 / (2 * math.pi), "hits": len(got), "rim_speed_mps": abs(w) * facts["rim_m"],
               "spin_energy_j": 0.5 * facts["izz"] * w * w}
        for key in ("contact_spin", "bounce", "velocity_change", "spin_change", "impulse", "damage"):
            values = [h[key] for h in got]
            row[key] = float(np.mean(values)) if values else None
            row[key + "_max"] = float(np.max(values)) if values else None
        rows.append(row)
    return rows


def _spin_hit_from_dict(job) -> dict:
    a, root_a, b, root_b, offset, shift = job   # Builds hold read-only mappings, which do not pickle
    return spin_hit((Catalog(root_a).from_dict(a), Catalog(root_b).from_dict(b), offset, shift))


# ------------------------------------------------------------------ benchmark

def cpu_name() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(x.split(":", 1)[1].strip() for x in lines if x.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def benchmark(builds: Mapping[str, Build], scenario: str = "pursuit", seconds: float = 10.0) -> dict:
    match = Match.from_scenario(scenario, builds)
    end = match.sim.config.ticks(seconds)
    start = time.perf_counter()
    while match.sim.tick < end:
        if match.battle.over:
            match.battle.reset()   # keep the physics going for the full duration
            match.battle.tick = match.sim.tick
        match.advance()
    wall = time.perf_counter() - start
    return {"cpu": cpu_name(), "scenario": scenario, "timestep_s": match.sim.config.timestep,
            "simulated_s": seconds, "wall_s": wall, "real_time_factor": seconds / wall}


# ---------------------------------------------------------------- calibration

CALIBRATION_COLUMNS = ("time_s", "pwm0", "pwm1", "pwm2", "battery_v", "wheel0_radps", "wheel1_radps",
                       "wheel2_radps", "x_m", "y_m", "yaw_rad")


def load_calibration(path) -> Dict[str, np.ndarray]:
    """Read a calibration CSV. Empty cells become NaN and are never treated as zero."""
    with open(path, newline="") as f:
        reader = csv.DictReader(line for line in f if not line.startswith("#"))
        if tuple(reader.fieldnames or ()) != CALIBRATION_COLUMNS:
            raise ValueError(f"{path}: header must be exactly {','.join(CALIBRATION_COLUMNS)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no samples")
    out = {}
    for c in CALIBRATION_COLUMNS:
        try:
            out[c] = np.array([float(r[c]) if r[c] not in ("", None) else math.nan for r in rows])
        except ValueError as e:
            raise ValueError(f"{path}: {c}: {e}") from None
        if np.isinf(out[c]).any():
            raise ValueError(f"{path}: {c}: infinite value")
    if np.isnan(out["time_s"]).any() or (np.diff(out["time_s"]) <= 0).any():
        raise ValueError(f"{path}: time_s must be present and strictly increasing")
    for c in ("pwm0", "pwm1", "pwm2"):
        if np.nanmax(np.abs(out[c]), initial=0) > 1:
            raise ValueError(f"{path}: {c} must stay within -1..1")
    return out
