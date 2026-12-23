"""Run directories: manifest.json, inputs.csv, events.jsonl, poses.npz.

A run can be played back from its poses, or its inputs can be simulated again
and compared. Reruns are only expected to match on the same installation.
"""
from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
from typing import List, Optional

import mujoco
import numpy as np

from . import __version__
from .battle import Event
from .catalog import Catalog
from .config import ArenaConfig, BattleConfig, sim_config_from_dict, to_dict
from .drive import Command
from .match import Match
from .runtime import Spawn

FORMAT = 5   # 2: default spin, commands in the drive frame. 3: wheel speed limit moved to the motor. 4: dash. 5: damage by mass
POSITION_TOLERANCE = 1e-6   # m or quaternion/radian units, same installation


def versions() -> dict:
    return {"arcbots_sim": __version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine()}


class Recorder:
    """Attach to a Match. Files are written on close()."""

    def __init__(self, out, scenario: str = ""):
        self.out, self.scenario = Path(out), scenario

    def start(self, match: Match) -> None:
        sim = match.sim
        self.inputs: List[tuple] = []
        self.events: List[Event] = []
        self.ticks, self.poses = [0], [sim.qpos()]
        self.manifest = {
            "format": FORMAT, "scenario": self.scenario, "seed": sim.seed, "jitter": sim.jitter,
            "versions": versions(), "timestep": sim.config.timestep,
            "sim_config": to_dict(sim.config), "arena": to_dict(sim.arena), "battle": to_dict(match.battle.config),
            "spawns": {k: to_dict(sim.spawn_of(k)) for k in sim.instance_ids},
            "builds": {i.id: i.build.to_dict() for i in sim.assembly.instances},
            "build_digests": {i.id: i.build.digest for i in sim.assembly.instances},
            "initial_qpos": sim.qpos().tolist(),
        }

    def record(self, tick, commands, match: Match, events) -> None:
        self.inputs += [(tick, k, c.vx, c.vy, c.yaw_rate, int(c.release), int(c.dash)) for k, c in sorted(commands.items())]
        self.ticks.append(match.sim.tick)
        self.poses.append(match.sim.qpos())
        self.events += events

    def close(self, match: Match, events) -> None:
        self.events += events
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest["end_tick"] = match.sim.tick
        self.manifest["result"] = {"winner": match.battle.result, "health": match.battle.health}
        (self.out / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n")
        with open(self.out / "inputs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tick", "robot", "vx_mps", "vy_mps", "yaw_rate_radps", "release", "dash"])
            w.writerows((t, k, repr(x), repr(y), repr(z), r, q) for t, k, x, y, z, r, q in self.inputs)
        (self.out / "events.jsonl").write_text("".join(json.dumps(e.to_dict()) + "\n" for e in self.events))
        np.savez_compressed(self.out / "poses.npz", tick=np.array(self.ticks), qpos=np.array(self.poses))


class _Replayed:
    def __init__(self, commands):
        self.commands = commands

    def __call__(self, snap):
        return self.commands.get(snap.tick, Command())


class Run:
    """A recorded run loaded from disk. Builds come from the manifest, not the catalog."""

    def __init__(self, path, catalog: Optional[Path] = None):
        path = Path(path)
        self.manifest = m = json.loads((path / "manifest.json").read_text())
        if m["format"] != FORMAT:
            raise ValueError(f"{path}: unsupported run format {m['format']}")
        self.events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
        with np.load(path / "poses.npz") as z:
            self.ticks, self.poses = z["tick"], z["qpos"]
        self.inputs = {k: {} for k in m["builds"]}
        with open(path / "inputs.csv", newline="") as f:
            for r in csv.DictReader(f):
                self.inputs[r["robot"]][int(r["tick"])] = Command(
                    float(r["vx_mps"]), float(r["vy_mps"]), float(r["yaw_rate_radps"]), r["release"] == "1", r["dash"] == "1")
        cat = Catalog(catalog)
        self.builds = {k: cat.from_dict(b) for k, b in m["builds"].items()}

    def match(self) -> Match:
        m = self.manifest
        return Match(self.builds, {k: _Replayed(c) for k, c in self.inputs.items() if c}, seed=m["seed"],
                     config=sim_config_from_dict(m["sim_config"]), battle=BattleConfig(**m["battle"]),
                     arena=ArenaConfig(**m["arena"]), jitter=m["jitter"],
                     spawns={k: Spawn(**s) for k, s in m["spawns"].items()})

    def rerun(self) -> dict:
        """Simulate the recorded inputs again and compare with the recording."""
        match = self.match()
        poses, events = [match.sim.qpos()], []
        while match.sim.tick < self.manifest["end_tick"]:
            events += match.advance()
            poses.append(match.sim.qpos())
        match.battle.finish()
        events += match.battle.drain_events()
        error = float(np.abs(np.array(poses) - self.poses).max())
        order = [(e["kind"], e["tick"], e["a"], e["b"]) for e in self.events]
        same = order == [(e.kind, e.tick, e.a, e.b) for e in events]
        return {"max_pose_error": error, "tolerance": POSITION_TOLERANCE, "events_match": same,
                "same_versions": self.manifest["versions"] == versions(),
                "reproduced": same and error <= POSITION_TOLERANCE}
