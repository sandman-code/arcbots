"""Keyboard play and pose playback in a small GLFW window.

MuJoCo's bundled viewer reports key presses but not releases, so holding a key
to drive is unreliable there. This window polls held keys instead. Rendering
uses a private MjData filled from copied poses and never touches the simulation.
"""
from __future__ import annotations

import math
import time
from typing import Mapping, Optional

import glfw
import mujoco
import numpy as np

from .assembly import COLLISION_GROUP, VISUAL_GROUP, Assembly
from .drive import Command
from .match import COAST

DRIVE_SPEED, SPIN_TRIM = 0.6, 4.0
SPEEDS = (0.1, 0.25, 0.5, 1.0)
HELP = "WASD move   Q/E spin faster/slower   SHIFT dash   SPACE release drive\nP pause   R reset   B reload builds from disk\n" \
       "[ ] speed   F follow   C collision view   ESC quit"


def keyboard_command(held, camera_yaw: float = 0.0, drive_yaw: float = 0.0, spin: float = 0.0) -> Command:
    """Map held keys (a predicate on GLFW key codes) to a command.

    W moves away from the camera whichever way the robot has turned. Q speeds
    the default spin up and E slows it down, whichever direction it runs.
    """
    if held(glfw.KEY_SPACE):
        return COAST

    def axis(plus, minus):
        return float(bool(held(plus))) - float(bool(held(minus)))
    vx, vy = axis(glfw.KEY_W, glfw.KEY_S), axis(glfw.KEY_A, glfw.KEY_D)
    scale = DRIVE_SPEED / max(1.0, (vx * vx + vy * vy) ** 0.5)
    a = camera_yaw - drive_yaw
    c, s = math.cos(a) * scale, math.sin(a) * scale
    trim = SPIN_TRIM * axis(glfw.KEY_Q, glfw.KEY_E) * (-1 if spin < 0 else 1)
    return Command(c * vx - s * vy, s * vx + c * vy, trim, dash=bool(held(glfw.KEY_LEFT_SHIFT) or held(glfw.KEY_RIGHT_SHIFT)))


class Window:
    def __init__(self, title: str, visible: bool = True, size=(1280, 720)):
        if not glfw.init():
            raise RuntimeError("cannot open a window: no display. Use the headless commands instead")
        glfw.window_hint(glfw.VISIBLE, visible)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(*size, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("cannot create an OpenGL window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.pressed = set()
        glfw.set_key_callback(self.window, lambda w, key, sc, action, mods:
                              self.pressed.add(key) if action == glfw.PRESS else None)
        glfw.set_scroll_callback(self.window, lambda w, dx, dy: self._zoom(dy))
        self.camera, self.option = mujoco.MjvCamera(), mujoco.MjvOption()
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 1.9, -50, 90
        self.follow = self.collision_view = False
        self.context = None
        self._cursor = None

    def load(self, asm: Assembly) -> None:
        """Call again whenever the model changes."""
        self.asm, self.data = asm, mujoco.MjData(asm.model)
        self.scene = mujoco.MjvScene(asm.model, maxgeom=4000)
        if self.context:
            self.context.free()
        self.context = mujoco.MjrContext(asm.model, mujoco.mjtFontScale.mjFONTSCALE_150)

    def _zoom(self, dy) -> None:
        self.camera.distance = float(np.clip(self.camera.distance * 0.9 ** dy, 0.3, 6.0))

    def held(self, key) -> bool:
        return glfw.get_key(self.window, key) == glfw.PRESS

    def poll(self) -> set:
        """Process events and return the keys pressed since the last call."""
        glfw.poll_events()
        x, y = glfw.get_cursor_pos(self.window)
        if self._cursor and glfw.get_mouse_button(self.window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.camera.azimuth -= 0.3 * (x - self._cursor[0])
            self.camera.elevation = float(np.clip(self.camera.elevation - 0.3 * (y - self._cursor[1]), -89, -5))
        self._cursor = (x, y)
        out, self.pressed = self.pressed, set()
        if glfw.KEY_F in out:
            self.follow = not self.follow
        if glfw.KEY_C in out:
            self.collision_view = not self.collision_view
        return out

    @property
    def closing(self) -> bool:
        return glfw.window_should_close(self.window) or self.held(glfw.KEY_ESCAPE)

    def draw(self, qpos, left: str, right: str = "", swap: bool = True) -> None:
        m, d = self.asm.model, self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        self.option.geomgroup[:] = 0
        self.option.geomgroup[0] = 1
        self.option.geomgroup[COLLISION_GROUP if self.collision_view else VISUAL_GROUP] = 1
        target = d.xpos[self.asm.robots[0].chassis] if self.follow else np.zeros(3)
        self.camera.lookat[:] += 0.15 * (target - self.camera.lookat)
        mujoco.mjv_updateScene(m, d, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        view = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
        mujoco.mjr_render(view, self.scene, self.context)
        font, grid = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos
        mujoco.mjr_overlay(font, grid.mjGRID_TOPLEFT, view, left, right, self.context)
        mujoco.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, view, HELP, "", self.context)
        if swap:
            glfw.swap_buffers(self.window)

    def pixels(self) -> np.ndarray:
        w, h = glfw.get_framebuffer_size(self.window)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, w, h), self.context)
        return rgb[::-1]

    def close(self) -> None:
        if self.context:
            self.context.free()
        glfw.terminate()


def hud(match, speed: float, message: str = "") -> str:
    snap, battle = match.snapshot, match.battle
    lines = [f"time left {battle.time_left:5.1f} s   speed x{speed:g}"]
    for (k, r), color in zip(snap.robots.items(), ("BLUE", "ORANGE", "GREEN", "PURPLE")):
        lines.append(f"{color} {k} {r.build_id}: health {battle.health[k]:3.0f}  "
                     f"heading {np.degrees(r.yaw):4.0f} deg  spin {r.yaw_rate * 60 / (2 * np.pi):4.0f} rpm  "
                     f"ring {r.ring_speed:5.1f} rad/s")
        state = (f"KNOCKED BACK {r.coasting:.1f}" if r.coasting > 0 else "RECOIL" if r.recoiling
                 else "DASHING" if r.dashing
                 else f"dash in {r.dash_wait:.1f} s" if r.dash_wait > 0 else "dash READY")
        lines[-1] += f"  {state}"
    e = battle.last_impact
    if e:
        lines.append(f"last impact: {e.closing_speed:.2f} m/s, {e.impulse:.2f} N s, "
                     f"damage {e.a} {e.damage_a:.0f} / {e.b} {e.damage_b:.0f}")
    if battle.over:
        lines.append(f"ROUND OVER: {battle.result}   (R to restart)")
    builds = [i.build for i in match.sim.assembly.instances]
    guessed = len({x for b in builds for x in b.estimates()})
    lines.append(f"{guessed} estimated parameters, e.g. stall torque {builds[0].motor['stall_torque_nm']} N m (est), "
                 f"grip {builds[0].wheel['traction']['mu_driven']} (est)")
    return "\n".join(lines + ([message] if message else []))


def play(match, reload_builds=None, window: Optional[Window] = None, max_frames: Optional[int] = None) -> None:
    """Drive robot A. Physics advances in whole input periods to track wall time."""
    window = window or Window("arcbots")
    window.load(match.sim.assembly)
    match.policies["A"] = lambda snap: keyboard_command(
        window.held, math.radians(window.camera.azimuth), snap.robots["A"].drive_yaw, snap.robots["A"].spin_target)
    speed, paused, owed, message, frames = len(SPEEDS) - 1, False, 0.0, "", 0
    period, last = match.sim.config.input_period, time.perf_counter()
    try:
        while not window.closing and (max_frames is None or frames < max_frames):
            keys = window.poll()
            if glfw.KEY_P in keys:
                paused = not paused
            speed = min(max(speed + (glfw.KEY_RIGHT_BRACKET in keys) - (glfw.KEY_LEFT_BRACKET in keys), 0),
                        len(SPEEDS) - 1)
            if glfw.KEY_R in keys:
                match.reset()
                message = ""
            if glfw.KEY_B in keys and reload_builds:
                try:
                    match.rebuild(reload_builds())
                    window.load(match.sim.assembly)
                    message = "builds reloaded"
                except ValueError as e:
                    message = f"kept the old builds: {e}"
            now = time.perf_counter()
            # Drop time instead of spiralling if the machine cannot keep up.
            owed = min(owed + (now - last) * SPEEDS[speed], 0.1)
            last = now
            if paused or match.battle.over:
                owed = 0.0
            while owed >= period:
                match.advance()
                owed -= period
            window.draw(match.sim.qpos(), hud(match, SPEEDS[speed], "PAUSED" if paused else message))
            frames += 1
        match.battle.finish()
        if match.recorder:
            match.recorder.close(match, match.battle.drain_events())
    finally:
        window.close()


def playback(run, asm: Assembly, window: Optional[Window] = None, max_frames: Optional[int] = None) -> None:
    """Show recorded poses. Nothing is simulated."""
    window = window or Window("arcbots replay")
    window.load(asm)
    speed, paused, t, frames, last = len(SPEEDS) - 1, False, 0.0, 0, time.perf_counter()
    dt, end = run.manifest["timestep"], run.ticks[-1] * run.manifest["timestep"]
    try:
        while not window.closing and (max_frames is None or frames < max_frames):
            keys = window.poll()
            paused ^= glfw.KEY_P in keys
            speed = min(max(speed + (glfw.KEY_RIGHT_BRACKET in keys) - (glfw.KEY_LEFT_BRACKET in keys), 0),
                        len(SPEEDS) - 1)
            now = time.perf_counter()
            t = 0.0 if glfw.KEY_R in keys else min(t + (0 if paused else (now - last) * SPEEDS[speed]), end)
            last = now
            k = int(np.searchsorted(run.ticks, round(t / dt), side="right")) - 1
            done = [e for e in run.events if e["tick"] <= run.ticks[k] and e["kind"] == "impact"]
            text = f"REPLAY {t:.2f} / {end:.2f} s   speed x{SPEEDS[speed]:g}{'   PAUSED' if paused else ''}"
            if done:
                text += f"\nlast impact: {done[-1]['closing_speed']:.2f} m/s, {done[-1]['impulse']:.2f} N s"
            window.draw(run.poses[k], text)
            frames += 1
    finally:
        window.close()
