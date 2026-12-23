# Arcbots

Three-omniwheel battle robots: C++ control code (`core/`, `robot/`), early Python
experiments (`sandbox/`) and a MuJoCo battle simulator (`arcbots_sim/`).

## Simulator

Every shipped number except the motor ratings (6 V / 1000 RPM user-reported, N20 published) is a **synthetic
estimate**. The tests check the simulation against itself and against basic
physics. Nothing here has been validated on hardware.

### Install

```bash
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q          # about 1.5 minutes
```

MuJoCo is pinned to 3.2.3, the last release that supports Python 3.8.
If ROS is sourced and pytest picks up its plugins, run `env -u PYTHONPATH python -m pytest -q`.

### Use

```bash
python -m arcbots_sim list
python -m arcbots_sim inspect prototype_a            # --json, --view
python -m arcbots_sim play --a prototype_a --b prototype_b --seed 7
python -m arcbots_sim run --scenario glancing --seed 7 --seconds 10 --out runs/demo
python -m arcbots_sim replay runs/demo               # --headless, --rerun
python -m arcbots_sim compare --scenario glancing --mounts fixed passive --seed 7 --out runs/compare
python -m arcbots_sim spin --b prototype_a --rates 0 8 16 20   # hits against spin rate
python -m arcbots_sim timestep --scenario glancing
python -m arcbots_sim benchmark
```

Only `play`, `replay` without `--headless`, and `inspect --view` need a display.

In `play` you drive blue robot A, which spins all the time. **WASD** move relative to the screen,
**Shift** dash, **Q/E** spin faster or slower, **Space** cuts motor power, **P** pause, **R** reset, **[ ]** slow motion, **F** follow,
**C** collision shapes, **B** reload builds from disk, **Esc** quit. Drag to orbit, scroll to zoom.
To try a passive ring, change `mount: fixed` to `mount: passive` in
`arcbots_sim/catalog/builds/prototype_a.yaml` and press **B**. An invalid build is
refused and the current one stays.

### Knockback and dash

- **Springy rings and walls.** `contact_damping_ratio` in each ring file, and `wall_damping_ratio` in
  `config.py`: 1 is a dead stop, 0.2 is the default. Set a ring to 1.0 and press **B** to feel the difference.
- **Hit coast.** When the accelerometer reads over 60 m/s^2 the motors release for 0.4 s, so the wheels
  do not brake away the knockback. The window shows KNOCKED BACK. Walls trigger it too.
- **Recoil kick.** After a hit, a robot senses the knock with its accelerometer for 0.04 s, then drives itself
  that way for 0.45 s. `play` and `run` take `--recoil SPEED` in m/s for all robots: 1.2 by default, 2 at most,
  0 to coast instead. Average throws go from 22 to 58 cm for `palm_attack` and 21 to 51 cm for `prototype_a`
  (4 centred hits each). **Space** cancels it. `spin`, `compare`, `timestep` and `benchmark` leave it off, so
  they measure the hit itself.
- **Dash.** **Shift** with a direction gives 1.4 m/s for 0.35 s, every 2.5 s. The pursuit bot uses it as well.
  A build with a slower motor dashes slower.

Without recoil, two attack robots meeting head-on are thrown back 47 cm on average, against 6 cm
with rigid rings and no hit coast (4 hits each; `tests/test_play.py` checks it).

### One-hand robot

`palm_attack` is 140 mm (5.5 in) across and 0.29 kg, with 25 mm wheels and a real motor's published
speed and torque (Pololu 15:1 N20). Fight two of them with `play --a palm_attack --b palm_attack`.

- At its default 30 rad/s it stores 0.27 J, against 1.0 J for `prototype_a`.
- Hits throw it 23 cm on average, 1.7 body widths; `prototype_a` goes 29 cm, 1.6 widths (12 hits each, random
  angles). Lobe count, depth and steepness, ring friction, rim weight and spin all stayed within 19 to 24 cm.
- Do not set `contact_damping_ratio` below 0.2: at 0.1 the 1 ms step nearly doubles the throw, and finer steps
  show it is not real.

Damage is scaled by weight, so a light robot in a mixed fight is hurt more by the same hit.

### Spin

Every robot spins by default. The rate comes from its `type` (`catalog/types/*.yaml`): attack
30 rad/s (286 rpm), balance 13, defense 8. Commands are in the drive frame, which is the heading
at reset, so a robot travels in any direction while spinning.

Two prototype_a robots, each driving at 0.6 m/s, 12 hits per row with different lobe positions
and offsets. Mean values from `spin`:

| Spin (rad/s) | rpm | Rim speed (m/s) | Spin energy (J) | Bounce apart (m/s) | Damage |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0.56 | 6 |
| 8 | 76 | 0.72 | 0.07 | 0.65 | 6 |
| 16 | 153 | 1.44 | 0.29 | 0.78 | 7 |
| 24 | 229 | 2.16 | 0.65 | 1.52 | 9 |
| **30 (attack)** | 286 | 2.70 | 1.02 | 1.93 | 11 |
| 40 | 382 | 3.60 | 1.81 | 2.13 | 13 |

All rows use `fast_6v_2200_synth_v1`, the attack builds' motor: 2200 rpm, 0.06 N m, an **invented target,
not a real product**. The user-reported 1000 rpm motor reaches about 28 rad/s standing still and 19 to 20
while driving. Ring springiness is a guess, so bounce is the least certain column.

- At 30 rad/s a fixed ring loses about 20 rad/s in a hit. A passive ring protects the chassis, which
  loses about 4, but bounces half as hard (0.93 m/s).
- **Cutting power is not a stop.** From 30 rad/s a released robot takes 15 s to slow to 1 rad/s.
  Active braking takes 0.3 s. An emergency stop on the real robot must brake first.
- Holding a direction needs a heading sensor. The simulator assumes a perfect gyro; a 1% scale
  error at 30 rad/s drifts about 17 degrees every second.
- By the ideal-motor relation, the 2200 rpm motor would draw at least 2.3 A at stall. Check that against the driver.

`compare` runs one scripted hit with each ring mount. With spin, a single hit depends strongly on
lobe position, so use `spin` for conclusions.

Recovery is the time after the first encounter until velocity and spin stay within 0.05 m/s and
0.2 rad/s of the command for 0.1 s.

### How it works

| Module | Job |
|---|---|
| `catalog.py` | Load and check part files, resolve immutable builds |
| `assembly.py` | Compose robots and arena into one model, clearances, mass report |
| `drive.py` | Kinematics, wheel controller, motor, traction |
| `runtime.py` | Fixed clock, stepping, reset, snapshots, contact samples |
| `battle.py` | Encounters, example health rule, round state |
| `match.py` | Scenarios, pursuit bot, headless loop |
| `recording.py`, `viewer.py`, `experiments.py` | Record and rerun, window, comparisons |

- **Axes:** SI, +x forward, +y left, +z up, yaw counterclockwise, quaternions wxyz.
  For a wheel at angle a, radial p = (cos a, sin a, 0) and positive speed drives along z x p.
- **Clock:** 1 ms physics, 200 Hz control, 50 Hz input, counted in ticks. Rendering never changes them.
- **Traction:** the only wheel/floor contact is a frictionless sphere of the wheel's radius. Grip is a
  separate force along the driven and roller directions, limited by a friction ellipse and applied
  at the contact point on the wheel body. It uses the load solved one tick earlier.
- **Direction holding:** the controller turns each command into body axes from the heading, 200 times a second.
- **Motor:** straight torque/speed line at the output shaft. Zero PWM brakes; released drive coasts.
- **Scoring:** contact within 20 ms is one encounter, and only its first 30 ms can score. Damage goes
  to each robot in proportion to the closing speed the other brought. These are game units.
- **Pursuit bot:** it reads the opponent's true pose, which a real robot could not.
- **Existing kinematics:** `robot/omni.cpp` still returns zeros, so there was nothing to bind.
  `drive.py` implements the equations and a test checks them against `sandbox/kinematics.py`.
- **Window:** MuJoCo's own viewer does not report key releases, so `play` uses a small GLFW window.

### Timestep sensitivity

From `timestep`, first glancing impact at default spin, against prototype_a:

| Metric | 1 ms | 0.5 ms | 0.25 ms | Two finest |
|---|---|---|---|---|
| prototype_a: impulse (N s) | 1.050 | 1.160 | 1.141 | 1.7% |
| prototype_a: separation (m/s) | 1.365 | 1.646 | 1.591 | 3.4% |
| prototype_a: yaw rate (rad/s) | 29.29 | 29.09 | 29.15 | 0.2% |
| prototype_b: impulse (N s) | 0.873 | 0.776 | 0.794 | 2.2% |
| prototype_b: separation (m/s) | 1.117 | 0.878 | 0.919 | 4.4% |
| prototype_b: yaw rate (rad/s) | 12.69 | 12.69 | 12.69 | 0.0% |

The two finest steps agree within 5%, but at the default 1 ms step a single hit's separation speed is
off by 14 to 22%, in either direction. Judge it from averages over many hits, never from one.

Speed: 2.4x real time for two robots at 1 ms, pursuit scenario, no rendering, on an
Intel i5-7360U.

### Known limits

- Contact stiffness, grip, stall torque, voltage drop and inertia are guesses.
- Battery sag, motor heating, individual rollers and flexible parts are not modelled.
- Reruns are bit-identical on one installation, but are not promised to match across machines.
- The floor sphere is only right for a mostly upright robot.

See [adding parts](docs/adding_parts.md) and [calibration](docs/calibration.md).
