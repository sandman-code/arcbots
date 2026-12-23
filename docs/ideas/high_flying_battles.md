# Ideas: more high-flying battles

Status: brainstorm, 2026-12-22. **Decided:** "high-flying" means thrown across the arena, not off the ground.
**Built:** step 1 of the plan (A1, A2, B1, C2, E1). Everything else is still an idea. The measurements
below are from before step 1.

**After step 1:** head-on robots are thrown back 47 cm on average, against 6 cm with rigid rings and no hit
coast. Six bot fights lasted 17 to 24 s with 17 to 23 impacts.

**Goal:** hits that throw robots around, and more for the driver to do, without a stronger motor.

**Short answer:** the motor is not the main limit. Hits absorb most of their energy, and the wheels then
brake away what is left. A springier ring plus a short coast after each hit threw robots about ten times
farther in simulation (3 cm to 40 cm) at the same spin and drive speed.

## What limits it today

| # | Limit | Where it comes from | Motor-related? |
|---|---|---|---|
| 1 | Hits barely bounce | Contact damping ratio is 1.0 in `config.py`. That was a guess, not a measurement | No |
| 2 | Wheels cancel the knockback | The controller keeps chasing its speed command through a hit | No |
| 3 | Nothing leaves the floor | Both rings meet at the same height, so the push is purely sideways | No |
| 4 | A hit costs about 21 of 30 rad/s | Fixed rings grind to a stop against each other | Partly |
| 5 | Fights end quickly | About 25 health per robot is the most one hit can take, from 100. The one bot fight measured ended in 4.4 s after 8 impacts | No |
| 6 | Little to decide | The driver has move and a small spin trim. No timing, risk or recovery | No |
| 7 | Flat square arena | Nothing pulls robots back together or rewards a big hit | No |

## What we measured

Two `prototype_a` robots at 30 rad/s, 12 hits per row (3 offsets, 4 lobe positions). "Thrown back" is how
far a robot travels backwards in the 0.8 s after contact, averaged over both robots.

| Change | Closing (m/s) | Bounce apart (m/s) | Thrown back, mean (cm) | Best throw (cm) | Lift, mean (mm) |
|---|---|---|---|---|---|
| Today, wheels brake after the hit | 1.10 | 0.89 | 3 ± 1 | 7 | 0 |
| Coast after the hit | 1.10 | 0.89 | 4 ± 2 | 19 | 0 |
| Springy ring, wheels brake | 1.10 | 2.02 | 20 ± 2 | 32 | 0 |
| **Springy ring, coast** | 1.10 | 1.99 | **40 ± 5** | 67 | 0 |
| Drive at 1.2 m/s, coast | 2.02 | 0.60 | 5 ± 1 | 10 | 0 |
| Drive at 1.2 m/s, springy, coast | 2.02 | 1.34 | 25 ± 5 | 66 | 0 |
| Rings 4 mm apart in height, coast | 1.10 | 0.65 | 0 ± 0 | 4 | 13 |
| All of the above | 2.02 | 0.69 | 8 ± 3 | 30 | 26 |

What this says:

- **Springiness comes first.** Coasting adds little on its own but doubles the throw once the ring is springy.
- **Driving faster does not throw robots farther.** Closing speed doubled and the throw did not grow. It may
  still feel faster to play.
- **Lift competes with distance.** Meeting at different heights hopped a robot 13 to 26 mm (57 mm at most)
  but used up the sideways push. Make it a special move or a robot type, not the default.

How far to trust it: "springy" is damping ratio 0.2, which by the usual spring-damper formula returns
about half the closing speed. Whether a printable ring can do that is **unknown**. The ±
is one standard error over 12 hits. Halving the timestep moved the fast + springy row from 25 to 27 cm; the
others were not rechecked. The height test used single-band rings, a rough stand-in for a real ramp.

## Ideas

Tags: **S** simulator setting, **F** firmware, **H** hardware, **R** game rules. Only A1, A2, B1 and D1
have been simulated, D1 in rough form.

### A. Make hits throw

- **A1. Springy ring (H).** TPU or rubber-backed lobes, or a hard ring on rubber mounts. Largest gain measured.
  *Risk:* a softer tip may grip and lose more spin.
- **A2. Hit coast (F).** The accelerometer or a wheel-speed jump detects a hit; motors release for about 0.4 s,
  then recover. *Risk:* false triggers. An emergency stop must still override it and brake.
- **A5. Recoil kick (F). Built**, as `--recoil SPEED`. After a hit the robot drives itself in the direction it was
  knocked, sensed by its accelerometer. Throws grew from 22 to 58 cm for the 5.5 inch robot and from 21 to 51 cm
  for `prototype_a`. *Risk:* it is partly theatre, and a brace or ring-out rule must account for it.
- **A3. Weight at the rim (H).** Moving mass outward stores more energy at the same rpm.
  *Risk:* slower spin-up, and more energy to contain.
  Tested on the 5.5 inch robot: 30 g more at the rim did not increase the throw.
- **A4. Opposite spin directions (R/H).** At 16 rad/s, opposite spins bounced apart at 0.48 m/s against 0.31, and
  lost 5 rad/s instead of 12. Retested at 30 with springy rings: they
  bounced *less* (1.49 against 1.93 m/s) but lost 8 rad/s instead of 20. A "left-spin" robot type costs nothing to build.

### B. Give the driver something to do

- **B1. Dash (F).** A short burst of speed on a cooldown. The motor has room: drive is capped at 0.6 m/s by
  choice, and 1.2 m/s worked at full spin. Use it for chasing and dodging, not for bigger knockback.
- **B2. Spin charge and burst (F).** Hold to give up movement and climb from 30 to 40 rad/s, then spend it on a
  hit. The extra energy is about 0.8 J. In the earlier sweep 40 bounced about 50% harder than 30.
- **B3. Brace (F).** Hold to brake hard and take less knockback, at the cost of spin. It is nearly the
  opposite of A2, so timing matters: brace, coast or counter.
- **B4. Spin as a resource (R).** Show spin like a stamina bar. Hits drain it, backing off restores it.
- **B5. Recovery skill (F).** After a throw, a well-timed press ends the coast early.

### C. Let the arena help

- **C1. Bowl floor (H).** Gravity supplies the speed: a 10 degree slope pulls at 1.7 m/s², so robots
  keep meeting. *Risk:* wheel grip on a curve, and the simulator only models flat ground.
- **C2. Springy walls (H).** Turns a knockback into a ricochet. Cheap to try with the A1 setting.
- **C3. Ring-out pockets (H/R).** Makes throwing someone worth something. Needs a padded catch area.
- **C4. Slick patches (H).** Low-grip areas where a hit carries farther.

### D. Get airborne

- **D1. Ramp type (H).** One robot type with a low, angled lobe that lifts instead of shoving.
- **D2. Kicker plates in the arena (H).** Small ramps, so a thrown robot hops. The motor adds nothing.
- *Risk for both:* wheels lose grip in the air, robots can land upside down, and height is the main
  safety concern. The arena would need walls and a lid.

### E. Rules

- **E1. Longer rounds.** Raise health or lower damage so a fight has a middle. Aim for 20 to 40 s.
- **E2. Score the throw.** Reward distance and wall hits, so the exciting play is also the winning one.
- **E3. Finish by ring-out or spin-out**, as in Beyblade, instead of a health bar.

### F. Separate powered ring (later)

A dedicated motor spins only the ring, so the drive wheels do nothing but move. At today's ring inertia,
54 rad/s would hold the same 1 J the whole robot stores now, and 100 rad/s would hold 3.5 J. It is the highest
ceiling here, but it adds a motor, weight and a real spinning weapon. Not recommended until A to C run out.

## Safety

- Springy hits send robots off at about 2 m/s relative to each other. Walls and eye protection stay required.
- Hit coast must never delay an emergency stop: braking takes 0.3 s, coasting about 15 s.
- Keep spin at 40 rad/s or below, bursts included. That is our own working limit, not a published standard.

## Suggested plan

1. **Feel test in the simulator:** A1 springy ring, A2 hit coast, B1 dash, C2 springy walls, E1 longer rounds.
   All are small software changes. Play it, then judge.
2. **Add decisions:** B2 burst, B3 brace, B4 spin bar, E2 throw scoring.
3. **Check reality early:** drop a rigid and a TPU ring sample on a hard floor and film the bounce height.
   The square root of (bounce height / drop height) is the fraction of speed returned. About 0.5 supports
   A1; well below that, try rubber mounts.
4. **Then hardware ideas:** left-spin type, bowl floor, ring-out pockets, ramp type.

## Open questions

- Should a round end by health, ring-out or spin-out?
- How many controls should a player have? The plan above adds dash, burst and brace.
