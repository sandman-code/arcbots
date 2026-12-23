# Calibration

No hardware data exists yet. This describes the file to record and the order to fit it in.
`arcbots_sim.experiments.load_calibration(path)` reads and checks the file. Fitting is not automated.

## CSV format

Header, exactly: `time_s,pwm0,pwm1,pwm2,battery_v,wheel0_radps,wheel1_radps,wheel2_radps,x_m,y_m,yaw_rad`

| Column | Meaning |
|---|---|
| `time_s` | Seconds, strictly increasing, never empty |
| `pwm0..2` | Signed command, -1 to 1. Wheels at 0, 120 and 240 degrees |
| `battery_v` | Volts at the driver input |
| `wheel0..2_radps` | Output-shaft speed. Positive drives counterclockwise around the robot |
| `x_m`, `y_m` | Chassis centre in the arena frame |
| `yaw_rad` | Counterclockwise, 0 facing +x |

Leave missing readings **empty**. They load as NaN, never as zero. Lines starting with `#` are comments.

## Fit in this order

1. **Unloaded speed:** wheels off the ground, several PWM levels. Fit `no_load_rpm`, `voltage_drop_v`, `pwm_deadband`.
2. **Coast losses:** wheels off the ground, cut power. Fit `bearing_damping_nms`, `bearing_friction_nm`.
   Stall torque needs a separate load test.
3. **Driven grip:** hard starts and stops. Fit `mu_driven`, `slip_gain_driven`.
   **Roller drag:** push the robot along an axle. Fit `mu_passive`, `slip_gain_passive`.
4. **Ring spin-down:** spin the passive ring by hand and film it. Fit `passive_bearing`.
5. **Collisions:** filmed impacts at known speeds. Fit `SimConfig.impact_solref` and ring `friction`.

Weigh every part first. Keep some runs out of the fit and use them only to check it. Save measured
parts under new IDs with `provenance: measured`, and leave the synthetic files as they are.
