"""Command line: python -m arcbots_sim <command>."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assembly import Instance, assemble, mass_report
from .catalog import Catalog
from .config import GAME_RECOIL, ControllerConfig, SimConfig
from .experiments import benchmark, measure, spin_sweep, timestep_study, write_csv
from .match import SCENARIOS, Match, PursuitBot
from .recording import Recorder, Run


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arcbots_sim", description="Modular omniwheel battle simulator")
    p.add_argument("--catalog", type=Path, help="use another catalog directory")
    sub = p.add_subparsers(dest="command", required=True)

    def recoil(c):
        c.add_argument("--recoil", type=float, default=GAME_RECOIL, metavar="SPEED",
                       help="m/s all robots drive themselves along a knock; 0 only coasts (default %(default)s)")

    def add(name, help, *, pair=False, scenario=None):
        c = sub.add_parser(name, help=help)
        if pair:
            c.add_argument("--a", default="prototype_a", help="build for robot A")
            c.add_argument("--b", default="prototype_a" if name == "compare" else "prototype_b",
                           help="build for robot B")
            c.add_argument("--seed", type=int, default=0)
        if scenario:
            c.add_argument("--scenario", default=scenario, choices=sorted(SCENARIOS))
        return c

    add("list", "list builds and scenarios")
    c = add("inspect", "show a resolved build, its mass and its estimates")
    c.add_argument("build")
    c.add_argument("--json", action="store_true", help="print the full resolved manifest")
    c.add_argument("--view", action="store_true", help="open the model in MuJoCo's own viewer")
    c = add("play", "drive robot A against a pursuit bot", pair=True)
    c.add_argument("--jitter", type=float, default=0.02, help="seeded random spawn offset, m")
    c.add_argument("--out", type=Path, help="record the last round here")
    recoil(c)
    c = add("run", "run a scenario without a window", pair=True, scenario="glancing")
    c.add_argument("--seconds", type=float)
    c.add_argument("--jitter", type=float, default=0.0)
    recoil(c)
    c.add_argument("--out", type=Path)
    c = add("replay", "play back a recorded run")
    c.add_argument("run", type=Path)
    c.add_argument("--headless", action="store_true", help="print the summary only")
    c.add_argument("--rerun", action="store_true", help="simulate the inputs again and compare")
    c = add("compare", "same scripted encounter with different ring mounts on robot A", pair=True,
            scenario="glancing")
    c.add_argument("--mounts", nargs="+", default=["fixed", "passive"], choices=["fixed", "passive"])
    c.add_argument("--out", type=Path)
    c = add("timestep", "compare 1, 0.5 and 0.25 ms physics steps", pair=True, scenario="glancing")
    c = add("spin", "collision outcome against spin rate, both robots spinning", pair=True)
    c.add_argument("--rates", type=float, nargs="+", default=[0, 4, 8, 12, 16, 20])
    c.add_argument("--opposite", action="store_true", help="robot B spins the other way")
    c = add("benchmark", "measure headless speed", pair=True, scenario="pursuit")
    c.add_argument("--seconds", type=float, default=10.0)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    catalog = Catalog(args.catalog)
    try:
        return globals()[f"cmd_{args.command}"](args, catalog) or 0
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _config(args) -> SimConfig:
    return SimConfig(controller=ControllerConfig(recoil_speed=args.recoil))


def _builds(args, catalog):
    return {"A": catalog.resolve(args.a), "B": catalog.resolve(args.b)}


def cmd_list(args, catalog):
    print("builds:", *catalog.builds(), sep="\n  ")
    print("scenarios:")
    for s in SCENARIOS.values():
        print(f"  {s.name:10} {s.description}")


def cmd_inspect(args, catalog):
    build = catalog.resolve(args.build)
    asm = assemble([Instance("A", build)])
    if args.json:
        print(json.dumps({**build.to_dict(), "mass": mass_report(asm)["A"]}, indent=2))
    else:
        report = mass_report(asm)["A"]
        print(f"build {build.id}   type: {build.type}   spin: {build.spin:g} rad/s   ring mount: {build.mount}   digest {build.digest[:12]}")
        for kind, part in build.parts.items():
            print(f"  {kind:8} {part.id} r{part['revision']}   ({part['source']})")
        print(f"mass     {report['mass_kg']:.4f} kg")
        print("centre   " + "  ".join(f"{1000 * v:.2f}" for v in report["com_m"]) + "  mm from the axle-plane centre")
        print("inertia  about the centre of mass, chassis axes, kg m^2")
        for row in report["inertia_kgm2"]:
            print("         " + "  ".join(f"{v: .3e}" for v in row))
        print("not measured:", *build.estimates(), sep="\n  ")
    if args.view:
        import mujoco.viewer
        mujoco.viewer.launch(asm.model)


def cmd_play(args, catalog):
    from .viewer import play
    recorder = Recorder(args.out, "play") if args.out else None
    match = Match(_builds(args, catalog), {"B": PursuitBot("B", "A")}, seed=args.seed, jitter=args.jitter,
                  config=_config(args), recorder=recorder)
    play(match, lambda: _builds(args, catalog))


def _describe(event: dict, dt: float) -> str:
    e = event
    if e["kind"] == "round_over":
        return f"{e['tick'] * dt:7.3f} s  round over: {e['result']}"
    text = f"{e['tick'] * dt:7.3f} s  {e['kind']:9} #{e['encounter']} {e['a']}-{e['b']}  {e['impulse']:.3f} N s"
    if e["kind"] == "impact":
        return text + f"  closing {e['closing_speed']:.2f} m/s  damage {e['damage_a']:.1f}/{e['damage_b']:.1f}"
    return text + f"  lasted {(e['end_tick'] - e['start_tick'] + 1) * dt * 1000:.0f} ms"


def cmd_run(args, catalog):
    recorder = Recorder(args.out, args.scenario) if args.out else None
    match = Match.from_scenario(args.scenario, _builds(args, catalog), seed=args.seed, jitter=args.jitter,
                                config=_config(args), recorder=recorder)
    for e in match.run(args.seconds or SCENARIOS[args.scenario].seconds):
        print(_describe(e.to_dict(), match.sim.config.timestep))
    print("health:", {k: round(v, 1) for k, v in match.battle.health.items()})
    if args.out:
        print(f"saved to {args.out}")


def cmd_replay(args, catalog):
    run = Run(args.run, catalog.root)
    m = run.manifest
    print(f"{m['scenario']}  seed {m['seed']}  " + "  ".join(f"{k}={b['id']}" for k, b in m["builds"].items()))
    for e in run.events:
        print(_describe(e, m["timestep"]))
    if args.rerun:
        result = run.rerun()
        print(json.dumps(result, indent=2))
        return 0 if result["reproduced"] else 1
    if not args.headless:
        from .viewer import playback
        playback(run, run.match().sim.assembly)


def cmd_compare(args, catalog):
    rows = []
    for mount in args.mounts:
        builds = {"A": catalog.resolve(args.a, mount=mount), "B": catalog.resolve(args.b)}
        rows.append({**measure(builds, args.scenario, args.seed), "mount": mount})
        if args.out:
            match = Match.from_scenario(args.scenario, builds, seed=args.seed,
                                        recorder=Recorder(args.out / mount, args.scenario))
            match.run(SCENARIOS[args.scenario].seconds)
    show = [k for k in rows[0] if k not in ("scenario", "seed", "timestep_s", "opponent", "mount")]
    for k in show:
        print(f"{k:29}" + "".join(f"{'-' if r[k] is None else format(r[k], '.4g') if isinstance(r[k], float) else r[k]:>24}"
                                  for r in rows))
    if args.out:
        write_csv(args.out / "comparison.csv", rows)
        print(f"saved to {args.out / 'comparison.csv'}")


def cmd_timestep(args, catalog):
    print(f"{'metric':30}{'1 ms':>10}{'0.5 ms':>10}{'0.25 ms':>10}{'change':>9}  verdict")
    for r in timestep_study(_builds(args, catalog), args.scenario, seed=args.seed):
        values = "".join(f"{'-' if v is None else format(v, '.4f'):>10}" for v in r["values"])
        change = "-" if r["change"] is None else f"{100 * r['change']:.1f}%"
        print(f"{r['metric']:30}{values}{change:>9}  {r['verdict']}")


def cmd_spin(args, catalog):
    sign = -1 if args.opposite else 1
    rows = spin_sweep(lambda w: catalog.resolve(args.a, spin=w), lambda w: catalog.resolve(args.b, spin=sign * w),
                      args.rates)
    print("mean (worst) over lobe positions and offsets, both robots closing at 0.6 m/s commanded")
    print(f"{'rad/s':>6}{'rpm':>6}{'at hit':>8}{'rim m/s':>9}{'energy J':>10}{'bounce m/s':>14}"
          f"{'kick m/s':>14}{'spin lost':>14}{'damage':>14}{'hits':>6}")
    for r in rows:
        def cell(key, digits=2):
            return "-" if r[key] is None else f"{r[key]:.{digits}f} ({r[key + '_max']:.{digits}f})"
        print(f"{r['spin_radps']:6.0f}{r['rpm']:6.0f}{r['contact_spin'] or 0:8.1f}{r['rim_speed_mps']:9.2f}"
              f"{r['spin_energy_j']:10.2f}{cell('bounce'):>14}{cell('velocity_change'):>14}"
              f"{cell('spin_change', 1):>14}{cell('damage', 1):>14}{r['hits']:6d}")


def cmd_benchmark(args, catalog):
    print(json.dumps(benchmark(_builds(args, catalog), args.scenario, args.seconds), indent=2))


if __name__ == "__main__":
    sys.exit(main())
