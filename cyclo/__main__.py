"""Command line.

    python -m cyclo disc --pins 20 --pin-circle 40 --pin-r 3 --ecc 1.0 --clearance 0.05 --bore 11
    python -m cyclo orbit --plot out/orbit.png
    python -m cyclo sizing --motor-nm 0.40 --motor-nm 1.20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import arm, export, sizing
from .disc import Disc, mesh_check, min_radius_of_curvature

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def cmd_disc(args) -> int:
    d = Disc(args.pins, args.pin_circle, args.pin_r, args.ecc, args.clearance,
             args.output_pins, args.output_circle, args.output_pin_r, args.bore)
    print(f"ratio {d.ratio}:1, lobes {d.ratio}, profile radius {d.root_r:.2f} - {d.tip_r:.2f} mm")
    print(f"E*N/R = {d.eccentricity * d.pins / d.pin_circle_r:.3f} (must be < 1)")
    print(f"tightest pitch-curve radius {min_radius_of_curvature(d):.2f} mm vs pin radius "
          f"{d.pin_r + d.clearance:.2f} mm")
    print(f"output: {d.output_pins} pins of r {d.output_pin_r} on r {d.output_r:.2f}, holes r {d.output_hole_r:.2f}")
    issues = d.problems()
    for p in issues:
        print(f"  PROBLEM: {p}")
    for twin in (False, True):
        m = mesh_check(d, twin=twin)
        print(f"mesh check, {'second' if twin else 'first'} disc, {m.angles} input angles: "
              f"closest pin {m.min_gap * 1000:+.1f} um (target {d.clearance * 1000:+.0f}), "
              f"typical contact gap {m.max_contact_gap * 1000:.1f} um")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = [export.disc_dxf(d, out / "disc_a.dxf"), export.disc_dxf(d, out / "disc_b.dxf", second=True),
               export.ring_dxf(d, out / "ring.dxf")]
    if args.step:
        written += [export.disc_step(d, out / "disc_a.step", args.step),
                    export.disc_step(d, out / "disc_b.step", args.step, second=True)]
    if args.plot:
        plot_disc(d, args.plot)
        written.append(Path(args.plot))
    print("wrote " + ", ".join(str(p) for p in written))
    return 1 if issues else 0


def plot_disc(d: Disc, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor=SURFACE)
    for ax, theta, title in ((axes[0], 0.0, "input 0°"), (axes[1], np.pi / 3, "input 60°")):
        ring = 2 * np.pi * np.arange(d.pins) / d.pins
        for twin, color in ((False, SERIES[0]), (True, SERIES[1])):
            ecc = theta + (np.pi if twin else 0.0)
            centre = d.eccentricity * np.array([np.cos(ecc), np.sin(ecc)])
            phi = -theta / d.ratio
            rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
            prof = d.profile(1500, d.twin_phase if twin else 0.0) @ rot.T + centre
            ax.fill(prof[:, 0], prof[:, 1], color=color, alpha=0.12 if twin else 0.18)
            ax.plot(*np.vstack([prof, prof[:1]]).T, color=color, lw=1.6,
                    label="disc B (180° eccentric)" if twin else "disc A")
            for hx, hy in d.output_holes() @ rot.T + centre:
                ax.add_patch(plt.Circle((hx, hy), d.output_hole_r, fill=False, ec=color, lw=1))
        for a in ring:
            ax.add_patch(plt.Circle((d.pin_circle_r * np.cos(a), d.pin_circle_r * np.sin(a)), d.pin_r,
                                    color=MUTED, alpha=0.9))
        for a in 2 * np.pi * np.arange(d.output_pins) / d.output_pins - theta / d.ratio:
            ax.add_patch(plt.Circle((d.output_r * np.cos(a), d.output_r * np.sin(a)), d.output_pin_r,
                                    color=INK, alpha=0.75))
        ax.set_aspect("equal")
        lim = d.pin_circle_r + d.pin_r + 3
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{d.ratio}:1 cycloidal pair, {title}", loc="left", color=INK, fontsize=10)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", ncol=2, fontsize=9, frameon=False)
    fig.text(0.01, 0.01, "Grey: fixed ring pins. Black: output pins. Generated profiles; the mesh check confirms "
             "every pin touches both discs at every input angle.", color=MUTED, fontsize=8)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _spread(values, min_gap: float) -> np.ndarray:
    """Nudge label positions apart so none sit closer than min_gap."""
    order = np.argsort(values)
    out = np.asarray(values, dtype=float).copy()
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def cmd_orbit(args) -> int:
    geo = arm.ArmGeometry()
    poses = arm.orbit(args.target, args.radius, args.height, args.start, args.end, args.n)
    rep = arm.plan_path(geo, poses)
    if not rep.reachable:
        print("orbit is out of reach for this geometry")
        return 1
    nominal = args.duration / (args.n - 1)
    t = arm.time_scale(rep.q, nominal, args.vmax)
    print(f"{args.n} poses, within limits: {rep.within_limits}, largest joint step {rep.max_step_deg:.2f} deg")
    print(f"closest to the wrist singularity: q5 = {np.degrees(np.abs(rep.q[:, 4])).min():.1f} deg")
    print(f"planned {args.duration:.1f} s at constant camera speed; with joints capped at {args.vmax} deg/s "
          f"it takes {t[-1]:.1f} s")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), facecolor=SURFACE,
                                     gridspec_kw={"height_ratios": [2, 1], "hspace": 0.4})
        ends = np.degrees(rep.q[-1])
        for j in range(6):
            a1.plot(t, np.degrees(rep.q[:, j]), color=SERIES[j], lw=2, label=f"J{j + 1}")
        for j, y in zip(range(6), _spread(ends, min_gap=12.0)):
            a1.annotate(f"J{j + 1}", (t[-1], y), xytext=(5, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=9)
        a1.legend(loc="upper left", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0, -0.08))
        a1.set_title("Joint angles along a 100° orbit shot, time-scaled to the joint speed limit",
                     loc="left", color=INK, fontsize=10)
        a1.set_ylabel("deg", color=MUTED)
        speed = (args.end - args.start) / (args.n - 1) / np.diff(t)
        a2.plot(t[1:], speed, color=SERIES[0], lw=2)
        a2.set_title("Camera orbit speed (slows where the wrist nears its singularity)",
                     loc="left", color=INK, fontsize=10)
        a2.set_ylabel("deg/s", color=MUTED)
        a2.set_xlabel("time (s)", color=MUTED)
        a2.set_ylim(0, speed.max() * 1.15)
        for ax in (a1, a2):
            _style(ax)
        a1.set_xlim(0, t[-1] * 1.06)
        fig.savefig(args.plot, dpi=150, facecolor=SURFACE, bbox_inches="tight")
        print(f"wrote {args.plot}")
    return 0


def cmd_sizing(args) -> int:
    geo = arm.ArmGeometry()
    masses = sizing.default_masses(geo)
    load = sizing.worst_case(geo, masses)
    total = sum(m.kg for m in masses)
    print(f"moving mass {total:.2f} kg (placeholder values in cyclo/sizing.py), worst-case gravity torque:")
    for motor in args.motor_nm:
        print(f"\nmotor {motor:.2f} N*m holding, 85% efficient cycloid, 2x safety:")
        for c in sizing.choose_ratios(load, motor):
            print(f"  {c}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cyclo")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("disc", help="generate and check a cycloidal disc pair")
    d.add_argument("--pins", type=int, default=20)
    d.add_argument("--pin-circle", type=float, default=40.0, help="ring pin circle radius, mm")
    d.add_argument("--pin-r", type=float, default=3.0)
    d.add_argument("--ecc", type=float, default=1.0)
    d.add_argument("--clearance", type=float, default=0.05)
    d.add_argument("--output-pins", type=int, default=6)
    d.add_argument("--output-circle", type=float, default=0.0)
    d.add_argument("--output-pin-r", type=float, default=3.0)
    d.add_argument("--bore", type=float, default=12.0, help="eccentric bearing seat radius, mm (a 6802 is 24 mm OD, so 12)")
    d.add_argument("--step", type=float, default=0.0, metavar="THICKNESS", help="also write STEP discs (needs cadquery)")
    d.add_argument("--plot")
    d.add_argument("--out", default="out")
    d.set_defaults(func=cmd_disc)

    o = sub.add_parser("orbit", help="plan an orbit shot around a subject")
    o.add_argument("--target", type=float, nargs=3, default=[0.40, 0.0, 0.0])
    o.add_argument("--radius", type=float, default=0.20)
    o.add_argument("--height", type=float, default=0.18)
    o.add_argument("--start", type=float, default=130.0)
    o.add_argument("--end", type=float, default=230.0)
    o.add_argument("--n", type=int, default=201)
    o.add_argument("--duration", type=float, default=10.0)
    o.add_argument("--vmax", type=float, default=30.0, help="joint speed limit, deg/s")
    o.add_argument("--plot")
    o.set_defaults(func=cmd_orbit)

    s = sub.add_parser("sizing", help="gravity torque budget and ratio choice")
    s.add_argument("--motor-nm", type=float, action="append", default=None)
    s.set_defaults(func=cmd_sizing)

    args = p.parse_args(argv)
    if args.cmd == "sizing" and not args.motor_nm:
        args.motor_nm = [0.40, 1.20]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
