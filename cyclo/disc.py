"""Cycloidal disc profiles, checked by simulating the mesh.

A ring of N fixed pins, a disc with N-1 lobes on an eccentric. One input turn
walks the disc back by one lobe, so the reduction is N-1 : 1 (output turns
opposite the input).

The profile is the usual parametric form (pin circle radius R, pin radius
Rr, eccentricity E):

    psi = atan2(sin((1-N)t), R/(E N) - cos((1-N)t))
    x   =  R cos t - Rr cos(t + psi) - E cos(N t)
    y   = -R sin t + Rr sin(t + psi) + E sin(N t)

Equations like these get copied between projects with sign errors all the
time, so `mesh_check` doesn't take them on trust: it places the disc at a
sequence of input angles, rotates it by -angle/(N-1), and measures the gap
between every ring pin and the disc outline. A correct profile touches every
pin at every angle and never overlaps one.

Clearance: real discs need a few hundredths of a millimetre of backlash so
they don't bind when printed or machined. `clearance` generates the profile
for a pin that much larger (an equidistant modification), so every pin ends
up that far from the disc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Disc:
    pins: int                   # N, ring pins; the disc has N-1 lobes
    pin_circle_r: float         # R, mm
    pin_r: float                # Rr, mm
    eccentricity: float         # E, mm
    clearance: float = 0.0      # mm, added to the pin radius when generating the profile
    output_pins: int = 6
    output_circle_r: float = 0.0    # 0 = put them halfway across the web automatically
    output_pin_r: float = 3.0
    bearing_bore_r: float = 0.0     # eccentric bearing seat; 0 = none drawn

    @property
    def ratio(self) -> int:
        return self.pins - 1

    @property
    def root_r(self) -> float:
        """Smallest radius of the profile (bottom of the valleys)."""
        return self.pin_circle_r - self.pin_r - self.clearance - self.eccentricity

    @property
    def tip_r(self) -> float:
        return self.pin_circle_r - self.pin_r - self.clearance + self.eccentricity

    @property
    def output_hole_r(self) -> float:
        # The output pins don't move relative to the output; relative to the
        # disc they orbit with radius E, so each hole is E larger.
        return self.output_pin_r + self.eccentricity + self.clearance

    @property
    def output_r(self) -> float:
        if self.output_circle_r:
            return self.output_circle_r
        return (self.root_r + self.bearing_bore_r) / 2

    def profile(self, n: int = 2000, phase: float = 0.0) -> np.ndarray:
        """Disc outline centred on the origin, as an (n, 2) array. `phase`
        rotates it, in radians (used for the second disc of a pair)."""
        N, R, E = self.pins, self.pin_circle_r, self.eccentricity
        Rr = self.pin_r + self.clearance
        t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        psi = np.arctan2(np.sin((1 - N) * t), R / (E * N) - np.cos((1 - N) * t))
        x = R * np.cos(t) - Rr * np.cos(t + psi) - E * np.cos(N * t)
        y = -R * np.sin(t) + Rr * np.sin(t + psi) + E * np.sin(N * t)
        c, s = math.cos(phase), math.sin(phase)
        return np.stack([c * x - s * y, s * x + c * y], axis=1)

    def output_holes(self) -> np.ndarray:
        a = 2 * math.pi * np.arange(self.output_pins) / self.output_pins
        return self.output_r * np.stack([np.cos(a), np.sin(a)], axis=1)

    @property
    def twin_phase(self) -> float:
        """Rotation of the second disc's profile, relative to its own holes,
        when its eccentric is 180 degrees from the first: half a lobe."""
        return -math.pi / self.ratio

    # ------------------------------------------------------------ checks

    def problems(self) -> list[str]:
        out = []
        N, R, E = self.pins, self.pin_circle_r, self.eccentricity
        Rr = self.pin_r + self.clearance
        lam = E * N / R
        if lam >= 1.0:
            out.append(f"E*N/R = {lam:.2f}: needs to be below 1 or the lobes loop over themselves")
        rho = min_radius_of_curvature(self)
        if Rr >= rho:
            out.append(f"pin radius {Rr:.2f} mm is at least the pitch curve's tightest radius "
                       f"{rho:.2f} mm: the lobes would undercut into a cusp")
        pin_gap = 2 * R * math.sin(math.pi / N) - 2 * self.pin_r
        if pin_gap <= 0:
            out.append(f"ring pins overlap each other ({pin_gap:.2f} mm gap)")
        if self.output_pins:
            web_out = self.root_r - (self.output_r + self.output_hole_r)
            web_in = (self.output_r - self.output_hole_r) - self.bearing_bore_r
            if web_out < 1.5:
                out.append(f"only {web_out:.2f} mm between the output holes and the lobe valleys")
            if web_in < 1.5:
                out.append(f"only {web_in:.2f} mm between the output holes and the bearing bore")
            between = 2 * self.output_r * math.sin(math.pi / self.output_pins) - 2 * self.output_hole_r
            if between < 1.5:
                out.append(f"only {between:.2f} mm between neighbouring output holes")
        return out


def min_radius_of_curvature(d: Disc, n: int = 20000) -> float:
    """Tightest convex radius of the pitch curve (the path of a pin centre
    relative to the disc). Offsetting it inward by more than this folds the
    profile over itself."""
    N, R, E = d.pins, d.pin_circle_r, d.eccentricity
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    dx = -R * np.sin(t) + E * N * np.sin(N * t)
    dy = -R * np.cos(t) + E * N * np.cos(N * t)
    ddx = -R * np.cos(t) + E * N * N * np.cos(N * t)
    ddy = R * np.sin(t) - E * N * N * np.sin(N * t)
    kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
    # The curve runs clockwise, so convex-outward lobes have negative kappa.
    convex = -kappa[kappa < 0]
    return float(1.0 / convex.max()) if convex.size else math.inf


def _gaps(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each point to a closed polyline; negative if inside it."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    out = np.empty(len(points))
    for k, p in enumerate(points):
        ap = p - a
        u = np.clip(np.sum(ap * ab, axis=1) / ab2, 0.0, 1.0)
        dist = np.hypot(*(ap - u[:, None] * ab).T).min()
        crosses = ((a[:, 1] > p[1]) != (b[:, 1] > p[1])) & \
                  (p[0] < (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-300) + a[:, 0])
        out[k] = -dist if crosses.sum() % 2 else dist
    return out


@dataclass
class MeshResult:
    min_gap: float           # most negative = deepest overlap; should be about +clearance
    max_contact_gap: float   # largest gap among the pins that should be touching
    angles: int


def mesh_check(d: Disc, steps: int = 72, n: int = 4000, twin: bool = False,
               twin_phase: float | None = None) -> MeshResult:
    """Turn the input through one revolution and measure every pin-to-disc gap.

    With twin=True this checks the second disc of a pair: eccentric at
    +180 degrees, profile rotated by twin_phase, same rotation as disc one
    (both drive the same output pins). `twin_phase` overrides that rotation,
    to show what happens with the wrong one.
    """
    N, R = d.pins, d.pin_circle_r
    k = np.arange(N)
    ring = R * np.stack([np.cos(2 * math.pi * k / N), np.sin(2 * math.pi * k / N)], axis=1)
    phase = (d.twin_phase if twin_phase is None else twin_phase) if twin else 0.0
    base = d.profile(n, phase=phase)
    gaps = []
    for theta in np.linspace(0, 2 * math.pi, steps, endpoint=False):
        ecc = theta + (math.pi if twin else 0.0)
        centre = d.eccentricity * np.array([math.cos(ecc), math.sin(ecc)])
        phi = -theta / d.ratio
        rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        disc = base @ rot.T + centre
        gaps.append(_gaps(ring, disc) - d.pin_r)
    g = np.array(gaps)
    return MeshResult(float(g.min()), float(np.median(g.max(axis=1))), steps)
