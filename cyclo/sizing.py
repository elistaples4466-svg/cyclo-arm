"""Joint torque budget and cycloidal ratio selection.

Each mass (links, the actuators riding on the arm, the camera) is a point at
its centre of gravity. Gravity torque on every joint is J_v(point)^T m g,
summed over the points, which handles any arm pose without writing out
moment arms by hand. The worst case is searched over shoulder and elbow
angles; it's usually the arm stretched out horizontal.

Masses and positions below are placeholders of a plausible size: weigh the
real parts and take centres of gravity from the SolidWorks mass properties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .arm import ArmGeometry, frames

G = 9.81


@dataclass(frozen=True)
class Mass:
    name: str
    kg: float
    frame: int          # carried by link `frame` (0 = base, 6 = flange)
    offset: tuple       # CG position in that frame, metres


def default_masses(geo: ArmGeometry) -> list[Mass]:
    return [
        Mass("J3 actuator (at elbow)", 0.90, 2, (0.0, 0.0, 0.0)),
        Mass("upper arm tube", 0.35, 2, (-geo.a2 / 2, 0.0, 0.0)),
        Mass("forearm tube", 0.30, 3, (0.0, 0.0, geo.d4 / 2)),
        Mass("J4 actuator", 0.50, 3, (0.0, 0.0, 0.06)),
        Mass("J5 actuator (at wrist)", 0.50, 4, (0.0, 0.0, 0.0)),
        Mass("J6 actuator", 0.40, 5, (0.0, 0.0, 0.04)),
        Mass("camera + lens", 1.20, 6, (0.0, 0.0, 0.06)),
    ]


def _point(fs, m: Mass) -> np.ndarray:
    T = fs[m.frame]
    return T[:3, :3] @ np.asarray(m.offset) + T[:3, 3]


def gravity_torque(geo: ArmGeometry, q, masses: list[Mass]) -> np.ndarray:
    fs = frames(geo, q)
    tau = np.zeros(6)
    for m in masses:
        p = _point(fs, m)
        for i in range(m.frame):              # only joints upstream of the mass feel it
            z, o = fs[i][:3, 2], fs[i][:3, 3]
            tau[i] += np.dot(np.cross(z, p - o), np.array([0.0, 0.0, -m.kg * G]))
    return -tau                                 # torque the motor must supply to hold still


def worst_case(geo: ArmGeometry, masses: list[Mass], steps: int = 37) -> np.ndarray:
    worst = np.zeros(6)
    for q2 in np.radians(np.linspace(geo.lower[1], geo.upper[1], steps)):
        for q3 in np.radians(np.linspace(geo.lower[2], geo.upper[2], steps)):
            for q5 in np.radians((-90.0, 0.0, 90.0)):
                tau = gravity_torque(geo, [0.0, q2, q3, 0.0, q5, 0.0], masses)
                worst = np.maximum(worst, np.abs(tau))
    return worst


@dataclass
class Choice:
    joint: int
    load_nm: float
    ratio: int
    motor_nm_needed: float
    margin: float
    ok: bool

    def __str__(self) -> str:
        if self.load_nm < 1e-6:
            return f"J{self.joint}: no gravity load, size it for acceleration instead"
        verdict = "ok" if self.ok else "NOT ENOUGH: bigger motor, counterbalance, or a second stage"
        return (f"J{self.joint}: {self.load_nm:6.2f} N*m  ratio {self.ratio:2}:1  "
                f"motor needs {self.motor_nm_needed * 1000:5.0f} mN*m  margin {self.margin:4.2f}x  {verdict}")


def choose_ratios(load: np.ndarray, motor_nm: float, efficiency: float = 0.85,
                  safety: float = 2.0, ratios=(9, 11, 15, 19, 25, 29, 35, 41, 49)) -> list[Choice]:
    """Smallest standard ratio per joint that leaves `safety` x margin.

    Smaller ratios mean faster joints and less ripple, so take the least that
    works. If even the largest ratio falls short, it's reported as such
    rather than quietly returned: one cycloidal stage tops out somewhere
    around 50:1 before the lobes get too fine to print or machine well.
    """
    out = []
    for j, tau in enumerate(load, start=1):
        pick = next((r for r in ratios if motor_nm * r * efficiency >= safety * tau), ratios[-1])
        needed = tau / (pick * efficiency)
        margin = motor_nm / needed if needed > 0 else math.inf
        out.append(Choice(j, float(tau), pick, needed, margin, margin >= safety - 1e-9))
    return out
