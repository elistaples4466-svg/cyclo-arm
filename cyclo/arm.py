"""Kinematics for the 6-DOF arm: three positioning joints, spherical wrist.

Standard DH, Rz(theta) Tz(d) Tx(a) Rx(alpha):

    joint   a     alpha   d      role
    1       0     +90     d1     base yaw
    2       a2    0       0      shoulder pitch (theta2 = upper arm elevation)
    3       0     +90     0      elbow pitch
    4       0     -90     d4     forearm roll (d4 = forearm length)
    5       0     +90     0      wrist pitch
    6       0     0       d6     camera roll (d6 = flange to camera mount)

Joints 4-6 meet at one point, the wrist centre, which splits inverse
kinematics in two (Pieper): position the wrist centre with joints 1-3, then
orient the camera with 4-6. Both halves are closed form, so there are up to
eight exact solutions and no iteration.

Lengths here are in metres. The values in ArmGeometry() are placeholders of
a sensible size; replace them with the SolidWorks model's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArmGeometry:
    d1: float = 0.180     # base plate to shoulder axis
    a2: float = 0.300     # shoulder axis to elbow axis
    d4: float = 0.280     # elbow axis to wrist centre
    d6: float = 0.080     # wrist centre to camera mount face
    lower: tuple = (-170, -10, -150, -180, -115, -180)    # degrees
    upper: tuple = (170, 190, 150, 180, 115, 180)

    @property
    def dh(self):
        h = math.pi / 2
        return [(0.0, h, self.d1), (self.a2, 0.0, 0.0), (0.0, h, 0.0),
                (0.0, -h, self.d4), (0.0, h, 0.0), (0.0, 0.0, self.d6)]


def _dh(theta, a, alpha, d) -> np.ndarray:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def frames(geo: ArmGeometry, q) -> list[np.ndarray]:
    """T_0^i for i = 0..6, joint angles in radians."""
    T = np.eye(4)
    out = [T]
    for qi, (a, alpha, d) in zip(q, geo.dh):
        T = T @ _dh(qi, a, alpha, d)
        out.append(T)
    return out


def forward(geo: ArmGeometry, q) -> np.ndarray:
    return frames(geo, q)[-1]


def jacobian(geo: ArmGeometry, q) -> np.ndarray:
    """6x6 geometric Jacobian: rows vx vy vz wx wy wz."""
    fs = frames(geo, q)
    p = fs[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z, o = fs[i][:3, 2], fs[i][:3, 3]
        J[:3, i] = np.cross(z, p - o)
        J[3:, i] = z
    return J


def wrist_singular(q, tol_deg: float = 2.0) -> bool:
    """Joints 4 and 6 line up when joint 5 is at zero, and one degree of freedom vanishes."""
    return abs(math.sin(q[4])) < math.sin(math.radians(tol_deg))


def inverse(geo: ArmGeometry, T: np.ndarray, near=None) -> list[np.ndarray]:
    """Every exact solution, sorted so the one closest to `near` comes first."""
    R, p = T[:3, :3], T[:3, 3]
    pc = p - geo.d6 * R[:, 2]                   # wrist centre
    sols = []
    base = math.atan2(pc[1], pc[0])
    for q1, sign_r in ((base, 1.0), (base + math.pi, -1.0)):
        r = sign_r * math.hypot(pc[0], pc[1])
        s = pc[2] - geo.d1
        D = (r * r + s * s - geo.a2 ** 2 - geo.d4 ** 2) / (2 * geo.a2 * geo.d4)
        if abs(D) > 1.0 + 1e-12:
            continue                            # wrist centre out of reach
        D = max(-1.0, min(1.0, D))
        for elbow in (1.0, -1.0):
            phi = elbow * math.acos(D)          # angle between upper arm and forearm lines
            q2 = math.atan2(s, r) - math.atan2(geo.d4 * math.sin(phi), geo.a2 + geo.d4 * math.cos(phi))
            # The forearm sits 90 degrees off joint 3's x axis (alpha3 = 90).
            q3 = phi + math.pi / 2
            R03 = frames(geo, [q1, q2, q3, 0, 0, 0])[3][:3, :3]
            W = R03.T @ R
            for flip in (1.0, -1.0):
                s5 = flip * math.hypot(W[0, 2], W[1, 2])
                q5 = math.atan2(s5, W[2, 2])
                if abs(s5) < 1e-9:
                    # Wrist singular: only q4 + q6 is defined. Keep q4 at the
                    # caller's value (or 0) so the arm doesn't spin it.
                    q4 = near[3] if near is not None else 0.0
                    q6 = math.atan2(W[1, 0], W[0, 0]) - q4 * (1 if W[2, 2] > 0 else -1)
                else:
                    q4 = math.atan2(flip * W[1, 2], flip * W[0, 2])
                    q6 = math.atan2(flip * W[2, 1], -flip * W[2, 0])
                sols.append(np.array([q1, q2, q3, q4, q5, q6]))

    sols = [_wrap(s) for s in sols]
    if near is not None:
        near = np.asarray(near, dtype=float)
        sols = [_unwrap_toward(s, near) for s in sols]
        sols.sort(key=lambda s: float(np.max(np.abs(s - near))))
    return sols


def within_limits(geo: ArmGeometry, q) -> bool:
    d = np.degrees(q)
    return bool(np.all(d >= np.array(geo.lower) - 1e-9) and np.all(d <= np.array(geo.upper) + 1e-9))


def _wrap(q: np.ndarray) -> np.ndarray:
    return (q + math.pi) % (2 * math.pi) - math.pi


def _unwrap_toward(q: np.ndarray, near: np.ndarray) -> np.ndarray:
    return near + _wrap(q - near)


# ------------------------------------------------------------ camera moves

def look_at(eye, target, up=(0.0, 0.0, 1.0), roll_deg: float = 0.0) -> np.ndarray:
    """Pose with the camera at `eye`, optical axis (+z) on `target`, image
    x axis level with the horizon unless rolled."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("looking straight along the up vector: roll is undefined")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x, y = c * x + s * y, -s * x + c * y
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = eye
    return T


@dataclass
class PathReport:
    q: np.ndarray                 # (n, 6) radians
    reachable: bool
    within_limits: bool
    max_step_deg: float           # biggest joint jump between neighbouring poses
    min_manipulability: float
    wrist_singular_at: list[int]


def plan_path(geo: ArmGeometry, poses, start=None) -> PathReport:
    """IK along a sequence of poses, always taking the solution nearest the
    previous one, so the arm moves smoothly instead of hopping between
    elbow-up and elbow-down halfway through a shot."""
    qs, prev = [], None if start is None else np.asarray(start, float)
    reachable = True
    for T in poses:
        sols = inverse(geo, T, near=prev)
        if prev is None:
            sols.sort(key=lambda s: (not within_limits(geo, s), abs(s[2] - math.pi / 2)))
        if not sols:
            reachable = False
            break
        prev = sols[0]
        qs.append(prev)
    q = np.array(qs) if qs else np.zeros((0, 6))
    steps = np.degrees(np.abs(np.diff(q, axis=0))).max() if len(q) > 1 else 0.0
    manip = [abs(np.linalg.det(jacobian(geo, qi))) for qi in q] or [0.0]
    return PathReport(q, reachable, all(within_limits(geo, qi) for qi in q), float(steps),
                      float(min(manip)), [i for i, qi in enumerate(q) if wrist_singular(qi)])


def time_scale(q: np.ndarray, nominal_dt: float, vmax_deg_s) -> np.ndarray:
    """Timestamps for a joint path: each segment takes nominal_dt, or longer
    if some joint would otherwise exceed its speed limit.

    Near a wrist singularity joints 4 and 6 have to move roughly 1/sin(q5)
    times faster than the camera turns, so a move planned at constant camera
    speed gets slowed down exactly where it needs to be and nowhere else.
    """
    vmax = np.radians(np.broadcast_to(np.asarray(vmax_deg_s, dtype=float), (6,)))
    dq = np.abs(np.diff(q, axis=0))
    dt = np.maximum(nominal_dt, (dq / vmax).max(axis=1))
    return np.concatenate([[0.0], np.cumsum(dt)])


def orbit(target, radius: float, height: float, start_deg: float, end_deg: float, n: int = 90):
    """Camera poses on a horizontal arc around a subject, all looking at it."""
    target = np.asarray(target, dtype=float)
    poses = []
    for a in np.radians(np.linspace(start_deg, end_deg, n)):
        eye = target + np.array([radius * math.cos(a), radius * math.sin(a), height])
        poses.append(look_at(eye, target))
    return poses
