import math

import numpy as np
import pytest

from cyclo import arm, sizing
from cyclo.disc import Disc, mesh_check, min_radius_of_curvature

GOOD = Disc(pins=20, pin_circle_r=40, pin_r=3, eccentricity=1.0, clearance=0.0, bearing_bore_r=12)


# ------------------------------------------------------------ disc

@pytest.mark.parametrize("pins, R, rr, e", [(20, 40, 3, 1.0), (12, 30, 2.5, 1.2), (30, 50, 2.5, 0.8)])
def test_every_pin_touches_and_none_overlaps(pins, R, rr, e):
    d = Disc(pins, R, rr, e)
    assert not d.problems()
    for twin in (False, True):
        m = mesh_check(d, steps=24, twin=twin)
        assert m.min_gap > -0.002          # polyline discretization, not real overlap
        assert m.max_contact_gap < 0.002


def test_clearance_shows_up_at_every_pin():
    d = Disc(20, 40, 3, 1.0, clearance=0.08)
    m = mesh_check(d, steps=24)
    assert m.min_gap == pytest.approx(0.08, abs=0.002)
    assert m.max_contact_gap == pytest.approx(0.08, abs=0.002)


def test_wrong_twin_phase_would_collide():
    # The half-lobe offset isn't decoration: without it the second disc
    # overlaps the pins by most of a lobe height.
    m_right = mesh_check(GOOD, steps=12, twin=True)
    m_wrong = mesh_check(GOOD, steps=12, twin=True, twin_phase=0.0)
    assert m_right.min_gap > -0.002
    assert m_wrong.min_gap < -0.5


def test_ratio_and_radii():
    assert GOOD.ratio == 19
    assert GOOD.root_r == pytest.approx(36.0)
    assert GOOD.tip_r == pytest.approx(38.0)
    assert np.hypot(*GOOD.profile(4000).T).min() == pytest.approx(36.0, abs=1e-3)


def test_problems_are_caught():
    assert any("undercut" in p for p in Disc(20, 40, 6, 1.9).problems())
    assert any("below 1" in p for p in Disc(20, 40, 1, 2.1).problems())
    assert any("overlap" in p for p in Disc(40, 30, 3, 0.5).problems())
    assert any("bearing bore" in p for p in Disc(20, 40, 3, 1.0, bearing_bore_r=30).problems())


def test_min_radius_of_curvature_for_a_circle_limit():
    # With almost no eccentricity the pitch curve is nearly a circle of radius R.
    d = Disc(20, 40, 3, 1e-4)
    assert min_radius_of_curvature(d) == pytest.approx(40, rel=0.01)


def test_output_holes_clear_their_pins_through_a_revolution():
    d = GOOD
    for theta in np.linspace(0, 2 * math.pi, 50):
        centre = d.eccentricity * np.array([math.cos(theta), math.sin(theta)])
        phi = -theta / d.ratio
        rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        holes = d.output_holes() @ rot.T + centre
        pins = d.output_holes() @ rot.T            # output pins turn with the output, no orbit
        gap = d.output_hole_r - d.output_pin_r - np.linalg.norm(holes - pins, axis=1)
        assert np.all(gap >= -1e-9)


# ------------------------------------------------------------ arm

GEO = arm.ArmGeometry()


def test_inverse_finds_eight_exact_solutions():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = np.radians(rng.uniform(GEO.lower, GEO.upper))
        T = arm.forward(GEO, q)
        sols = arm.inverse(GEO, T, near=q)
        assert len(sols) == 8
        for s in sols:
            assert np.allclose(arm.forward(GEO, s), T, atol=1e-9)
        assert np.allclose(sols[0], q, atol=1e-6)        # nearest-first ordering recovers the original


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = np.radians(rng.uniform(GEO.lower, GEO.upper))
        J = arm.jacobian(GEO, q)
        T0 = arm.forward(GEO, q)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = 1e-6
            Tp, Tm = arm.forward(GEO, q + dq), arm.forward(GEO, q - dq)
            assert np.allclose(J[:3, i], (Tp[:3, 3] - Tm[:3, 3]) / 2e-6, atol=1e-6)
            W = (Tp[:3, :3] - Tm[:3, :3]) / 2e-6 @ T0[:3, :3].T
            assert np.allclose(J[3:, i], [W[2, 1], W[0, 2], W[1, 0]], atol=1e-6)


def test_unreachable_pose_gives_no_solutions():
    T = np.eye(4)
    T[:3, 3] = [2.0, 0.0, 0.5]
    assert arm.inverse(GEO, T) == []


def test_wrist_singularity_keeps_joint_four():
    q = np.radians([20, 60, 100, 35, 0, -10])
    sols = arm.inverse(GEO, arm.forward(GEO, q), near=q)
    assert arm.wrist_singular(sols[0])
    assert sols[0][3] == pytest.approx(q[3])
    assert np.allclose(arm.forward(GEO, sols[0]), arm.forward(GEO, q), atol=1e-9)


def test_look_at_points_the_camera_and_keeps_it_level():
    T = arm.look_at([0.3, 0.2, 0.4], [0.5, 0.0, 0.1])
    z = T[:3, 2]
    assert np.allclose(z, np.array([0.2, -0.2, -0.3]) / np.linalg.norm([0.2, -0.2, -0.3]))
    assert abs(T[2, 0]) < 1e-12              # image x axis horizontal
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))


def test_orbit_is_smooth_and_time_scaling_respects_speed_limits():
    poses = arm.orbit([0.40, 0, 0.0], 0.20, 0.18, 130, 230, 201)
    rep = arm.plan_path(GEO, poses)
    assert rep.reachable and rep.within_limits
    assert rep.max_step_deg < 5.0            # no elbow or wrist flips mid-shot
    t = arm.time_scale(rep.q, 0.05, 30.0)
    rates = np.degrees(np.abs(np.diff(rep.q, axis=0))) / np.diff(t)[:, None]
    assert rates.max() <= 30.0 + 1e-9
    assert t[-1] > 0.05 * 200                # it did have to slow down near the wrist singularity


# ------------------------------------------------------------ sizing

def test_gravity_torque_matches_hand_calculation():
    masses = [sizing.Mass("payload", 2.0, 6, (0.0, 0.0, 0.0))]
    q = np.radians([0, 0, 90, 0, 0, 0])      # stretched out horizontally
    tau = sizing.gravity_torque(GEO, q, masses)
    reach = GEO.a2 + GEO.d4 + GEO.d6
    assert tau[1] == pytest.approx(2.0 * 9.81 * reach)
    assert tau[0] == pytest.approx(0.0, abs=1e-12)


def test_ratio_choice_flags_an_undersized_motor():
    tiny = sizing.choose_ratios(np.array([0, 50.0, 0, 0, 0, 0]), motor_nm=0.4)
    assert not tiny[1].ok and tiny[1].ratio == 49
    fine = sizing.choose_ratios(np.array([0, 5.0, 0, 0, 0, 0]), motor_nm=0.4)
    assert fine[1].ok and fine[1].margin >= 2.0
