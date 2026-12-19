# 6-DOF cycloidal camera arm

A six-axis arm for positioning a camera or sensor head, with a cycloidal
drive in every joint. The mechanical design lives in SolidWorks
(`cad/solidworks/`); this repo is the engineering behind it: a cycloidal
disc generator that exports straight into SolidWorks and proves its own
profiles by simulating the mesh, closed-form kinematics for the arm, camera
move planning, and the torque budget that sizes each joint.

<!-- SolidWorks render or photo: docs/img/arm.png -->

## Why cycloidal drives, and why this layout

A camera arm needs large angular range, low backlash (backlash shows up as
jitter in the shot, amplified by the reach), and stiffness so the camera
doesn't wobble when the arm stops. A serial arm gives the range; a Stewart
platform would be stiffer but can only tilt the payload 20-30°. Cycloidal
reducers give 10:1 to 50:1 in one flat stage with many pins sharing the load
at once, so they're stiff and nearly backlash-free, and they print well.

Joints 1-3 position the wrist, joints 4-6 form a spherical wrist (all three
axes meet at one point) that orients the camera. That split is what makes the
inverse kinematics closed-form.

## Cycloidal discs

```console
$ python -m cyclo disc --pins 20 --pin-circle 40 --pin-r 3 --ecc 1.0 --clearance 0.05 --step 8 --plot pair.png
ratio 19:1, lobes 19, profile radius 35.95 - 37.95 mm
E*N/R = 0.500 (must be < 1)
tightest pitch-curve radius 8.15 mm vs pin radius 3.05 mm
output: 6 pins of r 3.0 on r 23.98, holes r 4.05
mesh check, first disc, 72 input angles: closest pin +49.6 um (target +50), typical contact gap 50.1 um
mesh check, second disc, 72 input angles: closest pin +49.6 um (target +50), typical contact gap 50.0 um
wrote out/disc_a.dxf, out/disc_b.dxf, out/ring.dxf, out/disc_a.step, out/disc_b.step, pair.png
```

![disc pair](docs/img/disc_pair.png)

What it does:

* Generates the disc outline from the standard parametric equations, with an
  equidistant clearance modification so printed discs don't bind.
* **Checks the profile by simulating it.** Cycloid equations get copied
  between projects with sign errors all the time. `mesh_check` turns the input
  through a full revolution, moves the disc the way the eccentric and the ring
  pins force it to, and measures the gap to every pin. A correct profile
  touches all of them at every angle and overlaps none; with 0.05 mm of
  clearance, every pin sits 0.05 mm away.
* **Twin discs.** Two discs on eccentrics 180° apart cancel the shaking force
  of one. The second disc has to be rotated half a lobe relative to its output
  holes, or it collides with the pins by most of a lobe height; there's a test
  that shows exactly that.
* Catches bad parameters before they reach CAD: lobes that loop over
  themselves (E·N/R ≥ 1), pins too fat for the tightest lobe curvature
  (undercut), ring pins that overlap, output holes too close to the lobes,
  bore or each other.
* Exports DXF with the outline as one closed spline (imports into a
  SolidWorks sketch cleanly), output holes and bearing bore on their own
  layers, plus the ring-pin layout for the housing. STEP too, if CadQuery is
  installed.

Sample output for the 19:1 disc above is in `examples/disc_19to1/`.

## Kinematics

`cyclo/arm.py`, standard DH:

| Joint | a | α | d | |
|---|---|---|---|---|
| 1 | 0 | +90° | d1 | base yaw |
| 2 | a2 | 0 | 0 | shoulder |
| 3 | 0 | +90° | 0 | elbow |
| 4 | 0 | −90° | d4 | forearm roll |
| 5 | 0 | +90° | 0 | wrist pitch |
| 6 | 0 | 0 | d6 | camera roll |

Inverse kinematics is closed form (Pieper's decoupling): put the wrist centre
in place with joints 1-3, then solve joints 4-6 as ZYZ Euler angles. It
returns all eight solutions (shoulder left/right, elbow up/down, wrist
flip), sorted nearest-first to the current pose. Tests check FK(IK(T)) = T to
1e-9 on random poses, that the original configuration is always recovered
first, the Jacobian against finite differences, and the wrist singularity
(joint 5 at zero), where it holds joint 4 still rather than spinning it.

The geometry values in `ArmGeometry` are placeholders of a plausible size
(0.58 m from shoulder to wrist). Replace them with the SolidWorks model's.

## Camera moves

A camera rig is judged on its moves, so there's a planner for them.
`look_at` builds a camera pose aimed at a subject with the horizon level;
`orbit` generates an arc of them; `plan_path` solves IK along the arc,
always taking the solution nearest the previous one so the arm never hops
between elbow-up and elbow-down mid-shot.

```console
$ python -m cyclo orbit --plot orbit.png
201 poses, within limits: True, largest joint step 3.14 deg
closest to the wrist singularity: q5 = 19.7 deg
planned 10.0 s at constant camera speed; with joints capped at 30.0 deg/s it takes 11.6 s
```

![orbit](docs/img/orbit.png)

The planning turned up something worth designing around. Halfway through a
100° orbit, with the camera between the arm and the subject, joint 5 gets
within 20° of zero. Near that wrist singularity, joints 4 and 6 have to turn
about 1/sin(q5), three times, faster than the camera itself, and joint 4 ends
up sweeping 240° over the shot. `time_scale` slows the move only where the
joint speed limit demands it (to half speed at the middle). The better fix is
mechanical: mount the camera on a 30-45° wedge on the flange so the usual
shooting poses keep joint 5 well away from zero.

## Torque budget

```console
$ python -m cyclo sizing
moving mass 4.15 kg (placeholder values in cyclo/sizing.py), worst-case gravity torque:

motor 0.40 N*m holding, 85% efficient cycloid, 2x safety:
  J2:  19.98 N*m  ratio 49:1  motor needs   480 mN*m  margin 0.83x  NOT ENOUGH: bigger motor, counterbalance, or a second stage
  J3:   8.28 N*m  ratio 49:1  motor needs   199 mN*m  margin 2.01x  ok
  J5:   1.81 N*m  ratio 11:1  motor needs   193 mN*m  margin 2.07x  ok

motor 1.20 N*m holding, 85% efficient cycloid, 2x safety:
  J2:  19.98 N*m  ratio 41:1  motor needs   573 mN*m  margin 2.09x  ok
  J3:   8.28 N*m  ratio 19:1  motor needs   513 mN*m  margin 2.34x  ok
```

(Trimmed: J1, J4 and J6 carry no gravity load and print "size it for
acceleration instead"; J5 is fine with either motor.)

Gravity torque on every joint comes from the Jacobian transpose of each
mass's weight, searched over the shoulder and elbow range, and is checked
against a hand calculation for the stretched-out arm. With the placeholder
masses, a NEMA17 can't hold the shoulder even through a 49:1 cycloid; the
options are a NEMA23 at 41:1, a gas spring to counterbalance the arm, or a
two-stage reducer. Put the real masses in from SolidWorks' mass properties
before deciding.

## Usage

```console
$ pip install -e ".[dev]"
$ pytest                     # 17 tests
$ python -m cyclo disc --help
```

## Repository layout

```
cyclo/          disc generator and mesh check, DXF/STEP export, arm kinematics, planning, sizing
tests/          pytest suite
examples/       generated DXF and STEP for a 19:1 disc pair
cad/            SolidWorks model and drawings
docs/img/       figures
```

## Next

- [ ] Real link lengths and masses from SolidWorks into `ArmGeometry` and `sizing.py`
- [ ] Print one J5-size cycloid, measure backlash and stiffness with a dial indicator
- [ ] Output-side encoders (AS5600 magnetic) on each joint, so backlash in the
      motor-side stage doesn't show up as pointing error
- [ ] Firmware: joint-space trajectory streaming, like the time-scaled orbit above

Built with help from Claude (Anthropic).
