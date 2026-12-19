# CAD

The arm itself is modeled in SolidWorks. Put the part and assembly files in
`solidworks/`, along with STEP exports so people without SolidWorks can open
them, and a couple of rendered images in `../docs/img/`.

## Importing a disc

1. `python -m cyclo disc ... --out out` with the parameters for that joint.
2. In SolidWorks: File > Open, choose `out/disc_a.dxf`, "Import to a new part
   as 2D sketch", units millimetres, Front plane.
3. Extruded Boss on the PROFILE layer's closed spline. The HOLES and BORE
   layers become cuts; CENTER is construction only.
4. Repeat for `disc_b.dxf`. It is not the same part rotated: its profile is
   turned half a lobe relative to the holes, which is what lets it run on the
   opposite eccentric.
5. `ring.dxf` is the pin circle for the housing.

Keep the generator parameters for each joint in a note in the part file, so
the disc can be regenerated when the pin size or clearance changes.
