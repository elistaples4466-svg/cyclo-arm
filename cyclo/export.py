"""DXF (and optionally STEP) output for importing a disc into SolidWorks.

SolidWorks: File > Open the DXF, import to a new part as a 2D sketch on the
Front plane, then Extruded Boss. The profile comes in as one closed spline
through the fit points, which extrudes cleanly; a polyline of a few thousand
segments also works but makes rebuilds slow.

Layers: PROFILE (outline), HOLES (output pin holes), BORE (eccentric bearing
seat), CENTER (construction marks, don't extrude).
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import numpy as np

from .disc import Disc


def disc_dxf(d: Disc, path: str | Path, second: bool = False, points: int = 720) -> Path:
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    for name, color in (("PROFILE", 7), ("HOLES", 1), ("BORE", 5), ("CENTER", 8)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()

    profile = d.profile(points, phase=d.twin_phase if second else 0.0)
    pts = [(float(x), float(y), 0.0) for x, y in profile]
    msp.add_spline(fit_points=pts + [pts[0]], dxfattribs={"layer": "PROFILE"}).closed = True
    for x, y in d.output_holes():
        msp.add_circle((float(x), float(y)), d.output_hole_r, dxfattribs={"layer": "HOLES"})
    if d.bearing_bore_r:
        msp.add_circle((0.0, 0.0), d.bearing_bore_r, dxfattribs={"layer": "BORE"})
    s = 0.15 * d.pin_circle_r
    msp.add_line((-s, 0), (s, 0), dxfattribs={"layer": "CENTER"})
    msp.add_line((0, -s), (0, s), dxfattribs={"layer": "CENTER"})
    path = Path(path)
    doc.saveas(path)
    return path


def ring_dxf(d: Disc, path: str | Path, housing_margin: float = 8.0) -> Path:
    """Pin circle layout for the housing: pin holes plus the housing bore."""
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.layers.add("PINS", color=1)
    doc.layers.add("HOUSING", color=7)
    msp = doc.modelspace()
    k = np.arange(d.pins)
    for a in 2 * np.pi * k / d.pins:
        msp.add_circle((d.pin_circle_r * np.cos(a), d.pin_circle_r * np.sin(a)), d.pin_r,
                       dxfattribs={"layer": "PINS"})
    msp.add_circle((0.0, 0.0), d.pin_circle_r + d.pin_r + housing_margin, dxfattribs={"layer": "HOUSING"})
    path = Path(path)
    doc.saveas(path)
    return path


def disc_step(d: Disc, path: str | Path, thickness: float, second: bool = False) -> Path:
    import cadquery as cq   # optional dependency

    pts = [tuple(p) for p in d.profile(360, phase=d.twin_phase if second else 0.0)]
    body = cq.Workplane("XY").spline(pts, periodic=True).close().extrude(thickness)
    for x, y in d.output_holes():
        body = body.cut(cq.Workplane("XY").center(float(x), float(y)).circle(d.output_hole_r).extrude(thickness))
    if d.bearing_bore_r:
        body = body.cut(cq.Workplane("XY").circle(d.bearing_bore_r).extrude(thickness))
    path = Path(path)
    cq.exporters.export(body, str(path))
    return path
