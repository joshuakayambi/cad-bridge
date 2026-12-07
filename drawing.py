"""Step 8a: workshop drawings. Front/top/side/isometric views of a part as a DXF for AutoCAD.

Views come from OpenCascade hidden-line removal, drawn 1:1 in mm (AutoCAD model-space
convention). Layers: VISIBLE, HIDDEN (dashed), DIMENSIONS, TEXT.
"""
import datetime
import math

import cadquery as cq
import ezdxf
from ezdxf.math import ConstructionArc
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

S3 = 1 / math.sqrt(3)
S2 = 1 / math.sqrt(2)
# view: (direction towards the viewer, drawing x-axis)
VIEW_DIRS = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "iso": ((S3, -S3, S3), (S2, S2, 0)),
}


def _hlr(shape, view):
    normal, xdir = VIEW_DIRS[view]
    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*normal), gp_Dir(*xdir))))
    algo.Update()
    algo.Hide()
    out = HLRBRep_HLRToShape(algo)
    visible, hidden = [], []
    for getter, bucket in ((out.VCompound, visible), (out.OutLineVCompound, visible),
                           (out.Rg1LineVCompound, visible), (out.HCompound, hidden)):
        comp = getter()
        if not comp.IsNull():
            bucket.extend(cq.Shape.cast(comp).Edges())
    return visible, hidden


def _edge_entities(edge):
    """Turn a projected edge into ('line', p, q) / ('circle', c, r) / ('arc', ...) / ('poly', pts)."""
    kind = edge.geomType()
    p, q = edge.startPoint(), edge.endPoint()
    if kind == "LINE":
        return ("line", (p.x, p.y), (q.x, q.y))
    if kind == "CIRCLE":
        c, r = edge.arcCenter(), edge.radius()
        if (p - q).Length < 1e-6:
            return ("circle", (c.x, c.y), r)
        # DXF arcs always run counter-clockwise from start to end angle. Projected edges
        # can run either way, so pick the order whose sweep passes through the midpoint.
        m = edge.positionAt(0.5)
        a_p, a_q, a_m = (math.degrees(math.atan2(v.y - c.y, v.x - c.x)) % 360 for v in (p, q, m))
        if (a_m - a_p) % 360 > (a_q - a_p) % 360:
            a_p, a_q = a_q, a_p
        return ("arc", ConstructionArc((c.x, c.y), r, a_p, a_q))
    pts = [edge.positionAt(t / 24) for t in range(25)]
    return ("poly", [(v.x, v.y) for v in pts])


def _bounds(entities):
    xs, ys = [], []
    for e in entities:
        if e[0] == "line":
            xs += [e[1][0], e[2][0]]; ys += [e[1][1], e[2][1]]
        elif e[0] == "circle":
            xs += [e[1][0] - e[2], e[1][0] + e[2]]; ys += [e[1][1] - e[2], e[1][1] + e[2]]
        elif e[0] == "arc":
            b = e[1].bounding_box
            xs += [b.extmin.x, b.extmax.x]; ys += [b.extmin.y, b.extmax.y]
        else:
            xs += [p[0] for p in e[1]]; ys += [p[1] for p in e[1]]
    return min(xs), min(ys), max(xs), max(ys)


def _add(msp, ent, dx, dy, layer):
    attribs = {"layer": layer}
    if ent[0] == "line":
        msp.add_line((ent[1][0] + dx, ent[1][1] + dy), (ent[2][0] + dx, ent[2][1] + dy), dxfattribs=attribs)
    elif ent[0] == "circle":
        msp.add_circle((ent[1][0] + dx, ent[1][1] + dy), ent[2], dxfattribs=attribs)
    elif ent[0] == "arc":
        a = ent[1]
        msp.add_arc((a.center.x + dx, a.center.y + dy), a.radius, a.start_angle, a.end_angle, dxfattribs=attribs)
    else:
        msp.add_lwpolyline([(x + dx, y + dy) for x, y in ent[1]], dxfattribs=attribs)


def make_drawing(shape, dxf_path, title, projection="first", hidden_lines=True, material=None):
    """Write a dimensioned multi-view drawing. Returns a summary dict."""
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.layers.add("VISIBLE", color=7, lineweight=50)
    doc.layers.add("HIDDEN", color=8, linetype="DASHED", lineweight=25)
    doc.layers.add("DIMENSIONS", color=3, lineweight=18)
    doc.layers.add("TEXT", color=2, lineweight=25)
    msp = doc.modelspace()

    bb = shape.BoundingBox()
    size = max(bb.xlen, bb.ylen, bb.zlen)
    gap = max(size * 0.45, 25)
    text_h = max(size * 0.035, 2.5)

    views = {}
    for name in ("front", "top", "left" if projection == "first" else "right", "iso"):
        vis, hid = _hlr(shape, name)
        vis_e = [_edge_entities(e) for e in vis]
        hid_e = [_edge_entities(e) for e in hid] if hidden_lines and name != "iso" else []
        views[name] = (vis_e, hid_e, _bounds(vis_e + hid_e))
    side = "left" if projection == "first" else "right"

    # Place views around the front view (first angle: plan below, left view on the right;
    # third angle: plan above, right view on the right). Iso goes in the free corner.
    fx0, fy0, fx1, fy1 = views["front"][2]
    tx0, ty0, tx1, ty1 = views["top"][2]
    sx0, sy0, sx1, sy1 = views[side][2]
    ix0, iy0, ix1, iy1 = views["iso"][2]
    # Front view sits with its lower-left corner at (0, 0)
    offsets = {"front": (-fx0, -fy0)}
    # Plan shares the front view's x-axis, so the same x offset keeps them aligned
    plan_y = -gap - ty1 if projection == "first" else (fy1 - fy0) + gap - ty0
    offsets["top"] = (-fx0, plan_y)
    # Side view shares the front view's height axis, so it sits level with it
    offsets[side] = ((fx1 - fx0) + gap - sx0, -sy0)
    iso_y = -gap - (iy1 - iy0) - iy0 if projection == "first" else (fy1 - fy0) + gap - iy0
    offsets["iso"] = ((fx1 - fx0) + gap - ix0, iso_y)

    counts = {}
    for name, (vis_e, hid_e, _) in views.items():
        dx, dy = offsets[name]
        for e in hid_e:
            _add(msp, e, dx, dy, "HIDDEN")
        for e in vis_e:
            _add(msp, e, dx, dy, "VISIBLE")
        counts[name] = (len(vis_e), len(hid_e))

    # Overall dimensions: width + height on the front view, depth on the side view
    dim_style = "EZDXF"
    style = doc.dimstyles.get(dim_style).dxf
    style.dimtxt = text_h
    style.dimasz = text_h * 0.8
    style.dimlfac = 1          # ezdxf's default style multiplies by 100 (m -> cm); we draw in mm
    style.dimdec = 2
    style.dimzin = 8           # drop trailing zeros: 3.2 not 3.20, 30 not 30.00
    off = text_h * 3
    w, h = fx1 - fx0, fy1 - fy0
    sdx, sdy = offsets[side]
    sw = sx1 - sx0
    dims = [
        msp.add_linear_dim(base=(0, h + off), p1=(0, h), p2=(w, h), dimstyle=dim_style,
                           dxfattribs={"layer": "DIMENSIONS"}),
        msp.add_linear_dim(base=(-off, 0), p1=(0, 0), p2=(0, h), angle=90, dimstyle=dim_style,
                           dxfattribs={"layer": "DIMENSIONS"}),
        msp.add_linear_dim(base=(sx0 + sdx, sy1 + sdy + off), p1=(sx0 + sdx, sy1 + sdy),
                           p2=(sx1 + sdx, sy1 + sdy), dimstyle=dim_style, dxfattribs={"layer": "DIMENSIONS"}),
    ]
    for d in dims:
        d.render()

    # Hole diameters on the plan view, one label per distinct size. Leaders run diagonally UP
    # (into the gap between the views, away from the title block) to just past the plan's
    # outline, so the text never sits on the part. Each size goes on the hole with the shortest
    # leader whose label doesn't crowd one already placed.
    tdx, tdy = offsets["top"]
    px0, py0, px1, py1 = tx0 + tdx, ty0 + tdy, tx1 + tdx, ty1 + tdy
    pcx = (px0 + px1) / 2
    holes = {}
    for e in views["top"][0]:
        if e[0] == "circle" and e[2] < size * 0.45:
            holes.setdefault(round(e[2], 2), []).append((e[1][0] + tdx, e[1][1] + tdy))
    labelled, placed, placed_text = set(), [], []
    for r, centres in holes.items():
        half_text = (len(f"{2 * r:g}") + 1) * text_h * 0.35
        options = []
        for p in centres:
            for angle in ((45, 135) if p[0] >= pcx else (135, 45)):
                ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                to_edge = min((px1 - p[0]) / ux if ux > 0 else (px0 - p[0]) / ux, (py1 - p[1]) / uy)
                # Text is horizontal, so on a 45° leader its half-width needs ~1.42x the reach
                reach = max(to_edge + (text_h + half_text) * 1.42, r + text_h * 4)
                loc = (p[0] + reach * ux, p[1] + reach * uy)
                crowded = (any(math.dist(loc, q) < text_h * 6 for q in placed_text)
                           or any(math.dist(p, q) < text_h * 3 for q in placed))
                options.append((crowded, round(reach, 3), p, loc))
        _, _, c, loc = min(options, key=lambda o: o[:2])
        labelled.add(r)
        placed.append(c)
        placed_text.append(loc)
        msp.add_diameter_dim(center=c, radius=r, location=loc, dimstyle=dim_style,
                             override={"dimtih": 1, "dimtoh": 1},   # horizontal, readable text
                             dxfattribs={"layer": "DIMENSIONS"}).render()

    # Title block text under the drawing
    lowest = min(-gap - (ty1 - ty0), iso_y + iy0) if projection == "first" else -off * 2
    lines = [title.upper(),
             f"Scale 1:1   Units: mm   {'First' if projection == 'first' else 'Third'}-angle projection",
             f"Overall {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm"
             + (f"   Material: {material}" if material else ""),
             f"Drawn by CAD Bridge, {datetime.date.today():%d %b %Y}"]
    for k, line in enumerate(lines):
        msp.add_text(line, height=text_h * (1.4 if k == 0 else 1),
                     dxfattribs={"layer": "TEXT"}).set_placement((0, lowest - off * 2 - k * text_h * 2.2))

    doc.saveas(dxf_path)
    return {"views": counts, "hole_sizes_mm": sorted(2 * r for r in labelled),
            "overall_mm": [bb.xlen, bb.ylen, bb.zlen], "projection": projection}


def preview_png(dxf_path, png_path):
    """Render the DXF to a PNG (white paper) so the drawing can be checked by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import BackgroundPolicy, ColorPolicy, Configuration
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

    doc = ezdxf.readfile(dxf_path)
    fig = plt.figure(figsize=(11, 8.5), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    cfg = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.BLACK)
    Frontend(RenderContext(doc), MatplotlibBackend(ax), config=cfg).draw_layout(doc.modelspace())
    fig.savefig(png_path, facecolor="white")
    plt.close(fig)
