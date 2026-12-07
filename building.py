"""Step 8b: buildings. Walls, slabs, doors, windows, stairs, railings, rooms and roofs from a
simple spec (mm), turned into a 3D model, an IFC file for ArchiCAD, DXF floor plans and
building checks.

Spec (all lengths in mm, plan coordinates [x, y]):
{
  "storeys": [{
    "name": "Ground floor", "elevation": 0, "height": 3000,
    "walls":    [{"id": "w1", "start": [0, 0], "end": [8000, 0], "thickness": 200}],
    "doors":    [{"wall": "w1", "offset": 1500, "width": 900, "height": 2100,
                  "opens_into": "Living room", "hinge": "start"}],
    "windows":  [{"wall": "w2", "offset": 2000, "width": 1200, "height": 1200, "sill": 900}],
    "stairs":   [{"start": [3500, 4500], "end": [7400, 4500], "width": 1000}],
    "railings": [{"start": [3400, 4950], "end": [7400, 4950], "height": 900}],
    "slab":     {"outline": [[0, 0], [8000, 0], [8000, 6000], [0, 6000]], "thickness": 200},
    "rooms":    [{"name": "Living room", "outline": [[100, 100], ...]}]
  }],
  "roof": {"type": "gable", "outline": [...rectangle...], "pitch_deg": 25, "overhang": 500,
           "thickness": 150, "ridge": "x"}
}
Walls are drawn on their centre line from the storey elevation up to the next floor slab.
Door/window "offset" is from the wall start to the opening's centre. A door swings into
"opens_into" (a room name, "inside" or "outside"; default: inward for outside doors, and
into the room rather than a hall/landing); "hinge" is the jamb nearer the wall's "start"
or "end". Stairs climb from "start" to "end" up to the next storey; the bridge fits the
steps. Floor slabs have their top at the storey elevation; leave a hole in the upper
slab over the stairs. Roof type "flat" (slab), "gable" or "hip" (rectangular outline).
"""
import math

import cadquery as cq
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

PLAN_CUT = 1000          # mm above floor where plans are cut (shows windows with sills below)
MAX_RISER = 180          # mm, target step height when fitting stairs
HEADROOM = 2000          # mm clear above stair treads
CIRCULATION = ("hall", "landing", "corridor", "stair", "lobby", "passage", "entrance", "foyer")


class BuildingError(ValueError):
    pass


def _is_circulation(room_name):
    return room_name is not None and any(k in room_name.lower() for k in CIRCULATION)


# ---------- reading the spec ----------

def normalise(spec):
    """Fill defaults, resolve references, fit stairs, resolve door swings, and validate."""
    storeys = spec.get("storeys") or []
    if not storeys:
        raise BuildingError("Add at least one storey with walls.")
    problems = []
    out = []
    for si, st in enumerate(storeys):
        name = st.get("name") or f"Storey {si + 1}"
        height = float(st.get("height", 3000))
        elev = float(st.get("elevation", sum(float(s.get("height", 3000)) for s in storeys[:si])))
        # Walls stop under the next storey's floor slab, unless given their own height
        above = storeys[si + 1].get("slab") if si + 1 < len(storeys) else None
        wall_top = height - (float(above.get("thickness", 200)) if above else 0)
        walls = []
        for wi, w in enumerate(st.get("walls") or []):
            (x0, y0), (x1, y1) = w["start"], w["end"]
            length = math.hypot(x1 - x0, y1 - y0)
            if length < 1:
                problems.append(f"{name}: wall {w.get('id', wi)} has no length.")
                continue
            walls.append({"id": str(w.get("id", f"w{wi + 1}")), "start": (x0, y0), "end": (x1, y1),
                          "length": length, "angle": math.atan2(y1 - y0, x1 - x0),
                          "thickness": float(w.get("thickness", 200)),
                          "height": float(w.get("height", wall_top))})
        by_id = {w["id"]: w for w in walls}
        by_index = {str(i): w for i, w in enumerate(walls)}

        def opening(o, kind, default_h, default_sill):
            ref = str(o.get("wall"))
            wall = by_id.get(ref) or by_index.get(ref)
            if wall is None:
                problems.append(f"{name}: {kind} refers to unknown wall '{ref}'.")
                return None
            item = {"wall": wall["id"], "offset": float(o["offset"]), "width": float(o.get("width", 900)),
                    "height": float(o.get("height", default_h)), "sill": float(o.get("sill", default_sill)),
                    "name": o.get("name"), "opens_into": o.get("opens_into"),
                    "hinge": o.get("hinge", "start")}
            if item["hinge"] not in ("start", "end"):
                problems.append(f"{name}: {kind} on wall {wall['id']} has hinge '{item['hinge']}' (use 'start' or 'end').")
            lo, hi = item["offset"] - item["width"] / 2, item["offset"] + item["width"] / 2
            if lo < 0 or hi > wall["length"]:
                problems.append(f"{name}: {kind} on wall {wall['id']} runs past the wall end "
                                f"(spans {lo:.0f}-{hi:.0f} mm of a {wall['length']:.0f} mm wall).")
            if item["sill"] + item["height"] > wall["height"]:
                problems.append(f"{name}: {kind} on wall {wall['id']} is taller than the wall.")
            return item

        doors = [d for d in (opening(o, "door", 2100, 0) for o in st.get("doors") or []) if d]
        windows = [w for w in (opening(o, "window", 1200, 900) for o in st.get("windows") or []) if w]

        for wall in walls:                                   # openings must not overlap in a wall
            spans = sorted((o["offset"] - o["width"] / 2, o["offset"] + o["width"] / 2)
                           for o in doors + windows if o["wall"] == wall["id"])
            for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
                if b0 < a1:
                    problems.append(f"{name}: openings overlap on wall {wall['id']} ({a0:.0f}-{a1:.0f} and {b0:.0f}-{b1:.0f} mm).")

        slab = st.get("slab")
        if slab:
            slab = {"outline": [tuple(p) for p in slab["outline"]], "thickness": float(slab.get("thickness", 200))}
        rooms = [{"name": r.get("name", f"Room {i + 1}"), "outline": [tuple(p) for p in r["outline"]]}
                 for i, r in enumerate(st.get("rooms") or [])]
        railings = []
        for i, r in enumerate(st.get("railings") or []):
            (x0, y0), (x1, y1) = r["start"], r["end"]
            length = math.hypot(x1 - x0, y1 - y0)
            if length < 1:
                problems.append(f"{name}: railing {i + 1} has no length.")
                continue
            railings.append({"start": (x0, y0), "end": (x1, y1), "length": length,
                             "angle": math.atan2(y1 - y0, x1 - x0), "height": float(r.get("height", 900)),
                             "thickness": 50.0})
        out.append({"name": name, "elevation": elev, "height": height, "walls": walls,
                    "doors": doors, "windows": windows, "slab": slab, "rooms": rooms,
                    "railings": railings, "stairs_raw": st.get("stairs") or []})

    for si, st in enumerate(out):                            # stairs need the next storey
        st["stairs"] = []
        for k, raw in enumerate(st.pop("stairs_raw")):
            if si + 1 >= len(out):
                problems.append(f"{st['name']}: stair {k + 1} is on the top storey, so it leads nowhere.")
                continue
            try:
                st["stairs"].append(fit_stair(raw, st, out[si + 1]))
            except (KeyError, ValueError) as err:
                problems.append(f"{st['name']}: stair {k + 1}: {err}")

    if problems:
        raise BuildingError("The building has problems:\n- " + "\n- ".join(problems))
    for st in out:
        try:
            resolve_doors(st, out)
        except BuildingError as err:
            problems.append(str(err))
    if problems:
        raise BuildingError("The building has problems:\n- " + "\n- ".join(problems))
    return out, normalise_roof(spec.get("roof"), out)


def normalise_roof(roof, storeys):
    if not roof:
        return None
    top = storeys[-1]
    kind = roof.get("type", "flat")
    if kind not in ("flat", "gable", "hip"):
        raise BuildingError(f"Roof type '{kind}' is not supported. Use 'flat', 'gable' or 'hip'.")
    outline = [tuple(p) for p in roof["outline"]]
    out = {"type": kind, "outline": outline, "elevation": top["elevation"] + top["height"],
           "thickness": float(roof.get("thickness", 250 if kind == "flat" else 150))}
    if kind == "flat":
        return out
    xs, ys = sorted({p[0] for p in outline}), sorted({p[1] for p in outline})
    if len(outline) != 4 or len(xs) != 2 or len(ys) != 2:
        raise BuildingError("A gable or hip roof needs a rectangular outline (4 corners, sides along x and y).")
    pitch = float(roof.get("pitch_deg", 25))
    if not 5 <= pitch <= 60:
        raise BuildingError(f"Roof pitch {pitch} degrees is outside 5-60.")
    ridge = roof.get("ridge") or ("x" if xs[1] - xs[0] >= ys[1] - ys[0] else "y")
    if ridge not in ("x", "y"):
        raise BuildingError("Roof 'ridge' must be 'x' or 'y'.")
    # The roof rests on the outer edge of the top walls, not their centre line, so its
    # underside is lifted by (half the outer wall thickness) x slope.
    seat = max((w["thickness"] for w in top["walls"]), default=200) / 2
    out.update(pitch_deg=pitch, overhang=float(roof.get("overhang", 500)), ridge=ridge,
               x0=xs[0], x1=xs[1], y0=ys[0], y1=ys[1],
               seat_lift=seat * math.tan(math.radians(pitch)))
    return out


def _wall_frame(wall):
    (x0, y0) = wall["start"]
    ux, uy = math.cos(wall["angle"]), math.sin(wall["angle"])
    return x0, y0, ux, uy


def opening_centre(wall, offset):
    x0, y0, ux, uy = _wall_frame(wall)
    return x0 + ux * offset, y0 + uy * offset


def footprint(st, storeys):
    """Plan area that counts as 'inside' for a storey."""
    for s in [st] + list(storeys):
        if s["slab"]:
            return Polygon(s["slab"]["outline"])
    rooms = [Polygon(r["outline"]) for r in st["rooms"]]
    return unary_union(rooms) if rooms else Polygon()


def _room_at(st, point):
    for r in st["rooms"]:
        if Polygon(r["outline"]).contains(Point(point)):
            return r["name"]
    return None


# ---------- doors: which way they swing ----------

def resolve_doors(st, storeys):
    """Decide each door's swing side (+1 = left of the wall direction, -1 = right)."""
    inside = footprint(st, storeys)
    for d in st["doors"]:
        w = next(x for x in st["walls"] if x["id"] == d["wall"])
        x0, y0, ux, uy = _wall_frame(w)
        cx, cy = opening_centre(w, d["offset"])
        nx, ny = -uy, ux
        reach = w["thickness"] / 2 + 300
        probes = {+1: (cx + nx * reach, cy + ny * reach), -1: (cx - nx * reach, cy - ny * reach)}
        room = {s: _room_at(st, p) for s, p in probes.items()}
        outside = {s: not inside.contains(Point(p)) for s, p in probes.items()}
        name_of = {s: ("outside" if outside[s] else room[s] or "unnamed space") for s in (1, -1)}

        want = d["opens_into"]
        if want:
            key = str(want).strip().lower()
            if key in ("outside", "out"):
                matches = [s for s in (1, -1) if outside[s]]
            elif key in ("inside", "in"):
                matches = [s for s in (1, -1) if not outside[s]]
            else:
                matches = [s for s in (1, -1) if room[s] and room[s].lower() == key]
            if len(matches) != 1:
                raise BuildingError(f"{st['name']}: door on wall {w['id']} cannot open into '{want}'; "
                                    f"the two sides are '{name_of[1]}' and '{name_of[-1]}'.")
            side = matches[0]
        elif outside[1] != outside[-1]:
            side = 1 if not outside[1] else -1                 # outside doors open inward
        elif _is_circulation(room[1]) and not _is_circulation(room[-1]):
            side = -1                                          # open into the room, not the hall
        elif _is_circulation(room[-1]) and not _is_circulation(room[1]):
            side = 1
        else:
            side = 1
        d["side"] = side
        d["into"] = name_of[side]
        d["from"] = name_of[-side]


def door_swing(st, d, steps=12):
    """Hinge point, closed and open leaf directions, and the swept area as a polygon."""
    w = next(x for x in st["walls"] if x["id"] == d["wall"])
    x0, y0, ux, uy = _wall_frame(w)
    nx, ny = -uy * d["side"], ux * d["side"]
    if d["hinge"] == "start":
        a = d["offset"] - d["width"] / 2
        closed = (ux, uy)
    else:
        a = d["offset"] + d["width"] / 2
        closed = (-ux, -uy)
    # hinge on the face of the wall the door swings towards
    face = w["thickness"] / 2
    hx, hy = x0 + ux * a + nx * face, y0 + uy * a + ny * face
    pts = [(hx, hy)]
    for k in range(steps + 1):
        t = math.pi / 2 * k / steps
        pts.append((hx + d["width"] * (math.cos(t) * closed[0] + math.sin(t) * nx),
                    hy + d["width"] * (math.cos(t) * closed[1] + math.sin(t) * ny)))
    return {"hinge": (hx, hy), "closed": closed, "open": (nx, ny), "area": Polygon(pts)}


# ---------- stairs ----------

def fit_stair(raw, st, upper):
    """Fit equal steps into a straight flight from `start` (foot) to `end` (top)."""
    (sx, sy), (ex, ey) = raw["start"], raw["end"]
    run = math.hypot(ex - sx, ey - sy)
    width = float(raw.get("width", 1000))
    rise_total = upper["elevation"] - st["elevation"]
    if run < 500:
        raise ValueError("start and end are too close together.")
    risers = max(2, math.ceil(rise_total / MAX_RISER - 1e-9))
    rise = rise_total / risers
    going = run / (risers - 1)            # the last riser steps up onto the upper floor
    angle = math.atan2(ey - sy, ex - sx)
    ux, uy = math.cos(angle), math.sin(angle)
    nx, ny = -uy, ux
    treads = []
    for k in range(1, risers):
        s0, s1 = (k - 1) * going, k * going
        corners = [(sx + ux * s + nx * o, sy + uy * s + ny * o)
                   for s, o in ((s0, -width / 2), (s1, -width / 2), (s1, width / 2), (s0, width / 2))]
        treads.append({"height": k * rise, "plan": Polygon(corners)})
    return {"start": (sx, sy), "end": (ex, ey), "width": width, "angle": angle, "run": run,
            "risers": risers, "rise": rise, "going": going, "pitch_deg": math.degrees(math.atan2(rise, going)),
            "treads": treads, "rise_total": rise_total,
            "plan": Polygon([(sx + nx * width / 2, sy + ny * width / 2), (sx - nx * width / 2, sy - ny * width / 2),
                             (ex - nx * width / 2, ey - ny * width / 2), (ex + nx * width / 2, ey + ny * width / 2)])}


def openings_above(st, upper, storeys):
    """Holes in the upper storey's floor over this storey (stairwells), as polygons."""
    if not upper["slab"]:
        return []
    holes = footprint(st, storeys).difference(Polygon(upper["slab"]["outline"]).buffer(1))
    parts = list(getattr(holes, "geoms", [holes]))
    return [p for p in parts if p.area > 200_000]          # ignore slivers under 0.2 m2


def _stair_solid(stair, z0, waist=150):
    # Treads 1..n-1; the last riser is the edge of the upper floor itself, so the flight's
    # top tread sits one rise below that floor.
    n, r, g = stair["risers"], stair["rise"], stair["going"]
    pts = [(0.0, 0.0)]
    for k in range(1, n):
        pts += [((k - 1) * g, k * r), (k * g, k * r)]
    pitch = math.atan2(r, g)
    drop = waist / math.cos(pitch)
    pts += [((n - 1) * g, (n - 1) * r - drop), (drop / math.tan(pitch), 0.0)]
    solid = cq.Workplane("XZ").polyline(pts).close().extrude(-stair["width"]).val()   # XZ: -extrude goes +y
    solid = solid.translate(cq.Vector(0, -stair["width"] / 2, 0))
    solid = solid.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), math.degrees(stair["angle"]))
    return solid.translate(cq.Vector(stair["start"][0], stair["start"][1], z0))


# ---------- 3D model ----------

def _box_along(wall, start, length, z0, height, depth):
    """A box lying along a wall: from `start` mm along it, `length` long, centred on it."""
    solid = cq.Solid.makeBox(length, depth, height, cq.Vector(start, -depth / 2, z0))
    solid = solid.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), math.degrees(wall["angle"]))
    return solid.translate(cq.Vector(wall["start"][0], wall["start"][1], 0))


def _slab_solid(outline, z_bottom, thickness):
    return cq.Workplane("XY").polyline(outline).close().extrude(thickness).translate((0, 0, z_bottom)).val()


def _gable_prism(roof, lift=0.0):
    """Solid under a two-slope roof surface along the ridge, raised by `lift` mm."""
    o, t = roof["overhang"], math.tan(math.radians(roof["pitch_deg"]))
    z_eave = roof["elevation"] + roof["seat_lift"] - o * t + lift
    if roof["ridge"] == "x":
        a0, a1, b0, b1 = roof["y0"] - o, roof["y1"] + o, roof["x0"] - o, roof["x1"] + o
        tri = [(a0, z_eave), (a1, z_eave), ((a0 + a1) / 2, z_eave + (a1 - a0) / 2 * t)]
        return cq.Workplane("YZ").polyline(tri).close().extrude(b1 - b0).translate((b0, 0, 0)).val()
    a0, a1, b0, b1 = roof["x0"] - o, roof["x1"] + o, roof["y0"] - o, roof["y1"] + o
    tri = [(a0, z_eave), (a1, z_eave), ((a0 + a1) / 2, z_eave + (a1 - a0) / 2 * t)]
    return cq.Workplane("XZ").polyline(tri).close().extrude(-(b1 - b0)).translate((0, b0, 0)).val()


def roof_solids(roof, top):
    """The roof as a solid, plus triangular gable-end walls for a gable roof."""
    if roof["type"] == "flat":
        return _slab_solid(roof["outline"], roof["elevation"], roof["thickness"]), []
    lift = roof["thickness"] / math.cos(math.radians(roof["pitch_deg"]))
    if roof["type"] == "gable":
        under, over = _gable_prism(roof), _gable_prism(roof, lift)
    else:                                   # hip = where the x-ridge and y-ridge gables overlap
        other = dict(roof, ridge="y" if roof["ridge"] == "x" else "x")
        under = _gable_prism(roof).intersect(_gable_prism(other))
        over = _gable_prism(roof, lift).intersect(_gable_prism(other, lift))
    shell = over.cut(under)
    gables = []
    if roof["type"] == "gable":
        # Gable-end infill: from the wall top up to the roof's underside, which sits
        # seat_lift above the wall top along the wall's centre line.
        t = math.tan(math.radians(roof["pitch_deg"]))
        thick = max((w["thickness"] for w in top["walls"]), default=200)
        z, s = roof["elevation"], roof["seat_lift"]
        a0, a1 = (roof["y0"], roof["y1"]) if roof["ridge"] == "x" else (roof["x0"], roof["x1"])
        profile = [(a0, z), (a1, z), (a1, z + s), ((a0 + a1) / 2, z + s + (a1 - a0) / 2 * t), (a0, z + s)]
        if roof["ridge"] == "x":
            for xc in (roof["x0"], roof["x1"]):
                gables.append(cq.Workplane("YZ").polyline(profile).close().extrude(thick)
                              .translate((xc - thick / 2, 0, 0)).val())
        else:
            for yc in (roof["y0"], roof["y1"]):
                gables.append(cq.Workplane("XZ").polyline(profile).close().extrude(-thick)
                              .translate((0, yc - thick / 2, 0)).val())
    return shell, gables


def model(storeys, roof):
    """Named solids: '<storey> walls', '<storey> slab', '<storey> stairs', '<storey> railings',
    'roof', 'gable ends'."""
    parts = {}
    for st in storeys:
        if st["walls"]:
            solids = []
            for w in st["walls"]:
                # extend each wall by half its thickness at both ends so corners close up
                ext = w["thickness"] / 2
                body = _box_along(w, -ext, w["length"] + 2 * ext, st["elevation"], w["height"], w["thickness"])
                for o in st["doors"] + st["windows"]:
                    if o["wall"] == w["id"]:
                        cut = _box_along(w, o["offset"] - o["width"] / 2, o["width"],
                                         st["elevation"] + o["sill"], o["height"], w["thickness"] + 20)
                        body = body.cut(cut)
                solids.append(body)
            walls = solids[0].fuse(*solids[1:]).clean() if len(solids) > 1 else solids[0]
            parts[f"{st['name']} walls"] = walls
        if st["slab"]:
            s = st["slab"]
            parts[f"{st['name']} slab"] = _slab_solid(s["outline"], st["elevation"] - s["thickness"], s["thickness"])
        if st["stairs"]:
            flights = [_stair_solid(s, st["elevation"]) for s in st["stairs"]]
            parts[f"{st['name']} stairs"] = flights[0].fuse(*flights[1:]) if len(flights) > 1 else flights[0]
        if st["railings"]:
            rails = [_box_along(r, 0, r["length"], st["elevation"], r["height"], r["thickness"])
                     for r in st["railings"]]
            parts[f"{st['name']} railings"] = rails[0].fuse(*rails[1:]) if len(rails) > 1 else rails[0]
    if roof:
        shell, gables = roof_solids(roof, storeys[-1])
        parts["roof"] = shell
        if gables:
            parts["gable ends"] = gables[0].fuse(*gables[1:])
    return parts


# ---------- checks ----------

def _guarded(point, st, tol=60):
    p = Point(point)
    for w in st["walls"]:
        if LineString([w["start"], w["end"]]).distance(p) <= w["thickness"] / 2 + tol:
            return True
    for r in st["railings"]:
        if LineString([r["start"], r["end"]]).distance(p) <= r["thickness"] / 2 + tol:
            return True
    return False


def checks(storeys, roof):
    """Plain design-guideline checks. These are common rules of thumb, not a building code."""
    report = {"storeys": [], "warnings": [], "failures": [], "stairs": [], "doors": [], "roof": None}
    for si, st in enumerate(storeys):
        upper = storeys[si + 1] if si + 1 < len(storeys) else None
        above = upper["slab"]["thickness"] if upper and upper["slab"] else 0
        ceiling = st["height"] - above
        gross = Polygon(st["slab"]["outline"]).area / 1e6 if st["slab"] else None
        voids = openings_above(st, upper, storeys) if upper else []
        rooms = []
        for r in st["rooms"]:
            poly = Polygon(r["outline"])
            edge = poly.exterior.buffer(400)                # openings within 400 mm of the room edge
            win_area, has_door = 0.0, False
            for o in st["windows"]:
                wall = next(w for w in st["walls"] if w["id"] == o["wall"])
                if edge.contains(Point(opening_centre(wall, o["offset"]))):
                    win_area += o["width"] * o["height"] / 1e6
            for o in st["doors"]:
                wall = next(w for w in st["walls"] if w["id"] == o["wall"])
                if edge.contains(Point(opening_centre(wall, o["offset"]))):
                    has_door = True
            area = poly.area / 1e6
            rooms.append({"name": r["name"], "area_m2": area, "window_m2": win_area,
                          "daylight_pct": 100 * win_area / area if area else 0, "has_door": has_door})
            if area and win_area / area < 0.10:
                report["warnings"].append(f"{st['name']} / {r['name']}: windows are {100 * win_area / area:.1f}% of "
                                          f"the floor area (common guideline: at least 10% for daylight).")
            if not has_door and not any(Polygon(r["outline"]).intersects(s["plan"]) for s in st["stairs"]):
                report["warnings"].append(f"{st['name']} / {r['name']}: no door found on its edge.")

        # doors: sizes, swing direction, what they hit
        swings = []
        my_voids = []
        if si > 0:                                         # holes in THIS floor, over the storey below
            my_voids = openings_above(storeys[si - 1], st, storeys)
        for d in st["doors"]:
            sw = door_swing(st, d)
            swings.append((d, sw))
            report["doors"].append({"storey": st["name"], "wall": d["wall"], "into": d["into"],
                                    "from": d["from"], "hinge": d["hinge"]})
            label = f"{st['name']}: door between {d['from']} and {d['into']}"
            if d["width"] < 800:
                report["warnings"].append(f"{label} is {d['width']:.0f} mm wide "
                                          f"(800-900 mm is the usual minimum for wheelchair access).")
            if d["height"] < 2000:
                report["warnings"].append(f"{label} is only {d['height']:.0f} mm high.")
            if d["into"] == "outside":
                report["warnings"].append(f"{label} opens outward; house doors normally open inward "
                                          f"(security, rain, and it does not block the path outside).")
            elif _is_circulation(d["into"]) and not _is_circulation(d["from"]) and d["from"] != "outside":
                report["warnings"].append(f"{label} swings into the {d['into']}; doors usually open into "
                                          f"rooms so they do not block the way through.")
            for v in my_voids:
                if sw["area"].intersection(v).area > 5_000:
                    report["failures"].append(f"{label} swings out over the stairwell - someone opening it "
                                              f"could step into the drop. Change opens_into or move the door.")
            for s in st["stairs"]:
                if sw["area"].intersection(s["plan"]).area > 5_000:
                    report["warnings"].append(f"{label} swings into the stairs.")
        for i in range(len(swings)):
            for j in range(i + 1, len(swings)):
                if swings[i][1]["area"].intersection(swings[j][1]["area"]).area > 10_000:
                    a, b = swings[i][0], swings[j][0]
                    report["warnings"].append(f"{st['name']}: the door into {a['into']} and the door into "
                                              f"{b['into']} hit each other when opened.")

        # stairs: step sizes, headroom, arrival, guarding
        for k, s in enumerate(st["stairs"]):
            label = f"{st['name']} stair {k + 1}"
            info = {"storey": st["name"], "risers": s["risers"], "rise_mm": s["rise"], "going_mm": s["going"],
                    "width_mm": s["width"], "run_mm": s["run"], "pitch_deg": s["pitch_deg"], "headroom_ok": True}
            if s["going"] < 220:
                report["failures"].append(f"{label}: treads are only {s['going']:.0f} mm deep (too steep; "
                                          f"220 mm is a common minimum, 250-280 mm is comfortable). Make the run longer.")
            elif s["going"] < 250:
                report["warnings"].append(f"{label}: treads are {s['going']:.0f} mm deep (250-280 mm is more comfortable).")
            two_r_g = 2 * s["rise"] + s["going"]
            if not 550 <= two_r_g <= 700:
                report["warnings"].append(f"{label}: step proportion 2 x rise + going = {two_r_g:.0f} mm "
                                          f"(comfortable stairs are 550-700 mm).")
            if s["width"] < 800:
                report["failures"].append(f"{label} is only {s['width']:.0f} mm wide (800-900 mm is a usual minimum).")
            if not footprint(st, storeys).buffer(1).contains(s["plan"]):
                report["failures"].append(f"{label} sticks outside the building.")
            slab_under = upper["elevation"] - (upper["slab"]["thickness"] if upper["slab"] else 0)
            void = unary_union(voids) if voids else Polygon()
            for i, tread in enumerate(s["treads"]):
                z = st["elevation"] + tread["height"]
                if slab_under - z < HEADROOM:
                    open_part = tread["plan"].intersection(void).area / tread["plan"].area
                    if open_part < 0.98:
                        info["headroom_ok"] = False
                        clear = slab_under - z
                        report["failures"].append(
                            f"{label}: headroom at step {i + 1} is only {max(clear, 0):.0f} mm - you would hit your "
                            f"head on the {upper['name'].lower()} floor. Make the hole in the upper slab bigger "
                            f"over the stairs (it must cover the stair where headroom is under {HEADROOM} mm).")
                        break
            end = Point(s["end"])
            if voids and min(v.exterior.distance(end) for v in voids) > 150:
                report["warnings"].append(f"{label}: the top of the stair does not meet the edge of the "
                                          f"floor opening above (check the stair end lines up with the hole).")
            report["stairs"].append(info)

        # guarding around holes in THIS floor (stairwells from the storey below)
        if si > 0 and my_voids:
            arrivals = [Point(s["end"]) for s in storeys[si - 1]["stairs"]]
            widths = [s["width"] for s in storeys[si - 1]["stairs"]]
            for v in my_voids:
                ring = v.exterior
                unguarded = 0.0
                steps = max(int(ring.length / 50), 1)
                for k in range(steps):
                    p = ring.interpolate(k * ring.length / steps)
                    if any(p.distance(a) <= w / 2 + 150 for a, w in zip(arrivals, widths)):
                        continue                               # where you step off the stair
                    if not _guarded((p.x, p.y), st):
                        unguarded += ring.length / steps
                if unguarded > 100:
                    report["failures"].append(
                        f"{st['name']}: {unguarded / 1000:.1f} m of the stairwell edge has no railing or wall - "
                        f"a fall hazard. Add railings (about 900-1100 mm high) along the open edges.")
            for r in st["railings"]:
                if r["height"] < 900:
                    report["warnings"].append(f"{st['name']}: railing is {r['height']:.0f} mm high (900-1100 mm is usual).")

        if ceiling < 2400:
            report["warnings"].append(f"{st['name']}: ceiling height {ceiling:.0f} mm (usual minimum about 2400 mm).")
        report["storeys"].append({"name": st["name"], "elevation": st["elevation"], "ceiling_mm": ceiling,
                                  "gross_m2": gross, "rooms": rooms, "walls": len(st["walls"]),
                                  "doors": len(st["doors"]), "windows": len(st["windows"]),
                                  "stairs": len(st["stairs"]), "railings": len(st["railings"]),
                                  "wall_length_m": sum(w["length"] for w in st["walls"]) / 1000})
    if roof:
        info = {"type": roof["type"], "eaves_mm": roof["elevation"]}
        if roof["type"] != "flat":
            t = math.tan(math.radians(roof["pitch_deg"]))
            span = (roof["y1"] - roof["y0"]) if roof["ridge"] == "x" else (roof["x1"] - roof["x0"])
            if roof["type"] == "hip":
                span = min(roof["y1"] - roof["y0"], roof["x1"] - roof["x0"])
            info.update(pitch_deg=roof["pitch_deg"], overhang_mm=roof["overhang"],
                        ridge_mm=roof["elevation"] + roof["seat_lift"] + span / 2 * t)
            if roof["pitch_deg"] < 10:
                report["warnings"].append(f"Roof pitch {roof['pitch_deg']:g} degrees is low; corrugated iron sheet "
                                          f"makers usually ask for about 10 degrees or more and clay tiles need "
                                          f"more (check your roofing product).")
        report["roof"] = info
    return report


# ---------- IFC for ArchiCAD ----------

def write_ifc(storeys, roof, path, project_name, parts=None):
    import numpy as np
    import ifcopenshell
    import ifcopenshell.api.aggregate
    import ifcopenshell.api.context
    import ifcopenshell.api.feature
    import ifcopenshell.api.geometry
    import ifcopenshell.api.project
    import ifcopenshell.api.root
    import ifcopenshell.api.spatial
    import ifcopenshell.api.unit

    api = ifcopenshell.api
    f = api.project.create_file(version="IFC4")
    project = api.root.create_entity(f, ifc_class="IfcProject", name=project_name)
    units = [api.unit.add_si_unit(f, unit_type="LENGTHUNIT", prefix="MILLI"),
             api.unit.add_si_unit(f, unit_type="AREAUNIT"),
             api.unit.add_si_unit(f, unit_type="VOLUMEUNIT")]
    api.unit.assign_unit(f, units=units)
    model_ctx = api.context.add_context(f, context_type="Model")
    body = api.context.add_context(f, context_type="Model", context_identifier="Body",
                                   target_view="MODEL_VIEW", parent=model_ctx)
    site = api.root.create_entity(f, ifc_class="IfcSite", name="Site")
    building = api.root.create_entity(f, ifc_class="IfcBuilding", name=project_name)
    api.aggregate.assign_object(f, products=[site], relating_object=project)
    api.aggregate.assign_object(f, products=[building], relating_object=site)

    m = 0.001  # the wall/slab geometry helpers and placements take SI metres

    def place(product, x, y, z, angle=0.0):
        mat = np.eye(4)
        c, s = math.cos(angle), math.sin(angle)
        mat[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        mat[:3, 3] = [x * m, y * m, z * m]
        api.geometry.edit_object_placement(f, product=product, matrix=mat, is_si=True)

    def mesh(product, solid):
        """Exact geometry for shapes the helpers cannot make (stairs, sloped roofs).
        The mesh helper takes SI metres like the wall helper (checked by reading back)."""
        verts, tris = solid.tessellate(0.5, 0.2)
        rep = api.geometry.add_mesh_representation(
            f, context=body, vertices=[[(v.x * m, v.y * m, v.z * m) for v in verts]],
            faces=[[list(t) for t in tris]])
        place(product, 0, 0, 0)
        api.geometry.assign_representation(f, product=product, representation=rep)

    counts = {"IfcWall": 0, "IfcDoor": 0, "IfcWindow": 0, "IfcSlab": 0, "IfcSpace": 0,
              "IfcOpeningElement": 0, "IfcStair": 0, "IfcRailing": 0, "IfcRoof": 0}
    storey_entity = {}
    for st in storeys:
        storey = api.root.create_entity(f, ifc_class="IfcBuildingStorey", name=st["name"])
        storey.Elevation = st["elevation"]
        api.aggregate.assign_object(f, products=[storey], relating_object=building)
        place(storey, 0, 0, st["elevation"])
        storey_entity[st["name"]] = storey

        for w in st["walls"]:
            ext = w["thickness"] / 2
            wall = api.root.create_entity(f, ifc_class="IfcWall", name=f"Wall {w['id']}")
            api.spatial.assign_container(f, products=[wall], relating_structure=storey)
            x0, y0, ux, uy = _wall_frame(w)
            place(wall, x0 - ux * ext, y0 - uy * ext, st["elevation"], w["angle"])
            rep = api.geometry.add_wall_representation(f, context=body, length=(w["length"] + 2 * ext) * m,
                                                       height=w["height"] * m, thickness=w["thickness"] * m,
                                                       offset=-w["thickness"] / 2 * m)
            api.geometry.assign_representation(f, product=wall, representation=rep)
            counts["IfcWall"] += 1

            for kind, items in (("IfcDoor", st["doors"]), ("IfcWindow", st["windows"])):
                for o in items:
                    if o["wall"] != w["id"]:
                        continue
                    sx = x0 + ux * (o["offset"] - o["width"] / 2)
                    sy = y0 + uy * (o["offset"] - o["width"] / 2)
                    z = st["elevation"] + o["sill"]
                    opening = api.root.create_entity(f, ifc_class="IfcOpeningElement")
                    place(opening, sx, sy, z, w["angle"])
                    orep = api.geometry.add_wall_representation(
                        f, context=body, length=o["width"] * m, height=o["height"] * m,
                        thickness=(w["thickness"] + 20) * m, offset=-(w["thickness"] + 20) / 2 * m)
                    api.geometry.assign_representation(f, product=opening, representation=orep)
                    api.feature.add_feature(f, feature=opening, element=wall)
                    fill = api.root.create_entity(f, ifc_class=kind, name=o.get("name") or kind[3:])
                    fill.OverallWidth, fill.OverallHeight = o["width"], o["height"]
                    api.spatial.assign_container(f, products=[fill], relating_structure=storey)
                    # Doors: local +y points the way the door opens. Opening to the wall's
                    # right means placing it from the far jamb, turned round.
                    if kind == "IfcDoor" and o.get("side", 1) == -1:
                        place(fill, sx + ux * o["width"], sy + uy * o["width"], z, w["angle"] + math.pi)
                        hinge_at_origin = o["hinge"] == "end"
                    else:
                        place(fill, sx, sy, z, w["angle"])
                        hinge_at_origin = o.get("hinge", "start") == "start"
                    # Unlike the wall/slab helpers (SI metres), the door/window helpers take
                    # sizes in the file's own units, here mm. Checked by reading the geometry back.
                    if kind == "IfcDoor":
                        frep = api.geometry.add_door_representation(
                            f, context=body, overall_height=o["height"], overall_width=o["width"],
                            operation_type="SINGLE_SWING_LEFT" if hinge_at_origin else "SINGLE_SWING_RIGHT")
                    else:
                        frep = api.geometry.add_window_representation(f, context=body, overall_height=o["height"],
                                                                      overall_width=o["width"])
                    if frep is not None:
                        api.geometry.assign_representation(f, product=fill, representation=frep)
                    api.feature.add_filling(f, opening=opening, element=fill)
                    counts[kind] += 1
                    counts["IfcOpeningElement"] += 1

        if st["slab"]:
            s = st["slab"]
            slab = api.root.create_entity(f, ifc_class="IfcSlab", predefined_type="FLOOR", name=f"{st['name']} floor")
            api.spatial.assign_container(f, products=[slab], relating_structure=storey)
            place(slab, 0, 0, st["elevation"] - s["thickness"])
            rep = api.geometry.add_slab_representation(f, context=body, depth=s["thickness"] * m,
                                                       polyline=[(x * m, y * m) for x, y in s["outline"]])
            api.geometry.assign_representation(f, product=slab, representation=rep)
            counts["IfcSlab"] += 1

        for k, s in enumerate(st["stairs"]):
            stair = api.root.create_entity(f, ifc_class="IfcStair", predefined_type="STRAIGHT_RUN_STAIR",
                                           name=f"Stair {k + 1}")
            api.spatial.assign_container(f, products=[stair], relating_structure=storey)
            mesh(stair, _stair_solid(s, st["elevation"]))
            counts["IfcStair"] += 1

        for r in st["railings"]:
            rail = api.root.create_entity(f, ifc_class="IfcRailing", predefined_type="GUARDRAIL", name="Railing")
            api.spatial.assign_container(f, products=[rail], relating_structure=storey)
            place(rail, r["start"][0], r["start"][1], st["elevation"], r["angle"])
            rep = api.geometry.add_wall_representation(f, context=body, length=r["length"] * m,
                                                       height=r["height"] * m, thickness=r["thickness"] * m,
                                                       offset=-r["thickness"] / 2 * m)
            api.geometry.assign_representation(f, product=rail, representation=rep)
            counts["IfcRailing"] += 1

        above = st["height"]
        for r in st["rooms"]:
            space = api.root.create_entity(f, ifc_class="IfcSpace", name=r["name"])
            space.LongName = r["name"]
            api.aggregate.assign_object(f, products=[space], relating_object=storey)
            place(space, 0, 0, st["elevation"])
            rep = api.geometry.add_slab_representation(f, context=body, depth=above * m,
                                                       polyline=[(x * m, y * m) for x, y in r["outline"]])
            api.geometry.assign_representation(f, product=space, representation=rep)
            counts["IfcSpace"] += 1

    if roof:
        top = storey_entity[storeys[-1]["name"]]
        if roof["type"] == "flat":
            slab = api.root.create_entity(f, ifc_class="IfcSlab", predefined_type="ROOF", name="Roof")
            api.spatial.assign_container(f, products=[slab], relating_structure=top)
            place(slab, 0, 0, roof["elevation"])
            rep = api.geometry.add_slab_representation(f, context=body, depth=roof["thickness"] * m,
                                                       polyline=[(x * m, y * m) for x, y in roof["outline"]])
            api.geometry.assign_representation(f, product=slab, representation=rep)
            counts["IfcSlab"] += 1
        else:
            shell, gables = roof_solids(roof, storeys[-1])
            ifc_roof = api.root.create_entity(f, ifc_class="IfcRoof",
                                              predefined_type="GABLE_ROOF" if roof["type"] == "gable" else "HIP_ROOF",
                                              name=f"{roof['type'].title()} roof")
            api.spatial.assign_container(f, products=[ifc_roof], relating_structure=top)
            mesh(ifc_roof, shell)
            counts["IfcRoof"] += 1
            for g in gables:
                wall = api.root.create_entity(f, ifc_class="IfcWall", name="Gable end")
                api.spatial.assign_container(f, products=[wall], relating_structure=top)
                mesh(wall, g)
                counts["IfcWall"] += 1

    f.write(str(path))
    return counts


# ---------- DXF floor plans for AutoCAD ----------

def write_plans(storeys, parts, dxf_dir, base_name, roof=None):
    """One DXF floor plan per storey, cut at PLAN_CUT above the floor. Returns file paths."""
    import ezdxf
    from drawing import _add, _edge_entities

    paths = []
    for si, st in enumerate(storeys):
        key = f"{st['name']} walls"
        if key not in parts:
            continue
        doc = ezdxf.new("R2010", setup=True)
        doc.units = ezdxf.units.MM
        for layer, colour in (("WALLS", 7), ("DOORS", 4), ("WINDOWS", 5), ("STAIRS", 6), ("RAILINGS", 1),
                              ("VOID", 8), ("ROOF", 8), ("TEXT", 2), ("DIMENSIONS", 3)):
            doc.layers.add(layer, color=colour)
        doc.layers.get("VOID").dxf.linetype = "DASHED"
        doc.layers.get("ROOF").dxf.linetype = "DASHED"
        msp = doc.modelspace()

        cut = cq.Workplane("XY").add(parts[key]).section(st["elevation"] + PLAN_CUT)
        for e in cut.edges().vals():
            _add(msp, _edge_entities(e), 0, 0, "WALLS")

        for d in st["doors"]:                    # leaf + 90 degree swing, the way it really opens
            sw = door_swing(st, d)
            hx, hy = sw["hinge"]
            ox, oy = sw["open"]
            msp.add_line((hx, hy), (hx + ox * d["width"], hy + oy * d["width"]), dxfattribs={"layer": "DOORS"})
            a_closed = math.degrees(math.atan2(sw["closed"][1], sw["closed"][0]))
            a_open = math.degrees(math.atan2(oy, ox))
            cross = sw["closed"][0] * oy - sw["closed"][1] * ox      # >0: open is anticlockwise of closed
            start, end = (a_closed, a_open) if cross > 0 else (a_open, a_closed)
            msp.add_arc((hx, hy), d["width"], start, end, dxfattribs={"layer": "DOORS"})

        for o in st["windows"]:                  # three parallel lines across the opening
            w = next(x for x in st["walls"] if x["id"] == o["wall"])
            x0, y0, ux, uy = _wall_frame(w)
            nx, ny = -uy, ux
            a = o["offset"] - o["width"] / 2
            for k in (-0.5, 0, 0.5):
                off = k * w["thickness"]
                p = (x0 + ux * a + nx * off, y0 + uy * a + ny * off)
                q = (x0 + ux * (a + o["width"]) + nx * off, y0 + uy * (a + o["width"]) + ny * off)
                msp.add_line(p, q, dxfattribs={"layer": "WINDOWS"})

        for s in st["stairs"]:                   # outline, tread lines and an UP arrow
            msp.add_lwpolyline(list(s["plan"].exterior.coords), close=True, dxfattribs={"layer": "STAIRS"})
            for tr in s["treads"]:
                c = list(tr["plan"].exterior.coords)
                msp.add_line(c[1], c[2], dxfattribs={"layer": "STAIRS"})
            (sx, sy), (ex, ey) = s["start"], s["end"]
            ux, uy = math.cos(s["angle"]), math.sin(s["angle"])
            msp.add_line((sx + ux * 150, sy + uy * 150), (ex - ux * 150, ey - uy * 150), dxfattribs={"layer": "STAIRS"})
            for side in (1, -1):
                msp.add_line((ex - ux * 150, ey - uy * 150),
                             (ex - ux * 400 - uy * 120 * side, ey - uy * 400 + ux * 120 * side),
                             dxfattribs={"layer": "STAIRS"})
            side = s["width"] / 2 + 120                    # label beside the flight, not on the treads
            msp.add_text(f"UP {s['risers']}R", height=150, dxfattribs={"layer": "TEXT"}).set_placement(
                (sx + ux * 150 + uy * side, sy + uy * 150 - ux * side), align=ezdxf.enums.TextEntityAlignment.MIDDLE_LEFT)

        my_voids = openings_above(storeys[si - 1], st, storeys) if si > 0 else []
        if si > 0:                               # holes in this floor, crossed through
            for v in my_voids:
                ring = list(v.exterior.coords)
                msp.add_lwpolyline(ring, close=True, dxfattribs={"layer": "VOID"})
                minx, miny, maxx, maxy = v.bounds
                msp.add_line((minx, miny), (maxx, maxy), dxfattribs={"layer": "VOID"})
                msp.add_line((minx, maxy), (maxx, miny), dxfattribs={"layer": "VOID"})

        for r in st["railings"]:
            x0, y0 = r["start"]
            ux, uy = math.cos(r["angle"]), math.sin(r["angle"])
            for off in (-r["thickness"] / 2, r["thickness"] / 2):
                msp.add_line((x0 - uy * off, y0 + ux * off),
                             (x0 + ux * r["length"] - uy * off, y0 + uy * r["length"] + ux * off),
                             dxfattribs={"layer": "RAILINGS"})

        if roof and si == len(storeys) - 1 and roof["type"] != "flat":
            o = roof["overhang"]
            msp.add_lwpolyline([(roof["x0"] - o, roof["y0"] - o), (roof["x1"] + o, roof["y0"] - o),
                                (roof["x1"] + o, roof["y1"] + o), (roof["x0"] - o, roof["y1"] + o)],
                               close=True, dxfattribs={"layer": "ROOF"})

        clutter = unary_union([s["plan"] for s in st["stairs"]] + my_voids) if (st["stairs"] or my_voids) else None
        for r in st["rooms"]:
            poly = Polygon(r["outline"])
            free = poly.difference(clutter.buffer(150)) if clutter is not None else poly
            if free.is_empty or free.area < 0.5e6:
                free = poly
            if free.geom_type == "MultiPolygon":                # label the biggest clear part
                free = max(free.geoms, key=lambda g: g.area)
            c = free.representative_point()
            h = 180
            msp.add_text(r["name"], height=h, dxfattribs={"layer": "TEXT"}).set_placement(
                (c.x, c.y + h * 0.7), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
            msp.add_text(f"{poly.area / 1e6:.1f} m²", height=h * 0.8, dxfattribs={"layer": "TEXT"}).set_placement(
                (c.x, c.y - h * 0.7), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)

        bb = cut.val().BoundingBox() if cut.vals() else None
        if bb:
            style = doc.dimstyles.get("EZDXF").dxf
            style.dimlfac, style.dimtxt, style.dimasz, style.dimdec, style.dimzin = 1, 200, 160, 0, 8
            off = 900 + (roof["overhang"] if roof and roof["type"] != "flat" and si == len(storeys) - 1 else 0)
            msp.add_linear_dim(base=(bb.xmin, bb.ymin - off), p1=(bb.xmin, bb.ymin), p2=(bb.xmax, bb.ymin),
                               dimstyle="EZDXF", dxfattribs={"layer": "DIMENSIONS"}).render()
            msp.add_linear_dim(base=(bb.xmin - off, bb.ymin), p1=(bb.xmin, bb.ymin), p2=(bb.xmin, bb.ymax), angle=90,
                               dimstyle="EZDXF", dxfattribs={"layer": "DIMENSIONS"}).render()
            msp.add_text(f"{st['name'].upper()} PLAN   Units: mm   Cut at {PLAN_CUT} mm above floor",
                         height=250, dxfattribs={"layer": "TEXT"}).set_placement((bb.xmin, bb.ymin - off - 1100))
        safe = "".join(ch if ch.isalnum() else "_" for ch in st["name"]).strip("_").lower()
        path = dxf_dir / f"{base_name}_plan_{safe}.dxf"
        doc.saveas(path)
        paths.append(path)
    return paths
