"""Runs one CadQuery script in its own process, exports and checks the result.

Usage: python build_worker.py <script.py> <out_dir> <name> [load_json] [strength_json] [motion_json] [drone_json]
Prints a single JSON line with the outcome.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import cadquery as cq
from PIL import Image

import drone
from checks import MATERIALS, run_all
from motion import MotionError, simulate
from render import HIT_COLOUR, PART_COLOUR, STATIC_COLOUR, render, render_scene
from strength import StrengthError, analyse
from topopt import cq_to_manifold, stl_to_cq

STRIP_FRAMES = 6


def _as_shape(obj):
    """A Workplane can hold several objects; .val() would silently keep only the first."""
    if isinstance(obj, cq.Workplane):
        shapes = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        if not shapes:
            raise ValueError("The result contains no solid geometry.")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    return obj


def _named_solids(result):
    """A dict of named parts keeps the names; otherwise number the solids."""
    if isinstance(result, dict):
        named = []
        for name, part in result.items():
            for k, solid in enumerate(_as_shape(part).Solids()):
                named.append((name if k == 0 else f"{name} #{k + 1}", solid))
        return named
    return [(f"piece {i + 1}", s) for i, s in enumerate(_as_shape(result).Solids())]


def _motion_pictures(report, frames, out_dir, name):
    """Animated GIF of the whole motion plus a 3x2 strip of key frames."""
    boxes = [s.BoundingBox() for f in frames for s in f["posed"].values()]
    lo = [min(getattr(b, a + "min") for b in boxes) for a in "xyz"]
    hi = [max(getattr(b, a + "max") for b in boxes) for a in "xyz"]
    centre = tuple((l + h) / 2 for l, h in zip(lo, hi))
    radius = sum((h - l) ** 2 for l, h in zip(lo, hi)) ** 0.5 / 2
    moving = set(report["moving"])

    images = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(frames):
            items = [(s, HIT_COLOUR if n in f["hit"] else PART_COLOUR if n in moving else STATIC_COLOUR)
                     for n, s in f["posed"].items()]
            joint_text = ", ".join(f"{v:g} {u}" for v, u in zip(f["values"], report["units"]))
            status = "  COLLISION" if f["hit"] else ""
            png = Path(tmp) / f"f{k:03d}.png"
            render_scene(items, png, (centre, radius), caption=f"{joint_text}{status}")
            images.append(Image.open(png).convert("RGB"))

    gif = out_dir / f"{name}_motion.gif"
    if report.get("loop") == "repeat":
        loop = images[:-1]                                # last frame = first frame, so skip it
    else:
        loop = images + images[-2:0:-1]                   # play forwards then back
    loop[0].save(gif, save_all=True, append_images=loop[1:], duration=report.get("frame_ms", 90), loop=0)

    n = len(images)
    picks = sorted({round(i * (n - 1) / (STRIP_FRAMES - 1)) for i in range(STRIP_FRAMES)})
    for c in report["collisions"]:                         # always show the first hit
        if c["frame"] not in picks:
            picks[min(range(len(picks)), key=lambda i: abs(picks[i] - c["frame"]))] = c["frame"]
    picks = sorted(set(picks))[:STRIP_FRAMES]
    w, h = images[0].size
    strip = Image.new("RGB", (w * 3, h * ((len(picks) + 2) // 3)), "white")
    for i, k in enumerate(picks):
        strip.paste(images[k], ((i % 3) * w, (i // 3) * h))
    strip_png = out_dir / f"{name}_motion.png"
    strip.save(strip_png)
    return gif, strip_png


def _drone_checks(spec, named):
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    material = spec.get("frame_material", "Carbon fibre plate")
    if material not in MATERIALS:
        raise drone.DroneError(f"Unknown frame material '{material}'. Use one of {list(MATERIALS)}.")
    frame_names = spec.get("frame_parts") or [n for n, _ in named]
    # a part made of several solids is named "legs", "legs #2", ... - count every piece
    frame = [(n, s) for n, s in named if n in frame_names or n.split(" #")[0] in frame_names]
    frame_g = sum(s.Volume() for _, s in frame) * MATERIALS[material] / 1000
    report = drone.analyse(spec, frame_g)
    report["frame_material"] = material

    centres = spec.get("prop_centres")
    if centres:
        discs, radius = drone.prop_discs(spec)
        gaps = []
        for i in range(len(centres)):
            for j in range(i + 1, len(centres)):
                d = sum((a - b) ** 2 for a, b in zip(centres[i][:2], centres[j][:2])) ** 0.5
                gaps.append({"a": f"prop {i + 1}", "b": f"prop {j + 1}", "gap_mm": d - 2 * radius})
        # the disc IS the spinning prop, so prop models inside it are not obstacles
        prop_names = spec.get("prop_parts")
        if prop_names is None:
            prop_names = [n for n, _ in named if n.split(" #")[0].lower().startswith("prop")]
        skipped = sorted({n.split(" #")[0] for n, _ in named
                          if n in prop_names or n.split(" #")[0] in prop_names})
        # Meshes (manifold3d) make these tests seconds instead of minutes on organic parts
        # with tens of thousands of faces; exact CAD geometry is the fallback.
        meshes = {}
        for fn, part in named:
            try:
                meshes[fn] = cq_to_manifold(part)
            except Exception:
                meshes[fn] = None
        hits, near = [], []
        for pn, disc in discs.items():
            disc_mesh = cq_to_manifold(disc)
            for fn, part in named:
                if fn.split(" #")[0] in skipped:
                    continue
                mesh = meshes[fn]
                if mesh is not None:
                    vol = (disc_mesh ^ mesh).volume()
                else:
                    try:
                        vol = disc.intersect(part).Volume()
                    except Exception:
                        vol = 0.0
                if vol > 0.01:
                    hits.append({"prop": pn, "part": fn, "volume_mm3": vol})
                    continue
                if mesh is not None:
                    gap = disc_mesh.min_gap(mesh, 1000.0)
                else:
                    dist = BRepExtrema_DistShapeShape(disc.wrapped, part.wrapped)
                    gap = dist.Value() if dist.IsDone() else 0.0
                if gap > 0.01:                                     # touching = its own motor mount
                    near.append({"prop": pn, "part": fn, "mm": gap})
        report["clearance"] = {
            "prop_diameter_mm": 2 * radius,
            "tip_gaps": sorted(gaps, key=lambda g: g["gap_mm"])[:2],
            "hits": hits,
            "closest_frame": sorted(near, key=lambda n: n["mm"])[:2],
            "skipped_props": skipped,
        }
    return report


def main():
    script, out_dir, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    load = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
    strength_spec = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    motion_spec = json.loads(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else None
    drone_spec = json.loads(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None
    scope = {"cq": cq, "import_stl": stl_to_cq, "__name__": "__cad_part__"}
    try:
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), scope)
    except Exception:
        print(json.dumps({"ok": False, "stage": "running the design code",
                          "error": traceback.format_exc(limit=3)}))
        return

    result = scope.get("result")
    if result is None:
        print(json.dumps({"ok": False, "stage": "reading the result",
                          "error": "The code must assign the finished part to a variable named `result`."}))
        return

    try:
        named = _named_solids(result)
        if not named:
            raise ValueError("The result contains no solid geometry.")
        shape = named[0][1] if len(named) == 1 else cq.Compound.makeCompound([s for _, s in named])
        if not shape.isValid():
            print(json.dumps({"ok": False, "stage": "checking the geometry",
                              "error": "The CAD engine says this shape is invalid (broken or self-intersecting geometry)."}))
            return

        ignore = {frozenset(p) for p in (motion_spec or {}).get("ignore_pairs", [])}
        checks = run_all(shape, named, load)
        checks["overlaps"] = [o for o in checks["overlaps"] if frozenset((o["a"], o["b"])) not in ignore]

        stl = out_dir / f"{name}.stl"
        step = out_dir / f"{name}.step"
        png = out_dir / f"{name}.png"
        cq.exporters.export(cq.Workplane().add(shape), str(stl))
        cq.exporters.export(cq.Workplane().add(shape), str(step))
        render(shape, png, markers=[p for _, p in checks["walls"]["thin_points"]])

        if strength_spec:
            try:
                result_s, colour_fn = analyse(shape, strength_spec, checks["walls"].get("typical_mm"))
                stress_png = out_dir / f"{name}_stress.png"
                render(shape, stress_png, colour_fn=colour_fn, colour_max=result_s["strength_mpa"],
                       caption=f"Stress in {result_s['material']}: blue = relaxed, red = breaking point")
                result_s["png"] = str(stress_png)
                checks["strength"] = result_s
            except StrengthError as err:
                checks["strength"] = {"error": str(err)}
            except Exception as err:            # never lose the finished part over an optional check
                checks["strength"] = {"error": f"internal error ({type(err).__name__}: {err})"}

        if motion_spec:
            try:
                if not isinstance(result, dict):
                    raise MotionError("Motion needs named parts: set result = {'body': body, 'arm': arm}.")
                parts = {n: _as_shape(p) for n, p in result.items()}
                report, frames = simulate(parts, motion_spec)
                gif, strip_png = _motion_pictures(report, frames, out_dir, name)
                report.update(gif=str(gif), png=str(strip_png))
                checks["motion"] = report
            except MotionError as err:
                checks["motion"] = {"error": str(err)}
            except Exception as err:
                checks["motion"] = {"error": f"internal error ({type(err).__name__}: {err})"}

        if drone_spec:
            try:
                checks["drone"] = _drone_checks(drone_spec, named)
            except drone.DroneError as err:
                checks["drone"] = {"error": str(err)}
            except KeyError as err:
                checks["drone"] = {"error": f"missing setting {err} (needs motor, prop and battery)"}
            except Exception as err:
                checks["drone"] = {"error": f"internal error ({type(err).__name__}: {err})"}

        bb = shape.BoundingBox()
        print(json.dumps({
            "ok": True,
            "volume_mm3": shape.Volume(),
            "size_mm": [bb.xlen, bb.ylen, bb.zlen],
            "parts": [n for n, _ in named],
            "checks": checks,
            "files": {"stl": str(stl), "step": str(step), "png": str(png)},
        }))
    except Exception:
        print(json.dumps({"ok": False, "stage": "exporting and checking",
                          "error": traceback.format_exc(limit=3)}))


if __name__ == "__main__":
    main()
