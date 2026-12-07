"""Build a building spec: 3D model + checks + IFC + DXF floor plans + pictures.

Usage: python building_worker.py <spec_json_path> <out_dir> <name>
Prints a single JSON line with the outcome.
"""
import json
import sys
import traceback
from pathlib import Path

import cadquery as cq
from PIL import Image

import building
from drawing import preview_png
from render import render


def main():
    spec_path, out_dir, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        storeys, roof = building.normalise(spec)
    except (building.BuildingError, KeyError, TypeError, ValueError) as err:
        print(json.dumps({"ok": False, "error": f"{type(err).__name__}: {err}" if not isinstance(err, building.BuildingError) else str(err)}))
        return
    try:
        parts = building.model(storeys, roof)
        report = building.checks(storeys, roof)
        ifc = out_dir / f"{name}.ifc"
        counts = building.write_ifc(storeys, roof, ifc, name.replace("_", " ").title())
        plans = building.write_plans(storeys, parts, out_dir, name, roof)

        # Pictures: with the roof (outside look) and without it (rooms show), plus STEP/STL
        everything = cq.Compound.makeCompound(list(parts.values()))
        cq.exporters.export(cq.Workplane().add(everything), str(out_dir / f"{name}.step"))
        cq.exporters.export(cq.Workplane().add(everything), str(out_dir / f"{name}.stl"))
        no_roof = [s for k, s in parts.items() if k not in ("roof", "gable ends")] or list(parts.values())
        model_png = out_dir / f"{name}.png"
        render(cq.Compound.makeCompound(no_roof), model_png)
        roof_png = None
        if roof:
            roof_png = out_dir / f"{name}_roof.png"
            render(everything, roof_png)

        previews = []
        for p in plans:
            png = p.with_suffix(".png")
            preview_png(str(p), str(png))
            previews.append(Image.open(png).convert("RGB"))
        plans_png = None
        if previews:
            w, h = previews[0].size
            sheet = Image.new("RGB", (w * len(previews), h), "white")
            for i, im in enumerate(previews):
                sheet.paste(im, (i * w, 0))
            plans_png = out_dir / f"{name}_plans.png"
            sheet.save(plans_png)

        print(json.dumps({"ok": True, "checks": report, "ifc": str(ifc), "ifc_counts": counts,
                          "plans": [str(p) for p in plans], "plans_png": str(plans_png) if plans_png else None,
                          "model_png": str(model_png), "roof_png": str(roof_png) if roof_png else None,
                          "step": str(out_dir / f"{name}.step")}))
    except Exception:
        print(json.dumps({"ok": False, "error": traceback.format_exc(limit=3)}))


if __name__ == "__main__":
    main()
