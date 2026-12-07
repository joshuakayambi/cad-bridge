"""Make a workshop drawing (DXF + preview PNG) from a built part's STEP file.

Usage: python drawing_worker.py <step_path> <dxf_path> <png_path> <title> <options_json>
Prints a single JSON line with the outcome.
"""
import json
import sys
import traceback

import cadquery as cq

from drawing import make_drawing, preview_png


def main():
    step, dxf, png, title, opts = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
    try:
        shape = cq.importers.importStep(step).val()
        info = make_drawing(shape, dxf, title, projection=opts.get("projection", "first"),
                            hidden_lines=opts.get("hidden_lines", True), material=opts.get("material"))
        preview_png(dxf, png)
        print(json.dumps({"ok": True, **info}))
    except Exception:
        print(json.dumps({"ok": False, "error": traceback.format_exc(limit=3)}))


if __name__ == "__main__":
    main()
