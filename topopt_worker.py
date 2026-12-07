"""Runs one generative-design job in its own process (it can take many minutes).

Usage: python topopt_worker.py <script.py> <spec.json> <out_dir> <name>
The script assigns result = {"space": ..., "keep": ..., "avoid": ...} (keep/avoid optional).
Progress and the final outcome go to <out_dir>/status.json.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq

import topopt
from build_worker import _as_shape
from render import render


def main():
    script, spec_path, out_dir, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    status_path = out_dir / "status.json"
    t0 = time.time()

    def write(**fields):
        fields["seconds"] = round(time.time() - t0)
        fields["pid"] = os.getpid()                    # lets generate_status spot a crashed job
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fields))
        tmp.replace(status_path)

    write(state="starting")
    try:
        scope = {"cq": cq, "__name__": "__cad_part__"}
        exec(compile(script.read_text(encoding="utf-8"), str(script), "exec"), scope)
        parts = scope.get("result")
        if not isinstance(parts, dict) or "space" not in parts:
            raise topopt.TopOptError('The code must set result = {"space": ..., "keep": ..., "avoid": ...}.')
        space, keep, avoid = (_as_shape(parts[k]) if parts.get(k) is not None else None
                              for k in ("space", "keep", "avoid"))
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

        def progress(i, n, compliance, change):
            write(state="optimising", round=i, rounds=n, compliance=compliance, change=change)

        res = topopt.optimise(space, keep, avoid, spec, progress=progress)
        write(state="making the surface", round=len(res["history"]), rounds=spec.get("iterations", 60))
        shape = topopt.to_mesh(res, topopt.cq_to_manifold(keep) if keep is not None else None,
                               topopt.cq_to_manifold(avoid) if avoid is not None else None,
                               topopt.cq_to_manifold(space), avoid_shape=avoid)
        # (to_mesh already merged needlessly tiny triangles; tidy removes slivers OCC rejects)
        shape = topopt.tidy(shape)
        stl = out_dir / f"{name}.stl"
        topopt.save_stl(shape, stl)
        solid = topopt.stl_to_cq(stl)
        png = out_dir / f"{name}.png"
        render(solid, png, caption="Generative design")
        h = res["history"]
        write(state="done", stl=str(stl), png=str(png), volume_mm3=shape.volume(),
              pieces=len(shape.decompose()), triangles=shape.num_tri(), cubes=res["cubes"],
              cell_mm=res["cell_mm"], rounds_run=len(h), converged=h[-1]["change"] < 0.01,
              stiffness_gain=h[0]["compliance"] / h[-1]["compliance"],
              material=res["material"])
    except topopt.TopOptError as err:
        write(state="failed", error=str(err))
    except Exception:
        write(state="failed", error=traceback.format_exc(limit=4))


if __name__ == "__main__":
    main()
