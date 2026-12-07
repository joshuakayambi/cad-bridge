"""Step 3: the bridge. An MCP server that lets Claude build CAD parts."""
import json
import re
import subprocess
import sys
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer

import fusion
from limits import THIN_FAIL, THIN_WARN

ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"
WORKER = ROOT / "build_worker.py"
ND_WORKER = ROOT / "nd_worker.py"
BUILD_TIMEOUT = 600  # seconds; the strength simulation can take a minute or two

INSTRUCTIONS = """\
CAD Bridge builds real 3D parts from CadQuery (Python) code.

Talking to the person:
- Beginners: ask at most 2-3 plain-language questions (size, what it holds, how it attaches),
  suggest sensible defaults, and never show code unless asked.
- Experienced users who give exact specs: skip the questions and build.

Writing the code for build_part:
- Units are millimetres. `cq` is already imported.
- Put every important dimension in a named variable at the top (e.g. arm_length = 220),
  so the design is easy to change later.
- Assign the finished part to a variable named `result`.
- For an assembly, assign a dict of named parts instead, e.g.
  result = {"arm": arm, "battery": battery}. The overlap check then names what collides.
- If the part carries something (a phone, a motor), pass `load` so the tip-over check
  includes it.

Every build runs automatic checks (weight, tip-over, thin walls, overlaps). Thin spots
are red dots in the picture. When the part carries a load or force, also pass `strength`
to simulate whether it will break; ask beginners in plain words what it holds and how
it is mounted, then work out the regions and forces yourself. When parts move (hinges,
folding arms, sliders, lids), pass `motion` to check they never collide mid-movement.
For drone frames, pass `drone` (call drone_parts to see the component library). Then
run `strength` on an arm with the reported max thrust per motor as the load (pushing
up at the motor mount, arm fixed at the body) to check the arms will not snap.
For 4D/5D shapes (tesseract, penteract, ...), use build_nd_shape instead of build_part.
These are mathematical shapes shown as 3D shadows - explain that a real 5D object
cannot exist physically, but its shadow can be animated and printed as a sculpture.
For a workshop or machinist, run make_drawing after build_part. If the person uses
AutoCAD, check autocad_status, then autocad_open sends the drawing or 3D part to it.
For houses and buildings, use build_building (walls, doors, windows, rooms in mm). Ask
beginners about rooms, sizes and how many storeys, then lay out the walls yourself.
It exports IFC for ArchiCAD and DXF floor plans for AutoCAD; archicad_send builds it
live in a running ArchiCAD (check archicad_status first).
For organic, lightest-possible parts (generative design, like the bone-like drone frames
from Fusion), use generate_part: describe the design space, what must stay solid (keep)
and stay empty (avoid), where it is held and the loads; it runs in the background, so
poll generate_status, then run build_part with import_stl on the result for every check.
When the person wants a part in Autodesk Fusion (editable timeline and parameters), check
fusion_status, build it with fusion_run (Fusion's API is in centimetres; make the key
sizes user parameters), then run build_part on the .step it saves to get every check.
Explain the checks in plain words to beginners, and give the
numbers to experienced users. Fix real problems before calling the design done.

After every build, look at the returned picture and confirm it matches the request
before telling the person it is done. If something is wrong, fix the code and build again.
"""

mcp = MCPServer("cad-bridge", instructions=INSTRUCTIONS)


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "part"


def _check_report(c: dict) -> str:
    lines = ["", "CHECKS"]

    w = c["weights_g"]
    lines.append("Weight (if solid): " + ", ".join(f"{m} {g:.1f} g" for m, g in w.items()))
    lines.append("  (3D prints are usually partly hollow inside, so a real print weighs less.)")

    s = c["stability"]
    cx, cy, cz = s["cog"]
    lines.append(f"Centre of gravity: ({cx:.1f}, {cy:.1f}, {cz:.1f}) mm, total {s['total_g']:.0f} g")
    if "reason" in s:
        lines.append(f"Tip-over: UNSTABLE - {s['reason']}.")
    elif s["stable"]:
        tilt = f", can tilt about {s['tilt_deg']:.0f} deg before falling" if "tilt_deg" in s else ""
        lines.append(f"Tip-over: OK - centre of gravity is {s['margin_mm']:.1f} mm inside the base edge{tilt}.")
    else:
        lines.append(f"Tip-over: FAILS - centre of gravity is {-s['margin_mm']:.1f} mm outside the base; it will fall over.")

    t = c["walls"]
    if t["min_mm"] is None:
        lines.append("Walls: could not measure.")
    else:
        if t["min_mm"] < THIN_FAIL:
            verdict = f"FAILS - thinnest {t['min_mm']:.2f} mm is too thin for most printers (< {THIN_FAIL} mm)"
        elif t["min_mm"] < THIN_WARN:
            verdict = f"WARNING - thinnest {t['min_mm']:.2f} mm is weak when printed (< {THIN_WARN} mm)"
        else:
            verdict = f"OK - thinnest {t['min_mm']:.2f} mm"
        share = f", {t['thin_share'] * 100:.0f}% of the surface is thin (red dots)" if t["thin_share"] else ""
        where = ""
        if t["min_mm"] < THIN_WARN and t.get("min_at"):
            x, y, z = t["min_at"]
            part = f" on '{t['min_part']}'" if t.get("min_part") else ""
            where = f" Thinnest spot{part} at ({x:.1f}, {y:.1f}, {z:.1f}) mm."
        lines.append(f"Walls: {verdict}, typical {t['typical_mm']:.1f} mm{share}.{where}")

    if c["overlaps"]:
        for o in c["overlaps"]:
            lines.append(f"Overlap: FAILS - '{o['a']}' and '{o['b']}' overlap by {o['volume_mm3']:.1f} mm3.")

    st = c.get("strength")
    if st and "error" in st:
        lines.append(f"Strength: not run - {st['error']}")
    elif st:
        sf = st["safety_factor"]
        if sf >= 2:
            verdict = f"OK - {sf:.1f}x stronger than needed"
        elif sf >= 1:
            verdict = f"WARNING - only {sf:.1f}x stronger than needed (aim for 2x or more)"
        else:
            verdict = f"FAILS - it would break (carries only {sf:.2f}x the load)"
        wx, wy, wz = st["weakest_at"]
        fx, fy, fz = st["total_force_n"]
        lines.append(
            f"Strength ({st['material']}, {fx:g}/{fy:g}/{fz:g} N): {verdict}. "
            f"Peak stress {st['peak_mpa']:.1f} MPa vs {st['strength_mpa']} MPa limit, "
            f"weakest near ({wx:.0f}, {wy:.0f}, {wz:.0f}) mm. Bends up to {st['max_bend_mm']:.2f} mm."
        )
        lines.append(f"  ({st['cubes']} cubes of {st['cube_size_mm']:.2f} mm; second picture shows stress, red = breaking point."
                     + ("" if st["solver_converged"] else " Solver did not fully converge - treat as rough.")
                     + " 3D prints are weaker across layers, so print with layers not splitting at the red area.)")

    mo = c.get("motion")
    if mo and "error" in mo:
        lines.append(f"Motion: not run - {mo['error']}")
    elif mo:
        lines.append(f"Motion ({'; '.join(mo['joints'])}, {mo['steps']} steps):")

        def at(values):
            return ", ".join(f"{v:g} {u}" for v, u in zip(values, mo["units"]))

        for col in mo["collisions"]:
            lines.append(f"  FAILS - '{col['a']}' hits '{col['b']}' from {at(col['first_at'])} "
                         f"to {at(col['last_at'])} (up to {col['max_overlap_mm3']:.1f} mm3 overlap).")
        for cl in mo["closest"][:3]:
            tag = "WARNING - tight" if cl["mm"] < 1.0 else "OK"
            lines.append(f"  {tag} - closest '{cl['a']}' and '{cl['b']}' get is {cl['mm']:.2f} mm, at {at(cl['at'])}.")
        if not mo["collisions"]:
            lines.append("  No collisions anywhere in the motion.")
        if mo["attached"]:
            lines.append("  Treated as joined (touching at the start): "
                         + ", ".join(f"{a}+{b}" for a, b in mo["attached"]) + ".")
        lines.append(f"  Animation: {mo['gif']} (the picture below shows key frames; red = collision).")

    dr = c.get("drone")
    if dr and "error" in dr:
        lines.append(f"Drone: not run - {dr['error']}")
    elif dr:
        lines.extend(_drone_report(dr))
    return "\n".join(lines)


def _drone_report(dr: dict) -> list:
    w = dr["weights_g"]
    lines = [f"Drone (estimates, about +/-20%):",
             f"  All-up weight {dr['auw_g']:.0f} g = " + ", ".join(f"{k} {v:.0f}" for k, v in w.items() if v)
             + f" (frame in {dr['frame_material']})"]

    twr = dr["twr"]
    if twr <= 1.0:
        verdict = "FAILS - cannot take off"
    elif twr < 2.0:
        verdict = "FAILS - too heavy to fly safely (needs at least 2:1 for control)"
    elif twr < 2.5:
        verdict = "WARNING - flyable but marginal; the +/-20% estimate could push it under 2:1"
    elif twr < 4:
        verdict = "OK - good for camera, mapping or cargo flying"
    elif twr < 7:
        verdict = "OK - sporty / freestyle"
    else:
        verdict = "OK - racing-level power"
    lines.append(f"  Thrust-to-weight {twr:.1f}:1 - {verdict}. Max thrust {dr['max_thrust_g_per_motor']:.0f} g per motor "
                 f"({dr['max_thrust_g_per_motor'] * 9.81 / 1000:.1f} N), {dr['max_rpm']:.0f} rpm.")

    hv = dr.get("hover")
    if hv:
        tag = "WARNING - high (aim for under 50-60%)" if hv["throttle"] > 0.6 else "OK"
        lines.append(f"  Hover throttle {hv['throttle'] * 100:.0f}% - {tag}. Hover current {hv['battery_current_a']:.1f} A.")
        lines.append(f"  Flight time about {hv['flight_min']:.1f} min hovering (using 80% of the battery); "
                     f"aggressive flying is much shorter.")

    lines.append(f"  Full-throttle current {dr['max_current_a_per_motor']:.1f} A per motor, "
                 f"{dr['max_battery_current_a']:.0f} A from the battery.")
    if dr.get("motor_max_a") and dr["max_current_a_per_motor"] > dr["motor_max_a"]:
        lines.append(f"  WARNING - motors rated {dr['motor_max_a']} A; full throttle will overheat them. "
                     f"Use a smaller prop or fewer cells.")
    if dr.get("battery_c_rating") and dr["battery_c_needed"] > dr["battery_c_rating"]:
        lines.append(f"  WARNING - battery needs {dr['battery_c_needed']:.0f}C but is rated {dr['battery_c_rating']}C; "
                     f"it will sag and heat. Use a bigger or higher-C battery.")

    cl = dr.get("clearance")
    if cl:
        for g in cl["tip_gaps"][:1]:
            if g["gap_mm"] < 0:
                lines.append(f"  Props: FAILS - {g['a']} and {g['b']} overlap by {-g['gap_mm']:.1f} mm.")
            elif g["gap_mm"] < 5:
                lines.append(f"  Props: WARNING - only {g['gap_mm']:.1f} mm between {g['a']} and {g['b']} tips (aim for 5+ mm).")
            else:
                lines.append(f"  Props: OK - {g['gap_mm']:.1f} mm between tips ({cl['prop_diameter_mm']:.0f} mm props).")
        for h in cl["hits"]:
            hint = (" (the prop zone is 6 mm thick, centred on the prop_centres z - set z to the motor top + 3)"
                    if h["part"].lower().startswith("motor") else "")
            lines.append(f"  Props: FAILS - {h['prop']} hits '{h['part']}'{hint}.")
        if cl.get("skipped_props"):
            lines.append(f"  (Prop models {', '.join(cl['skipped_props'])} left out of the clearance check - "
                         f"the spinning zone stands in for them.)")
        for n in cl["closest_frame"][:1]:
            if not cl["hits"]:
                tag = "WARNING - tight" if n["mm"] < 3 else "OK"
                lines.append(f"  Props to frame: {tag} - closest is {n['prop']} to '{n['part']}', {n['mm']:.1f} mm.")
    return lines


@mcp.tool()
def drone_parts() -> str:
    """List the drone component library (motors, props, batteries) for build_part's `drone` option."""
    lib = json.loads((ROOT / "drone_parts.json").read_text(encoding="utf-8"))
    out = [lib.get("_note", "")]
    for kind in ("motors", "props", "batteries"):
        out.append(f"\n{kind.upper()}:")
        for key, v in lib[kind].items():
            out.append(f"  {key}: " + ", ".join(f"{k}={val}" for k, val in v.items()))
    return "\n".join(out)


@mcp.tool()
def build_part(name: str, code: str, load: dict | None = None,
               strength: dict | None = None, motion: dict | None = None,
               drone: dict | None = None) -> list:
    """Build a 3D part from CadQuery code, check it, and return a picture.

    Args:
        name: short file-friendly name for the part, e.g. "motor_mount".
        code: CadQuery Python code. Units are mm, `cq` is pre-imported, and the
            finished part must be assigned to `result` (a part, or a dict of
            named parts for an assembly).
        load: optional thing the part carries, for the tip-over check:
            {"mass_kg": 0.2, "point": [x, y, z], "part_material": "PLA"} where point
            is the load's centre of gravity in mm and part_material is what the part
            itself is made of (default PLA).
        strength: optional strength simulation (takes 10-60 s):
            {"material": "PLA",
             "fixed": [{"side": "bottom"}],
             "loads": [{"box": [[x0, y0, z0], [x1, y1, z1]], "force_N": [0, 0, -20]}]}
            Regions are {"side": "bottom|top|left|right|front|back"} (the outermost
            layer on that side; left/right = -x/+x, front/back = -y/+y) or
            {"box": [[min corner], [max corner]]} in mm. Weight in N = kg x 9.81.
            Materials: PLA, PETG, ABS, Nylon (PA12), Resin, Carbon fibre plate,
            Aluminium 6061, Steel.
        motion: optional movement check (needs result to be a dict of named parts):
            {"joints": [
                {"parts": ["arm"], "type": "rotate", "axis_point": [x, y, z],
                 "axis_dir": [0, 0, 1], "from_deg": 0, "to_deg": 90},
                {"parts": ["drawer"], "type": "slide", "direction": [1, 0, 0],
                 "from_mm": 0, "to_mm": 40}],
             "steps": 24,
             "ignore_pairs": [["arm", "hinge_pin"]],
             "loop": "bounce", "frame_ms": 90}
            loop "bounce" plays the animation forwards then back (hinges, lids);
            "repeat" loops it forwards for continuous spinning (props, wheels) - make
            the motion end where it started (e.g. 0 to 180 deg for a 2-blade prop).
            All joints move together from start to end. Joints apply in order, so
            list a child joint before its parent. Parts touching at the start are
            treated as joined. Saves an animated GIF and a key-frame picture.
        drone: optional drone performance check for a frame (see drone_parts for keys):
            {"motor": "2207-1950KV", "prop": "5.1x4.6x3", "battery": "6S-1300",
             "count": 4, "electronics_g": 60, "payload_g": 0,
             "frame_material": "Carbon fibre plate", "frame_parts": ["frame"],
             "prop_centres": [[x, y, z], ...]}
            motor/prop/battery can be library keys or your own dicts with the same
            fields. prop_centres (the prop plane at each motor) enables clearance
            checks: each prop is a 6 mm-thick spinning zone centred on that z, so
            put z at the motor top + 3. Parts named prop... (or listed in
            "prop_parts") are left out of that check. Frame weight comes from the model. Gives thrust-to-weight, hover
            throttle, flight time, current limits and prop clearance.

    Saves <name>.py (editable source), .stl (3D printing), .step (other CAD
    programs) and .png (4-view picture) in the bridge's output/<name>/ folder.
    """
    return _build(_safe_name(name), code, load, strength, motion, drone)


@mcp.tool()
def build_nd_shape(name: str, shape: str, rotation: dict | None = None,
                   spin: list | None = None, perspective: bool = True,
                   size_mm: float = 60, strut_mm: float = 3) -> list:
    """Show a 4D or 5D shape as a spinning 3D shadow, and make a printable sculpture of it.

    Args:
        name: short file-friendly name, e.g. "penteract".
        shape: tesseract, cell5, cell16, cell24 (4D) or penteract, simplex5, cross5 (5D).
        rotation: fixed rotation for the sculpture, degrees per plane, e.g.
            {"xw": 30, "yv": 20, "zw": 15}. Axes are x y z w v (w = 4th, v = 5th).
            Rotating in planes that include w or v changes the shadow's shape.
        spin: planes to spin through in the animation (default xw, plus yv for 5D).
        perspective: True projects with perspective (inner shape smaller, like
            Linework CAD); False drops the extra axes flat.
        size_mm: overall sculpture size. strut_mm: tube thickness (3+ mm for FDM).

    Saves a spinning GIF (<name>_spin.gif) plus everything build_part saves for the
    sculpture (.stl, .step, .py, .png and the usual checks).
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"shape": shape, "rotation": rotation,          # None -> a default that suits 4D or 5D
            "spin": spin, "perspective": perspective, "size_mm": size_mm, "strut_mm": strut_mm}
    try:
        proc = subprocess.run([sys.executable, str(ND_WORKER), json.dumps(spec), str(out_dir), name],
                              capture_output=True, text=True, timeout=BUILD_TIMEOUT, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return [f"Failed: the animation took longer than {BUILD_TIMEOUT}s."]
    lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        return [f"Failed: the shape engine stopped unexpectedly.\n{proc.stderr[-1500:]}"]
    nd = json.loads(lines[-1])
    if not nd["ok"]:
        return [f"Failed: {nd['error']}"]

    intro = (f"{shape}: {nd['description']} ({nd['dims']}D).\n"
             f"Animation: {nd['gif']} - spinning through the {' and '.join(nd['spin'])} planes; "
             f"colour shows depth in the {'5th (v)' if nd['dims'] == 5 else '4th (w)'} dimension, "
             f"blue = near, red = far. The first picture below shows four moments of the spin.\n\n"
             f"Sculpture (a frozen 3D shadow you can print):\n")
    built = _build(name, nd["code"], None, None, None, None)
    built[0] = intro + built[0]
    return [built[0], Image(path=nd["png"])] + built[1:]


@mcp.tool()
def make_drawing(name: str, projection: str = "first", hidden_lines: bool = True,
                 material: str | None = None) -> list:
    """Make a dimensioned workshop drawing (DXF for AutoCAD) of a part built earlier.

    Args:
        name: the part's name as used in build_part.
        projection: "first" (ISO/British, used in Uganda, UK, Europe) or "third" (US).
        hidden_lines: draw hidden edges as dashed lines.
        material: optional, printed in the title block.

    Front, plan, side and isometric views at 1:1 in mm, overall dimensions, hole
    diameters and a title block. Saves <name>_drawing.dxf and a preview picture.
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    step = out_dir / f"{name}.step"
    if not step.exists():
        return [f"No part called '{name}' yet. Build it with build_part first."]
    if projection not in ("first", "third"):
        return ["projection must be 'first' or 'third'."]
    dxf, png = out_dir / f"{name}_drawing.dxf", out_dir / f"{name}_drawing.png"
    opts = {"projection": projection, "hidden_lines": hidden_lines, "material": material}
    report = _run_json([sys.executable, str(ROOT / "drawing_worker.py"), str(step), str(dxf), str(png),
                        name.replace("_", " "), json.dumps(opts)])
    if not report.get("ok"):
        return [f"Drawing failed: {report.get('error')}"]
    holes = ", ".join(f"Ø{d:g}" for d in report["hole_sizes_mm"]) or "none"
    x, y, z = report["overall_mm"]
    return [f"Drawing saved: {dxf}\n"
            f"{projection.capitalize()}-angle projection, 1:1 in mm. Views: front, plan, "
            f"{'left' if projection == 'first' else 'right'} side, isometric.\n"
            f"Dimensions: overall {x:.1f} x {y:.1f} x {z:.1f} mm; hole sizes labelled: {holes}.\n"
            f"Layers: VISIBLE, HIDDEN (dashed), DIMENSIONS, TEXT. Opens in AutoCAD, Linework CAD, "
            f"LibreCAD or any DXF viewer; use autocad_open to send it to a running AutoCAD.",
            Image(path=str(png))]


def _run_json(cmd, timeout=BUILD_TIMEOUT) -> dict:
    """Run a worker script and return its last JSON line."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"it took longer than {timeout}s"}
    lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        return {"ok": False, "error": f"the worker stopped unexpectedly.\n{proc.stderr[-1500:]}"}
    return json.loads(lines[-1])


def _autocad(action, arg="", timeout=180) -> str:
    r = _run_json([sys.executable, str(ROOT / "autocad.py"), action, arg], timeout=timeout)
    if not r.get("ok"):
        return f"AutoCAD: {r.get('error')}"
    r.pop("ok")
    return "AutoCAD: " + json.dumps(r)


@mcp.tool()
def autocad_status() -> str:
    """Check whether AutoCAD is installed and running, its version and open drawings."""
    return _autocad("status", timeout=60)


@mcp.tool()
def autocad_open(name: str, what: str = "drawing") -> str:
    """Send a built part to AutoCAD (starts AutoCAD if it is installed but closed).

    Args:
        name: the part's name as used in build_part.
        what: "drawing" opens the 2D workshop drawing (run make_drawing first);
            "3d" imports the 3D solid (STEP) into the current drawing.
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    if what == "drawing":
        path = out_dir / f"{name}_drawing.dxf"
        if not path.exists():
            return f"No drawing for '{name}' yet. Run make_drawing first."
        return _autocad("open", str(path))
    if what == "3d":
        path = out_dir / f"{name}.step"
        if not path.exists():
            return f"No part called '{name}' yet. Build it with build_part first."
        return _autocad("import", str(path))
    return "what must be 'drawing' or '3d'."


@mcp.tool()
def autocad_command(command: str) -> str:
    """Send a command line or AutoLISP expression to the active AutoCAD drawing.

    For experienced users and edits inside an existing project, e.g.
    '_CIRCLE 0,0 25' or '(command "_LINE" "0,0" "100,0" "")'. Use English command
    names with a leading underscore so they work in any language version.
    """
    return _autocad("command", command, timeout=60)


@mcp.tool()
def generate_part(name: str, code: str, spec: dict) -> str:
    """Generative design: let the computer grow the lightest, stiffest shape for the loads
    (topology optimisation), like Fusion's Generative Design but on this laptop.

    Runs in the background (often 5-30 minutes); poll it with generate_status(name).

    Args:
        name: short file-friendly name.
        code: CadQuery code (mm) that sets
            result = {"space": <where material MAY go>,
                      "keep":  <always solid: mounting pads, bolt faces> (optional),
                      "avoid": <always empty: holes, motors, electronics, clearances> (optional)}
        spec: {"material": "PLA", "volume_fraction": 0.1 (share of the space to fill),
               "fixed": [region, ...], "loads": [{"box": [[x0,y0,z0],[x1,y1,z1]], "force_N": [fx, fy, fz]}],
               or "load_cases": [[loads...], [loads...]] to be stiff for several situations,
               "symmetry": ["x", "y", "diagonal"] (mirror about the space's centre),
               "cell_mm": cube size (default: about 30,000 cubes), "iterations": 60,
               "min_member_mm": thinnest member (default 2.2 cubes)}
            Regions are as in build_part's strength option.

    When it is done, check the result with build_part, code:
        result = import_stl(r"<stl path>")   plus strength / drone as usual.
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    status = out_dir / "status.json"
    if status.exists() and _job_state(json.loads(status.read_text()))["state"] not in ("done", "failed"):
        return f"'{name}' is already running. Use generate_status('{name}')."
    script, spec_path = out_dir / f"{name}_design_space.py", out_dir / f"{name}_spec.json"
    script.write_text(code, encoding="utf-8")
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    status.write_text(json.dumps({"state": "starting", "seconds": 0}))     # clear any earlier run's result
    proc = subprocess.Popen([sys.executable, str(ROOT / "topopt_worker.py"), str(script), str(spec_path),
                             str(out_dir), name],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if "pid" not in json.loads(status.read_text()):      # the worker records its own once it is up
            status.write_text(json.dumps({"state": "starting", "seconds": 0, "pid": proc.pid}))
    except (OSError, ValueError):
        pass
    return f"Started generative design '{name}'. Check progress with generate_status('{name}')."


def _process_alive(pid):
    """Is this process still running? (Windows API; no extra packages needed.)"""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel32.CloseHandle(handle)
    return bool(ok) and code.value == 259                   # STILL_ACTIVE


def _job_state(s):
    """A job whose worker process has died without finishing counts as failed."""
    if s.get("state") not in ("done", "failed") and s.get("pid") and not _process_alive(s["pid"]):
        return {**s, "state": "failed",
                "error": f"the worker stopped unexpectedly while {s.get('state', 'starting')} "
                         "(it may have run out of memory - try bigger cell_mm). Start it again with generate_part."}
    return s


@mcp.tool()
def generate_status(name: str) -> list:
    """Progress or result of a generate_part job (with a picture when it is done)."""
    name = _safe_name(name)
    status = OUTPUT / name / "status.json"
    if not status.exists():
        return [f"No generative design called '{name}'. Start one with generate_part."]
    s = _job_state(json.loads(status.read_text()))
    mins = f"{s.get('seconds', 0) / 60:.1f} min"
    if s["state"] == "failed":
        return [f"Generative design '{name}' failed after {mins}:\n{s['error']}"]
    if s["state"] != "done":
        detail = (f" - round {s['round']} of up to {s['rounds']}, change {s.get('change', 0):.3f}"
                  if "round" in s and "change" in s else "")
        return [f"Generative design '{name}': {s['state']}{detail} ({mins} so far)."]
    lines = [f"Generative design '{name}' done in {mins}: {s['volume_mm3']:.0f} mm3 "
             f"({s['material']}), {s['pieces']} piece(s), {s['cubes']} cubes of "
             f"{max(s['cell_mm']):.2f} mm, {s['rounds_run']} rounds"
             + ("" if s["converged"] else " (stopped at the round limit before fully settling)")
             + f", {s['stiffness_gain']:.1f}x stiffer than the starting even spread.",
             f"Mesh for printing: {s['stl']}",
             f"Now check it with build_part: result = import_stl(r\"{s['stl']}\")"]
    if s["pieces"] > 1:
        lines.append("WARNING - the result is in several separate pieces; add material (higher "
                     "volume_fraction) or check the keep regions connect.")
    out = ["\n".join(lines)]
    if Path(s["png"]).exists():
        out.append(Image(path=s["png"]))
    return out


@mcp.tool()
def fusion_status() -> str:
    """Check that Autodesk Fusion is running with the CADBridgeFusion add-in, and what is open."""
    try:
        return "Fusion: " + json.dumps(fusion.status())
    except fusion.FusionError as err:
        return f"Fusion: {err}"


_FUSION_SAVE = """
import os
os.makedirs(os.path.dirname(STEP), exist_ok=True)
result = None
if design is not None and root.bRepBodies.count + root.allOccurrences.count:
    export_step(STEP)
    snapshot(PNG, 1600, 1000)
    result = {"bodies": [(b.name, round(b.physicalProperties.volume * 1000, 1)) for b in root.bRepBodies],
              "parameters": {p.name: p.expression for p in design.userParameters},
              "timeline": design.timeline.count}
"""


@mcp.tool()
def fusion_run(name: str, code: str, timeout: int = 300) -> list:
    """Build or edit a part natively in Autodesk Fusion (real sketches, features, timeline
    and user parameters the person can edit later), then save it for checking.

    Args:
        name: short file-friendly name; the result is saved as output/<name>/<name>.step
            plus a Fusion screenshot.
        code: Python run INSIDE Fusion on its main thread with these names ready:
            adsk, app, ui, design, root (active design / root component, or None),
            new_design(name) -> (design, root) in a fresh parametric document,
            export_step(path, component=None), snapshot(path, width, height).
            Fusion's API works in CENTIMETRES (divide mm by 10); ValueInput strings like
            "3 mm" or a user-parameter name are fine. Set `result` to return a value.
        timeout: seconds to wait for Fusion.

    Then check it with build_part, code:
        result = cq.importers.importStep(r"<the .step path this returns>")
    plus strength / drone / load as usual.
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    step, png = out_dir / f"{name}.step", out_dir / f"{name}_fusion.png"
    try:
        r = fusion.run(code, timeout=timeout)
        if not r.get("ok"):
            return [f"Fusion: the code failed.\n{r.get('error')}\nOutput:\n{r.get('output', '')}"]
        saved = fusion.run(f"STEP = {str(step)!r}\nPNG = {str(png)!r}\n" + _FUSION_SAVE, timeout=120)
    except fusion.FusionError as err:
        return [f"Fusion: {err}"]
    lines = [f"Fusion: done. Returned: {json.dumps(r.get('result'))}"]
    if r.get("output"):
        lines.append(f"Printed:\n{r['output'][-1500:]}")
    if not saved.get("ok"):
        lines.append(f"Could not save the result: {saved.get('error')}")
        return ["\n".join(lines)]
    if saved.get("result") is None:
        lines.append("No design with bodies is open in Fusion, so nothing was saved.")
        return ["\n".join(lines)]
    info = saved["result"]
    lines.append(f"Bodies (volume mm3): {info['bodies']}; {info['timeline']} timeline steps; "
                 f"user parameters: {info['parameters']}")
    lines.append(f"Saved {step}. Check it with build_part: result = cq.importers.importStep(r\"{step}\")")
    out = ["\n".join(lines)]
    if png.exists():
        out.append(Image(path=str(png)))
    return out


@mcp.tool()
def build_building(name: str, spec: dict) -> list:
    """Design a building (walls, floors, doors, windows, stairs, railings, rooms, roof) and
    export it for ArchiCAD and AutoCAD.

    Args:
        name: short file-friendly name, e.g. "two_bedroom_house".
        spec: all lengths in mm, plan coordinates [x, y]:
            {"storeys": [{
               "name": "Ground floor", "elevation": 0, "height": 3000,
               "walls":    [{"id": "south", "start": [0, 0], "end": [10000, 0], "thickness": 200}],
               "doors":    [{"wall": "south", "offset": 3000, "width": 900, "height": 2100,
                             "opens_into": "Hall", "hinge": "start"}],
               "windows":  [{"wall": "east", "offset": 2000, "width": 1200, "height": 1200, "sill": 900}],
               "stairs":   [{"start": [3500, 4500], "end": [7400, 4500], "width": 1000}],
               "railings": [{"start": [3400, 4950], "end": [7400, 4950], "height": 1000}],
               "slab":     {"outline": [[0, 0], [10000, 0], [10000, 8000], [0, 8000]], "thickness": 200},
               "rooms":    [{"name": "Living room", "outline": [[100, 100], ...]}]}],
             "roof": {"type": "gable", "outline": [[0, 0], [10000, 0], [10000, 8000], [0, 8000]],
                      "pitch_deg": 25, "overhang": 500, "thickness": 150, "ridge": "x"}}
            Walls are centre lines; door/window offset is from the wall start to the
            opening's centre; room outlines follow the inside faces of the walls.
            Doors: opens_into = a room name, "inside" or "outside" (default: inward for
            outside doors, into the room rather than a hall/landing); hinge = the jamb
            nearer the wall's "start" or "end".
            Stairs: a straight flight on the lower storey from start (foot) to end (top),
            climbing to the next storey; the steps are fitted automatically (about 180 mm
            risers, so the run should be about 250-280 mm per step). The upper storey's
            slab outline must leave a hole over the stairs, and that storey needs
            railings along every open edge of the hole except where the stair arrives.
            Roof type: "flat" (slab), "gable" or "hip" (rectangular outline, usually the
            wall centre lines); ridge "x" or "y" (default along the longer side).

    Saves <name>.ifc (open or merge in ArchiCAD, Revit, BIM viewers), one DXF floor
    plan per storey (AutoCAD), .step/.stl, pictures, and runs design-guideline checks
    (daylight, door widths and swing, stair steps and headroom, stairwell railings,
    roof pitch, ceiling heights, room areas). FAILS must be fixed before calling it done.
    """
    name = _safe_name(name)
    out_dir = OUTPUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / f"{name}_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    r = _run_json([sys.executable, str(ROOT / "building_worker.py"), str(spec_path), str(out_dir), name])
    if not r.get("ok"):
        return [f"Building not built. {r.get('error')}"]

    c = r["checks"]
    lines = [f"Built '{name}'. Files in {out_dir}:",
             f"  {name}.ifc - for ArchiCAD (File > Open, or Merge into a project); "
             + ", ".join(f"{v} {k[3:].lower()}s" for k, v in r["ifc_counts"].items() if v and k != "IfcOpeningElement"),
             *[f"  {Path(p).name} - floor plan for AutoCAD" for p in r["plans"]],
             f"  {name}.step / .stl - 3D model", f"  {name}_spec.json - the design (edit and rebuild)", "", "CHECKS"]
    total = 0.0
    for s in c["storeys"]:
        gross = f"{s['gross_m2']:.1f} m2 gross" if s["gross_m2"] else "no floor slab"
        total += s["gross_m2"] or 0
        extras = "".join(f", {s[k]} {k}" for k in ("stairs", "railings") if s[k])
        lines.append(f"{s['name']}: {gross}, ceiling {s['ceiling_mm']:.0f} mm, {s['walls']} walls "
                     f"({s['wall_length_m']:.1f} m), {s['doors']} doors, {s['windows']} windows{extras}")
        for room in s["rooms"]:
            lines.append(f"  {room['name']}: {room['area_m2']:.1f} m2, windows {room['window_m2']:.2f} m2 "
                         f"({room['daylight_pct']:.1f}% of floor)" + ("" if room["has_door"] else ", NO DOOR"))
    if len(c["storeys"]) > 1:
        lines.append(f"Total gross floor area: {total:.1f} m2")
    for st in c["stairs"]:
        lines.append(f"Stair on {st['storey']}: {st['risers']} steps of {st['rise_mm']:.0f} mm rise x "
                     f"{st['going_mm']:.0f} mm going, {st['width_mm']:.0f} mm wide, {st['pitch_deg']:.0f} deg, "
                     f"headroom {'OK' if st['headroom_ok'] else 'TOO LOW'}")
    if c.get("roof"):
        rf = c["roof"]
        if rf["type"] == "flat":
            lines.append(f"Roof: flat, top of walls at {rf['eaves_mm']:.0f} mm")
        else:
            lines.append(f"Roof: {rf['type']}, {rf['pitch_deg']:g} deg pitch, {rf['overhang_mm']:.0f} mm overhang, "
                         f"eaves {rf['eaves_mm']:.0f} mm, ridge about {rf['ridge_mm']:.0f} mm above ground floor")
    doors = ", ".join(f"{d['from']} -> {d['into']}" for d in c["doors"])
    if doors:
        lines.append(f"Doors open (from -> into): {doors}")
    lines.extend("FAILS - " + f for f in c["failures"])
    lines.extend("WARNING - " + w for w in c["warnings"])
    if not c["failures"] and not c["warnings"]:
        lines.append("All design-guideline checks OK.")
    lines.append("(These are common design guidelines, not your local building code. Have plans checked "
                 "against local regulations by a registered architect or engineer before building.)")
    content = ["\n".join(lines), Image(path=r["model_png"])]
    if r.get("roof_png"):
        content.append(Image(path=r["roof_png"]))
    if r.get("plans_png"):
        content.append(Image(path=r["plans_png"]))
    return content


def _archicad(action, arg="", timeout=300) -> str:
    r = _run_json([sys.executable, str(ROOT / "archicad.py"), action, arg], timeout=timeout)
    if not r.pop("ok", False):
        return f"ArchiCAD: {r.get('error')}"
    return "ArchiCAD: " + json.dumps(r)


@mcp.tool()
def archicad_status() -> str:
    """Check whether ArchiCAD is running, its version, and whether the Tapir add-on is installed."""
    return _archicad("status", timeout=60)


@mcp.tool()
def archicad_send(name: str) -> str:
    """Build a building from build_building live inside the open ArchiCAD project.

    Creates real ArchiCAD walls, doors, windows, slabs, flat roofs and zones (needs
    ArchiCAD running with a project open and the free Tapir add-on). Storey i of the
    design goes on ArchiCAD story index i. Stairs, railings and pitched roofs are not
    sent live - merge the .ifc file for those. Without Tapir, open the .ifc file instead.
    """
    name = _safe_name(name)
    spec_path = OUTPUT / name / f"{name}_spec.json"
    if not spec_path.exists():
        return f"No building called '{name}' yet. Design it with build_building first."
    return _archicad("build", str(spec_path))


@mcp.tool()
def archicad_command(command: str, parameters: dict | None = None, tapir: bool = False) -> str:
    """Send one ArchiCAD JSON API command, for experienced users and edits to an existing project.

    Args:
        command: an official command such as "API.GetElementsByType", or with
            tapir=True a Tapir command such as "GetStories" or "CreateColumns".
        parameters: the command's parameters. ArchiCAD works in metres.
    """
    req = {"tapir": command, "parameters": parameters} if tapir else {"command": command, "parameters": parameters}
    return _archicad("command", json.dumps(req), timeout=120)


def _build(name, code, load, strength, motion, drone) -> list:
    out_dir = OUTPUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove results of any earlier build with this name first, so a failed rebuild can
    # never leave an old STL behind that looks like the new design.
    for suffix in (".stl", ".step", ".png", "_stress.png", "_motion.gif", "_motion.png",
                   "_drawing.dxf", "_drawing.png"):
        (out_dir / f"{name}{suffix}").unlink(missing_ok=True)
    script = out_dir / f"{name}.py"
    script.write_text("import cadquery as cq\n\n" + code, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, str(WORKER), str(script), str(out_dir), name,
             json.dumps(load) if load else "", json.dumps(strength) if strength else "",
             json.dumps(motion) if motion else "", json.dumps(drone) if drone else ""],
            capture_output=True, text=True, timeout=BUILD_TIMEOUT, cwd=ROOT,
        )
    except subprocess.TimeoutExpired:
        return [f"Build failed: it took longer than {BUILD_TIMEOUT}s. Simplify the design and try again."]

    lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        return [f"Build failed: the CAD engine stopped unexpectedly.\n{proc.stderr[-1500:]}"]
    report = json.loads(lines[-1])

    if not report["ok"]:
        return [f"Build failed while {report['stage']}:\n{report['error']}"]

    x, y, z = report["size_mm"]
    pla_grams = report["volume_mm3"] * 1.24 / 1000
    summary = (
        f"Built '{name}'.\n"
        f"Size: {x:.1f} x {y:.1f} x {z:.1f} mm\n"
        f"Volume: {report['volume_mm3']:.0f} mm3 (about {pla_grams:.1f} g in PLA)\n"
        f"Parts: {', '.join(report['parts'])}\n"
        f"Files: {out_dir}\n"
        f"  {name}.stl  - for 3D printing\n"
        f"  {name}.step - for other CAD programs\n"
        f"  {name}.py   - editable design source\n"
        f"  {name}.png  - picture"
        + _check_report(report["checks"])
    )
    content = [summary, Image(path=report["files"]["png"])]
    stress_png = report["checks"].get("strength", {}).get("png")
    if stress_png:
        content.append(Image(path=stress_png))
    motion_png = report["checks"].get("motion", {}).get("png")
    if motion_png:
        content.append(Image(path=motion_png))
    return content


if __name__ == "__main__":
    mcp.run()
