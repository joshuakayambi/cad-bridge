# CAD Bridge

**Describe a part in plain words. Claude designs it in real CAD, and checks it before you print.**

CAD Bridge is an [MCP](https://modelcontextprotocol.io) server that gives Claude Code real CAD tools. Claude writes [CadQuery](https://cadquery.readthedocs.io) code, CAD Bridge builds the solid, renders it, and runs engineering checks automatically: weight, tip-over, wall thickness, collisions, strength under load, moving-part clearance and drone flight performance. Each problem comes back in plain words with its location, so Claude can fix it before the design ever reaches a printer.

![A folding crop-sprayer drone: arms swing from 0 to 90 degrees while the motion check looks for collisions](docs/images/motion_check.gif)
*The motion check folds a crop-sprayer drone's arms from 0° to 90° and confirms nothing collides on the way.*

## Why I built it

AI tools can already produce 3D shapes. What they can't tell you is whether the part will snap, tip over, or have a wall too thin to print. I wanted something a beginner could use without CAD skills, and an expert could use to save time, with the engineering checks built in instead of left to luck.

## What it can do

| Tool | What it does |
|------|--------------|
| `build_part` | Builds a part or assembly from CadQuery code, saves STEP/STL, renders 4 views, and runs every check |
| `generate_part` / `generate_status` | Generative design: topology optimisation finds the lightest shape that carries the given loads |
| `make_drawing` | Dimensioned 2D shop drawing (DXF + PNG), first- or third-angle projection |
| `build_building` | Houses from walls, doors, windows, rooms, stairs, railings and roofs. Exports IFC and DXF floor plans |
| `build_nd_shape` | 4D and 5D shapes (tesseract, penteract, ...) projected into 3D as animations and printable sculptures |
| `drone_parts` | Motor, propeller and battery library for drone flight checks |
| `autocad_status` / `autocad_open` / `autocad_command` | Opens drawings and 3D parts in a running AutoCAD over COM |
| `fusion_status` / `fusion_run` | Runs scripts inside Autodesk Fusion through a small add-in (editable timeline and parameters) |
| `archicad_status` / `archicad_send` / `archicad_command` | Sends buildings to ArchiCAD through its JSON API and the Tapir add-on |

### The checks

- **Weight and centre of gravity** for each material (PLA, PETG, resin, aluminium, steel, ...)
- **Tip-over**, including an optional load such as a phone on a stand
- **Wall thickness** by ray casting, with thin spots marked as red dots on the picture
- **Overlaps** between named parts of an assembly
- **Strength**: a voxel finite-element solver (8-node hexahedra with incompatible modes) produces a stress heat map and a safety factor. On a cantilever test it matches the textbook deflection within about 2%.
- **Motion**: hinges and sliders are stepped through their range to catch collisions and report the minimum clearance
- **Drone**: thrust-to-weight, hover throttle, flight time, propeller tip gaps and propeller-to-frame clearance, from a motor/propeller/battery physics model

## Examples

| | |
|---|---|
| ![Shop drawing of a 450 mm quadcopter frame](docs/images/shop_drawing.png) | ![Two-storey house floor plans](docs/images/house_plans.png) |
| **Shop drawing**: 450 mm quadcopter frame. Its checks found a real bug: a mounting-hole pair broke through the arm walls. | **Building**: two-storey house with stairs and inward-opening doors, exported to IFC for ArchiCAD. |
| ![Generative-design drone frame](docs/images/generative_drone.png) | ![A tesseract rotating in 4D](docs/images/tesseract.gif) |
| **Generative design**: a 3-inch drone frame grown by topology optimisation. 13.1 g of resin, with a 15.5x strength margin at full thrust. | **4D geometry**: a tesseract rotating through the fourth dimension, shown as its 3D shadow. |

The 450 mm frame came out at 1004 g all-up weight, a 3.0 thrust-to-weight ratio and about 13 minutes of hover. The motor and propeller figures come from generic classes, not manufacturer datasheets, so treat flight numbers as estimates (about ±15%).

## How it works

```
Claude Code ──MCP──▶ server.py ──subprocess──▶ build_worker.py (CadQuery + OpenCascade)
                                                  ├─ render.py    4-view pictures (VTK, offscreen)
                                                  ├─ checks.py    weight, tip-over, walls, overlaps
                                                  ├─ strength.py  voxel FEA + stress map
                                                  ├─ motion.py    joint sweeps + collision checks
                                                  └─ drone.py     flight physics
```

`server.py` imports no heavy libraries, so Claude Code connects in a few seconds. All the geometry and maths run in worker subprocesses, which also keeps a crashed build from taking the server down.

## Setup (Windows)

You need Windows 10/11, [Python 3.14](https://www.python.org/downloads/) and [Claude Code](https://claude.com/claude-code).

1. Clone or download this repository into a permanent folder.
2. Double-click `setup.bat`. It creates a virtual environment, installs the libraries (about 1 GB) and registers CAD Bridge with Claude Code.
3. Restart Claude Code and type `/mcp`. `cad-bridge` should show as connected.

Then just ask in plain words:

- "Design a phone stand for a 75 mm wide phone and check it won't tip over"
- "Make a 450 mm quadcopter frame and check the arms won't break at full thrust"
- "Make a shop drawing of it and open it in AutoCAD"

Designs are saved to `output/<name>/`.

**Optional integrations**

- **AutoCAD**: open AutoCAD first and answer any first-start pop-ups.
- **Fusion**: copy `fusion-addin/CADBridgeFusion` into `%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\` and restart Fusion.
- **ArchiCAD**: live sending needs the [Tapir add-on](https://github.com/ENZYME-APD/tapir-archicad-automation). Without it, open the `.ifc` file CAD Bridge exports.

## Known limits

- Windows only (AutoCAD uses COM; the rest would port easily).
- Live ArchiCAD sending has been tested against a stand-in server, not a real ArchiCAD yet.
- The wall-thickness check can raise false alarms on very sharp edges or at the rim of a through-hole. Check a reported thin spot before trusting it.
- Very large swept models can hit the 10-minute build limit.

## Built with

CadQuery / OpenCascade, VTK, NumPy, SciPy, ezdxf, IfcOpenShell, manifold3d and the MCP Python SDK.
