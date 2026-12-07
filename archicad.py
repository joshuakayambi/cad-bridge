"""Step 8b: live ArchiCAD control through its JSON API (localhost) and the Tapir add-on.

Usage: python archicad.py <action> [json_argument]
  status                        - is ArchiCAD running, version, is Tapir installed
  build <spec_json_path>        - create the building's walls, doors, windows, slabs and zones
  command <json>                - {"command": "API.X", "parameters": {...}} or
                                  {"tapir": "CreateWalls", "parameters": {...}}
Prints a single JSON line with the outcome.

ArchiCAD's API works in metres; the bridge's building specs are in millimetres.
"""
import json
import sys
import urllib.error
import urllib.request

PORTS = range(19723, 19745)     # ArchiCAD instances listen on the first free port from 19723


def _post(port, payload, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{port}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _alive(port):
    try:
        r = _post(port, {"command": "API.IsAlive"}, timeout=1.5)
        return r.get("succeeded") and r.get("result", {}).get("isAlive")
    except (urllib.error.URLError, OSError, ValueError):
        return False


def find_archicad():
    # All ports at once: on Windows each refused localhost connection takes ~1.5 s,
    # so checking 22 ports one by one took over 30 s.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=len(PORTS)) as pool:
        alive = list(pool.map(_alive, PORTS))
    return next((p for p, ok in zip(PORTS, alive) if ok), None)


def call(port, command, parameters=None):
    payload = {"command": command}
    if parameters is not None:
        payload["parameters"] = parameters
    r = _post(port, payload)
    if not r.get("succeeded"):
        raise RuntimeError(f"{command} failed: {r.get('error', r)}")
    return r.get("result", {})


def tapir(port, name, parameters=None):
    result = call(port, "API.ExecuteAddOnCommand", {
        "addOnCommandId": {"commandNamespace": "TapirCommand", "commandName": name},
        "addOnCommandParameters": parameters or {}})
    response = result.get("addOnCommandResponse", result)
    if isinstance(response, dict) and response.get("success") is False:
        raise RuntimeError(f"Tapir {name} failed: {response.get('error', response)}")
    return response


def _ids(response, what):
    """Element GUIDs from a Tapir Create* response; raise if any item failed."""
    out, errors = [], []
    for item in response.get("elements", []):
        if "elementId" in item:
            out.append(item["elementId"])
        else:
            errors.append(item.get("error", item))
    if errors:
        raise RuntimeError(f"ArchiCAD refused {len(errors)} {what}: {errors[:2]}")
    return out


def build(port, spec_path, made):
    """Create the building. `made` is filled in as it goes, so a failure part-way
    can still report exactly what already exists in the ArchiCAD project."""
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from building import normalise
    from shapely.geometry import Polygon

    storeys, roof = normalise(json.loads(open(spec_path, encoding="utf-8").read()))
    m = 0.001
    made.update({"walls": 0, "doors": 0, "windows": 0, "slabs": 0, "zones": 0})
    for floor, st in enumerate(storeys):
        if st["walls"]:
            walls = [{"begCoordinate": {"x": w["start"][0] * m, "y": w["start"][1] * m},
                      "endCoordinate": {"x": w["end"][0] * m, "y": w["end"][1] * m},
                      "floorIndex": floor, "zCoordinate": 0.0,
                      "height": w["height"] * m, "thickness": w["thickness"] * m,
                      "referenceLineLocation": "Center"} for w in st["walls"]]
            ids = _ids(tapir(port, "CreateWalls", {"wallsData": walls}), "walls")
            made["walls"] += len(ids)
            wall_ids = {w["id"]: gid for w, gid in zip(st["walls"], ids)}
            for kind, items in (("Doors", st["doors"]), ("Windows", st["windows"])):
                if not items:
                    continue
                data = []
                for o in items:
                    item = {"ownerWallId": wall_ids[o["wall"]], "centerOffset": o["offset"] * m,
                            "width": o["width"] * m, "height": o["height"] * m, "sillHeight": o["sill"] * m}
                    if kind == "Doors":
                        # Tapir: oSide = opening side of the wall, reflected = mirrored hinge.
                        # Mapping to our swing side/hinge is a best guess until tested in ArchiCAD.
                        item["oSide"] = o.get("side", 1) == -1
                        item["reflected"] = o.get("hinge", "start") == "end"
                    data.append(item)
                made[kind.lower()] += len(_ids(tapir(port, f"Create{kind}", {f"{kind.lower()}Data": data}), kind.lower()))
        if st["slab"]:
            s = st["slab"]
            slab = {"level": st["elevation"] * m, "floorIndex": floor, "thickness": s["thickness"] * m,
                    "referencePlaneLocation": "Top",
                    "polygonCoordinates": [{"x": x * m, "y": y * m} for x, y in s["outline"]]}
            made["slabs"] += len(_ids(tapir(port, "CreateSlabs", {"slabsData": [slab]}), "slabs"))
        if st["rooms"]:
            zones = []
            for k, r in enumerate(st["rooms"]):
                c = Polygon(r["outline"]).representative_point()
                zones.append({"name": r["name"], "numberStr": f"{floor}{k + 1:02d}", "floorIndex": floor,
                              "geometry": {"referencePosition": {"x": c.x * m, "y": c.y * m}}})
            made["zones"] += len(_ids(tapir(port, "CreateZones", {"zonesData": zones}), "zones"))
    skipped = []
    if roof and roof["type"] == "flat":
        top = len(storeys) - 1
        slab = {"level": (roof["elevation"] + roof["thickness"]) * m, "floorIndex": top,
                "thickness": roof["thickness"] * m, "referencePlaneLocation": "Top",
                "polygonCoordinates": [{"x": x * m, "y": y * m} for x, y in roof["outline"]]}
        made["slabs"] += len(_ids(tapir(port, "CreateSlabs", {"slabsData": [slab]}), "roof slab"))
    elif roof:
        skipped.append(f"{roof['type']} roof")
    n_stairs = sum(len(st["stairs"]) for st in storeys)
    n_rails = sum(len(st["railings"]) for st in storeys)
    if n_stairs:
        skipped.append(f"{n_stairs} stair(s)")
    if n_rails:
        skipped.append(f"{n_rails} railing(s)")
    if skipped:
        made["not_sent_live"] = (", ".join(skipped) + " - merge the .ifc file into the project for these "
                                 "(File > Interoperability > Merge)")
    return made


def main():
    action = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    port = find_archicad()
    if port is None:
        print(json.dumps({"ok": False, "running": False, "error":
              "ArchiCAD is not running (or not installed). Open ArchiCAD with a project, then try again. "
              "The IFC file works without this: File > Open or File > Interoperability > Merge in ArchiCAD."}))
        return
    try:
        if action == "status":
            info = {}
            try:
                info = call(port, "API.GetProductInfo")
            except RuntimeError:
                pass
            try:
                tapir_version = tapir(port, "GetAddOnVersion").get("version")
            except Exception:
                tapir_version = None
            print(json.dumps({"ok": True, "running": True, "port": port, "archicad": info,
                              "tapir": tapir_version or "NOT INSTALLED - needed to build elements live; "
                              "install the free Tapir add-on from github.com/ENZYME-APD/tapir-archicad-automation"}))
        elif action == "build":
            made = {}
            try:
                print(json.dumps({"ok": True, "created": build(port, arg, made)}))
            except Exception as err:
                already = {k: v for k, v in made.items() if v}
                note = (f" Already created before the error: {already} - use Undo in ArchiCAD to remove them."
                        if already else " Nothing was created.")
                print(json.dumps({"ok": False, "error": f"{err}.{note}"}))   # the bridge adds "ArchiCAD:"
            return
        elif action == "command":
            req = json.loads(arg)
            if "tapir" in req:
                result = tapir(port, req["tapir"], req.get("parameters"))
            else:
                result = call(port, req["command"], req.get("parameters"))
            print(json.dumps({"ok": True, "result": result}))
        else:
            print(json.dumps({"ok": False, "error": f"Unknown action '{action}'."}))
    except Exception as err:
        print(json.dumps({"ok": False, "error": str(err)}))


if __name__ == "__main__":
    main()
