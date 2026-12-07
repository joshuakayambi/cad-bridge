"""Step 5: 4D movement. Step parts through a motion and check for collisions and clearance."""
import numpy as np
import cadquery as cq
from OCP.BRepExtrema import BRepExtrema_DistShapeShape

DEFAULT_STEPS = 24
TOUCH_MM = 0.01


class MotionError(ValueError):
    pass


def _validate(spec, names):
    joints = spec.get("joints") or []
    if not joints:
        raise MotionError("Add at least one joint, e.g. {'parts': ['arm'], 'type': 'rotate', ...}.")
    for j in joints:
        missing = [p for p in j.get("parts", []) if p not in names]
        if not j.get("parts") or missing:
            raise MotionError(f"Joint parts {missing or '(none)'} not found. Parts are: {names}.")
        if j.get("type") not in ("rotate", "slide"):
            raise MotionError("Joint 'type' must be 'rotate' or 'slide'.")
    return joints


def _joint_value(j, t):
    lo, hi = (j.get("from_deg", 0), j["to_deg"]) if j["type"] == "rotate" else (j.get("from_mm", 0), j["to_mm"])
    return lo + (hi - lo) * t


def _pose(parts, joints, t):
    """Positions of every part at time t (0..1). Joints apply in the order listed,
    so list a child joint (propeller on arm) before its parent (arm on body)."""
    posed = dict(parts)
    for j in joints:
        v = _joint_value(j, t)
        for name in j["parts"]:
            if j["type"] == "rotate":
                p = cq.Vector(*j["axis_point"])
                posed[name] = posed[name].rotate(p, p + cq.Vector(*j["axis_dir"]), v)
            else:
                d = cq.Vector(*j["direction"]).normalized()
                posed[name] = posed[name].translate(d * v)
    return posed


def _overlap(a, b):
    try:
        return a.intersect(b).Volume()
    except Exception:
        return 0.0


def _distance(a, b):
    dist = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped)
    return dist.Value() if dist.IsDone() else float("nan")


def simulate(parts, spec):
    """parts: dict name -> Shape. Returns the report and the posed parts for every frame."""
    names = list(parts)
    joints = _validate(spec, names)
    steps = int(spec.get("steps", DEFAULT_STEPS))
    moving = {p for j in joints for p in j["parts"]}
    ignore = {frozenset(pair) for pair in spec.get("ignore_pairs", [])}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if (a in moving or b in moving) and frozenset((a, b)) not in ignore]

    # Pairs already touching at the start are treated as joined (a hinge, a sliding
    # face): only real overlaps count for them, not clearance.
    start = _pose(parts, joints, 0.0)
    attached = {pr for pr in pairs if _distance(start[pr[0]], start[pr[1]]) < TOUCH_MM}

    frames, collisions, closest = [], {}, {}
    for k in range(steps + 1):
        t = k / steps
        posed = _pose(parts, joints, t)
        values = [round(_joint_value(j, t), 2) for j in joints]
        hit = set()
        for a, b in pairs:
            vol = _overlap(posed[a], posed[b])
            if vol > 0.01:
                hit.update((a, b))
                collisions.setdefault((a, b), {"a": a, "b": b, "first_at": values, "frame": k,
                                               "max_overlap_mm3": 0.0})
                c = collisions[(a, b)]
                c["max_overlap_mm3"] = max(c["max_overlap_mm3"], vol)
                c["last_at"] = values
            elif (a, b) not in attached:
                d = _distance(posed[a], posed[b])
                if (a, b) not in closest or d < closest[(a, b)]["mm"]:
                    closest[(a, b)] = {"a": a, "b": b, "mm": d, "at": values, "frame": k}
        frames.append({"t": t, "values": values, "posed": posed, "hit": hit})

    labels = [f"{', '.join(j['parts'])} {'rotates' if j['type'] == 'rotate' else 'slides'} "
              f"{_joint_value(j, 0):g} to {_joint_value(j, 1):g} {'deg' if j['type'] == 'rotate' else 'mm'}"
              for j in joints]
    report = {
        "joints": labels,
        "units": ["deg" if j["type"] == "rotate" else "mm" for j in joints],
        "steps": steps,
        "collisions": list(collisions.values()),
        "closest": sorted(closest.values(), key=lambda c: c["mm"]),
        "attached": [list(p) for p in attached],
        "moving": sorted(moving),
        # "bounce" plays forwards then back (hinges, arms); "repeat" loops forwards
        # (spinning props, wheels), so the end frame should match the start frame.
        "loop": spec.get("loop", "bounce"),
        "frame_ms": int(spec.get("frame_ms", 90)),
    }
    return report, frames
