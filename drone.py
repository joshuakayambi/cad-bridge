"""Step 6: drone checks. Thrust, thrust-to-weight, hover throttle, flight time, current, prop clearance.

Physics model (same idea as eCalc):
  motor:     rpm = KV * (V - I*Rm),  torque = Kt * (I - I0),  Kt = 60 / (2*pi*KV)
  propeller: thrust = Ct * rho * n^2 * D^4,  torque = Cp * rho * n^2 * D^5 / (2*pi)
  battery:   V = cells * 3.7 - I_total * R_pack
Ct and Cp come from pitch/diameter and blade count. LOSS_OHM adds the ESC, wiring and
iron losses that the winding resistance alone misses; it was fitted to typical bench
results for four common setups (F450 10", 5" 4S, 5" 6S, 7" 6S): rms error ~15%,
worst ~25%. Treat results as estimates; real datasheet numbers beat this.
"""
import json
import math
from pathlib import Path

LIBRARY = Path(__file__).parent / "drone_parts.json"
RHO = 1.225          # air density kg/m3 at sea level
G = 9.81
USABLE = 0.8         # use 80% of the battery, the normal LiPo safety margin
CELL_V = 3.7         # loaded voltage per cell (LiPo and Li-ion nominal)
LOSS_OHM = 0.08      # extra series resistance for ESC, wiring and iron losses (fitted)


class DroneError(ValueError):
    pass


def library():
    return json.loads(LIBRARY.read_text(encoding="utf-8"))


def prop_coefficients(diameter_in, pitch_in, blades):
    """Static thrust and power coefficients for a propeller."""
    pd = pitch_in / diameter_in
    ct = 0.070 + 0.065 * pd
    cp = 0.015 + 0.065 * pd ** 1.3
    ct *= (blades / 2) ** 0.55
    cp *= (blades / 2) ** 0.80
    return ct, cp


def motor_point(motor, prop, volts):
    """Current (A), rpm and thrust (N) of one motor+prop at a given motor voltage."""
    kv, rm, i0 = motor["kv"], motor["rm_ohm"] + LOSS_OHM, motor["i0_a"]
    kt = 60 / (2 * math.pi * kv)
    d = prop["diameter_in"] * 0.0254
    ct, cp = prop_coefficients(prop["diameter_in"], prop["pitch_in"], prop["blades"])

    def excess_torque(i):
        n = kv * (volts - i * rm) / 60
        return kt * (i - i0) - cp * RHO * n * n * d ** 5 / (2 * math.pi)

    lo, hi = i0, max(volts / rm, i0 + 1e-6)
    for _ in range(60):
        mid = (lo + hi) / 2
        if excess_torque(mid) > 0:
            hi = mid
        else:
            lo = mid
    i = (lo + hi) / 2
    rpm = kv * (volts - i * rm)
    n = rpm / 60
    return {"current_a": i, "rpm": rpm, "thrust_n": ct * RHO * n * n * d ** 4}


def operating_point(motor, prop, battery, count, throttle):
    """Whole drone at a throttle (0..1), including battery voltage sag."""
    r_pack = battery["cells"] * battery["ir_mohm_per_cell"] / 1000
    v_batt = battery["cells"] * CELL_V
    for _ in range(60):
        point = motor_point(motor, prop, throttle * v_batt)
        i_batt = count * point["current_a"] * throttle
        # Damped update: a straight update flips between high-current/low-voltage
        # and low-current/high-voltage instead of settling.
        v_batt = 0.7 * v_batt + 0.3 * (battery["cells"] * CELL_V - i_batt * r_pack)
    point = motor_point(motor, prop, throttle * v_batt)
    i_batt = count * point["current_a"] * throttle
    point.update(battery_current_a=i_batt, battery_v=v_batt,
                 total_thrust_n=count * point["thrust_n"])
    return point


def _resolve(kind, value, lib):
    if isinstance(value, dict):
        return value
    table = lib[kind]
    if value not in table:
        raise DroneError(f"Unknown {kind[:-1]} '{value}'. Choose from: {', '.join(table)} "
                         f"(or give your own values as a dict).")
    return table[value]


def analyse(spec, frame_g):
    lib = library()
    motor = _resolve("motors", spec["motor"], lib)
    prop = _resolve("props", spec["prop"], lib)
    battery = _resolve("batteries", spec["battery"], lib)
    count = int(spec.get("count", 4))

    weights = {
        "frame": frame_g,
        "motors": count * motor["weight_g"],
        "props": count * prop["weight_g"],
        "battery": battery["weight_g"],
        "electronics": spec.get("electronics_g", 0),
        "payload": spec.get("payload_g", 0),
    }
    auw_g = sum(weights.values())
    weight_n = auw_g / 1000 * G

    full = operating_point(motor, prop, battery, count, 1.0)
    twr = full["total_thrust_n"] / weight_n

    result = {
        "weights_g": weights, "auw_g": auw_g, "count": count,
        "max_thrust_g_per_motor": full["thrust_n"] / G * 1000,
        "max_rpm": full["rpm"],
        "max_current_a_per_motor": full["current_a"],
        "max_battery_current_a": full["battery_current_a"],
        "battery_c_needed": full["battery_current_a"] / (battery["mah"] / 1000),
        "battery_c_rating": battery.get("c_rating"),
        "motor_max_a": motor.get("max_a"),
        "twr": twr,
    }

    if twr <= 1.0:
        result["hover"] = None
        return result

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if operating_point(motor, prop, battery, count, mid)["total_thrust_n"] < weight_n:
            lo = mid
        else:
            hi = mid
    hover = operating_point(motor, prop, battery, count, hi)
    result["hover"] = {
        "throttle": hi,
        "battery_current_a": hover["battery_current_a"],
        "flight_min": USABLE * battery["mah"] / 1000 / hover["battery_current_a"] * 60,
    }
    return result


def prop_discs(spec):
    """One thin cylinder per propeller, for clearance checks against the frame."""
    import cadquery as cq

    lib = library()
    prop = _resolve("props", spec["prop"], lib)
    radius = prop["diameter_in"] * 25.4 / 2
    discs = {}
    for k, (x, y, z) in enumerate(spec["prop_centres"]):
        discs[f"prop {k + 1}"] = (cq.Workplane("XY").circle(radius).extrude(6)
                                  .translate((x, y, z - 3)).val())
    return discs, radius
