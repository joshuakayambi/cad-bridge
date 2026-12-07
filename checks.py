"""Step 4a: the checks. Weight, centre of gravity / tipping, thin walls, overlaps."""
import math

import numpy as np
import vtk
from scipy.spatial import ConvexHull
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

# Solid density in g/cm3. 3D prints with partial infill come out lighter.
MATERIALS = {
    "PLA": 1.24,
    "PETG": 1.27,
    "ABS": 1.04,
    "Nylon (PA12)": 1.01,
    "Resin": 1.15,
    "Carbon fibre plate": 1.60,
    "Aluminium 6061": 2.70,
    "Steel": 7.85,
}

from limits import THIN_FAIL, THIN_WARN  # noqa: F401  (re-exported)

WALL_SAMPLES = 2000


def weights(volume_mm3):
    return {name: volume_mm3 * rho / 1000 for name, rho in MATERIALS.items()}


def stability(shape, load=None):
    """Does the part stay upright resting on its lowest face (plus an optional load)?"""
    com = shape.Center()
    vol = shape.Volume()
    # The part's own weight matters once it carries a load, so use its real material
    part_material = (load or {}).get("part_material", "PLA")
    part_g = vol * MATERIALS.get(part_material, MATERIALS["PLA"]) / 1000
    cog = np.array([com.x, com.y, com.z])
    total_g = part_g
    if load:
        load_g = load["mass_kg"] * 1000
        p = np.array(load["point"], dtype=float)
        cog = (cog * part_g + p * load_g) / (part_g + load_g)
        total_g += load_g

    poly = shape.toVtkPolyData(0.05, 0.1)
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    z_min = pts[:, 2].min()
    foot = pts[pts[:, 2] < z_min + 0.01][:, :2]
    result = {"cog": cog.tolist(), "total_g": total_g, "resting_z": float(z_min)}

    try:
        hull = ConvexHull(foot)
    except Exception:
        result.update(stable=False, reason="it has no flat base to stand on")
        return result

    # Hull equations: n.x + d <= 0 inside; distance to the nearest edge = -max(n.x + d)
    margin = -float(np.max(hull.equations[:, :2] @ cog[:2] + hull.equations[:, 2]))
    height = cog[2] - z_min
    result["margin_mm"] = margin
    result["stable"] = margin > 0
    if margin > 0 and height > 0:
        result["tilt_deg"] = math.degrees(math.atan2(margin, height))
    return result


def _surface_samples(poly, n, rng):
    tris = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    keep = area > 1e-9
    a, b, c, cross, area = a[keep], b[keep], c[keep], cross[keep], area[keep]
    idx = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    points = a[idx] + r1[:, None] * (b[idx] - a[idx]) + r2[:, None] * (c[idx] - a[idx])
    normals = cross[idx] / area[idx][:, None]
    return points, normals


def wall_thickness(shape, samples=WALL_SAMPLES):
    """Thinnest and typical wall of one shape, with where the thinnest spot is."""
    return _wall_summary([(t, p, None) for t, p in _wall_samples(shape, samples)])


def wall_thickness_parts(named_solids):
    """Walls of each separate part on its own, so air gaps BETWEEN parts
    (a prop just above its motor) are not mistaken for thin walls."""
    total = sum(s.Area() for _, s in named_solids)
    found = []
    for name, solid in named_solids:
        # share the samples by surface area, so small parts still get a fair number
        n = max(200, round(WALL_SAMPLES * solid.Area() / total))
        found += [(t, p, name) for t, p in _wall_samples(solid, n)]
    return _wall_summary(found)


def _wall_summary(found):
    if not found:
        return {"min_mm": None, "thin_share": 0.0, "thin_points": []}
    found.sort(key=lambda f: f[0])
    thick = np.array([f[0] for f in found])
    thin = [(t, p.tolist()) for t, p, _ in found if t < THIN_WARN]
    return {
        "min_mm": float(thick[0]),
        "min_at": found[0][1].tolist(),
        "min_part": found[0][2],
        "typical_mm": float(np.median(thick)),
        "thin_share": len(thin) / len(found),
        "thin_points": thin[:400],
    }


def _wall_samples(shape, samples):
    """Shoot rays inward from random surface points; the distance to the far side is the wall."""
    mesh = shape.toVtkPolyData(0.02, 0.1)
    # Surface triangles only: the mesh also carries edge lines, which rays can "hit"
    # when passing within a whisker of an edge, giving false thin walls.
    poly = vtk.vtkPolyData()
    poly.SetPoints(mesh.GetPoints())
    poly.SetPolys(mesh.GetPolys())
    # vtkCellLocator, not vtkOBBTree: the OBB tree crashes the process on the sliver
    # triangles that appear where many fused tubes cross (e.g. 5D sculptures).
    tree = vtk.vtkCellLocator()
    tree.SetDataSet(poly)
    tree.BuildLocator()
    t_hit, x_hit, pcoords, sub_id = vtk.reference(0.0), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], vtk.reference(0)
    reach = shape.BoundingBox().DiagonalLength

    rng = np.random.default_rng(0)
    points, normals = _surface_samples(poly, samples, rng)

    # Make each normal point into the material, whatever way its triangle faces.
    # One batch inside-test on the mesh; asking the exact CAD solid point by point
    # took ~150 ms per point on complex shapes (5 minutes for a 5D sculpture).
    probes = vtk.vtkPoints()
    probes.SetData(numpy_to_vtk(np.ascontiguousarray(points - normals * 0.02), deep=True))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(probes)
    enclosed = vtk.vtkSelectEnclosedPoints()
    enclosed.SetInputData(cloud)
    enclosed.SetSurfaceData(poly)
    enclosed.SetTolerance(1e-6)
    enclosed.Update()
    inward = np.array([enclosed.IsInside(i) for i in range(len(points))], dtype=bool)
    normals = np.where(inward[:, None], normals, -normals)

    # Unit normal of every mesh triangle, to recognise surfaces a ray only skims
    tris = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:]
    verts = vtk_to_numpy(poly.GetPoints().GetData())
    tri_n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1), 1e-12)[:, None]
    cell_id = vtk.reference(0)

    found = []
    for p, n in zip(points, normals):
        direction = -n
        start = p + direction * 0.01
        far = None
        for _ in range(8):
            if not tree.IntersectWithLine(start, start + direction * reach, 1e-6,
                                          t_hit, x_hit, pcoords, sub_id, cell_id):
                break
            hit = np.array(x_hit)
            # A sample on an edge can send its ray flat along the next face; such
            # grazing "hits" (ray almost parallel to the triangle) are not the far wall.
            if abs(float(np.dot(tri_n[cell_id.get()], direction))) < 0.1:
                start = hit + direction * 0.05
                continue
            far = hit
            break
        if far is not None:
            found.append((float(np.linalg.norm(far - p)), p))
    return found


def overlaps(named_solids):
    """Pairs of separate parts whose volumes intersect (they would collide)."""
    clashes = []
    for i in range(len(named_solids)):
        for j in range(i + 1, len(named_solids)):
            (na, a), (nb, b) = named_solids[i], named_solids[j]
            try:
                v = a.intersect(b).Volume()
            except Exception:
                continue
            if v > 0.01:
                clashes.append({"a": na, "b": nb, "volume_mm3": v})
    return clashes


def run_all(shape, named_solids, load=None):
    vol = shape.Volume()
    return {
        "weights_g": weights(vol),
        "stability": stability(shape, load),
        "walls": wall_thickness_parts(named_solids) if len(named_solids) > 1 else wall_thickness(shape),
        "overlaps": overlaps(named_solids) if len(named_solids) > 1 else [],
    }
