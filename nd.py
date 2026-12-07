"""Step 7: 4D and 5D shapes. Build a polytope in n dimensions, rotate it, and project it
down to 3D (perspective, last axis first: 5D -> 4D -> 3D), as Linework CAD does.

The 3D "shadow" can be animated (spinning through the extra dimensions) or turned into
a printable sculpture of tubes and balls.
"""
import itertools
import math

import numpy as np

AXES = "xyzwv"

SHAPES = {
    # name: (dimensions, description)
    "tesseract": (4, "4D cube: 16 corners, 32 edges"),
    "cell5": (4, "4D simplex (5-cell): 5 corners, 10 edges"),
    "cell16": (4, "4D cross-polytope (16-cell): 8 corners, 24 edges"),
    "cell24": (4, "24-cell, unique to 4D: 24 corners, 96 edges"),
    "penteract": (5, "5D cube: 32 corners, 80 edges"),
    "simplex5": (5, "5D simplex: 6 corners, 15 edges"),
    "cross5": (5, "5D cross-polytope (5-orthoplex): 10 corners, 40 edges"),
}


class NDError(ValueError):
    pass


def _cube(n):
    verts = np.array(list(itertools.product((-1, 1), repeat=n)), float)
    edges = [(i, j) for i, j in itertools.combinations(range(len(verts)), 2)
             if np.sum(verts[i] != verts[j]) == 1]
    return verts, edges


def _simplex(n):
    # Corners of the standard simplex in n+1 dimensions, centred, then expressed in
    # an orthonormal basis of the n-dimensional hyperplane they lie in.
    pts = np.eye(n + 1) - 1 / (n + 1)
    q, _ = np.linalg.qr(pts.T)
    verts = pts @ q[:, :n]
    return verts, list(itertools.combinations(range(n + 1), 2))


def _cross(n):
    verts = np.vstack([np.eye(n), -np.eye(n)])
    edges = [(i, j) for i, j in itertools.combinations(range(2 * n), 2) if j != i + n]
    return verts, edges


def _cell24():
    verts = set()
    for pos in itertools.combinations(range(4), 2):
        for signs in itertools.product((-1, 1), repeat=2):
            v = [0, 0, 0, 0]
            v[pos[0]], v[pos[1]] = signs
            verts.add(tuple(v))
    verts = np.array(sorted(verts), float)
    edges = [(i, j) for i, j in itertools.combinations(range(len(verts)), 2)
             if abs(np.linalg.norm(verts[i] - verts[j]) - math.sqrt(2)) < 1e-9]
    return verts, edges


def polytope(name):
    if name not in SHAPES:
        raise NDError(f"Unknown shape '{name}'. Choose from: {', '.join(SHAPES)}.")
    n = SHAPES[name][0]
    verts, edges = {
        "tesseract": lambda: _cube(4), "penteract": lambda: _cube(5),
        "cell5": lambda: _simplex(4), "simplex5": lambda: _simplex(5),
        "cell16": lambda: _cross(4), "cross5": lambda: _cross(5),
        "cell24": _cell24,
    }[name]()
    verts = verts / np.linalg.norm(verts, axis=1).max()        # circumradius 1
    return verts, edges, n


def rotation(n, angles):
    """angles: {"xw": 30, "yv": 20, ...} in degrees, applied in the order given."""
    r = np.eye(n)
    for plane, deg in angles.items():
        if len(plane) != 2 or any(a not in AXES[:n] for a in plane) or plane[0] == plane[1]:
            raise NDError(f"Bad rotation plane '{plane}'. Use two of {AXES[:n]}, e.g. 'xw'.")
        i, j = AXES.index(plane[0]), AXES.index(plane[1])
        t = math.radians(deg)
        g = np.eye(n)
        g[i, i] = g[j, j] = math.cos(t)
        g[i, j], g[j, i] = -math.sin(t), math.sin(t)
        r = g @ r
    return r


def project(points, perspective=True, distance=3.0):
    """Drop dimensions one at a time (last axis first) down to 3D.

    Returns the 3D points and the highest-dimension coordinate of each point
    (used to colour edges by "depth" in the extra dimension)."""
    tint = points[:, -1].copy()
    p = points
    while p.shape[1] > 3:
        if perspective:
            scale = distance / (distance - p[:, -1])
            p = p[:, :-1] * scale[:, None]
        else:
            p = p[:, :-1]
    return p, tint


def shadow(name, angles, perspective=True):
    verts, edges, n = polytope(name)
    pts3, tint = project(verts @ rotation(n, angles).T, perspective)
    return pts3, edges, tint, n


def sculpture_code(name, angles, size_mm, strut_mm, perspective=True):
    """CadQuery code for a printable tube-and-ball model of the 3D shadow."""
    pts3, edges, _, _ = shadow(name, angles, perspective)
    pts3 = pts3 - (pts3.max(axis=0) + pts3.min(axis=0)) / 2
    pts3 *= size_mm / (pts3.max(axis=0) - pts3.min(axis=0)).max()

    # Flat projections can land corners and edges exactly on top of each other, and the
    # CAD engine cannot fuse tubes that coincide like that. Merge corners that meet,
    # drop repeated edges, and drop edges that lie along another edge.
    merged, remap = [], {}
    for i, p in enumerate(pts3):
        for k, q in enumerate(merged):
            if np.linalg.norm(p - q) < 1e-6:
                remap[i] = k
                break
        else:
            remap[i] = len(merged)
            merged.append(p)
    pts3 = np.array(merged)
    unique = {tuple(sorted((remap[i], remap[j]))) for i, j in edges if remap[i] != remap[j]}
    used = []
    for i, j in sorted(unique, key=lambda e: -np.linalg.norm(pts3[e[0]] - pts3[e[1]])):
        a, b = pts3[i], pts3[j]
        covered = False
        for k, l in used:                     # inside a longer, parallel edge already kept?
            c, d = pts3[k], pts3[l]
            u = (d - c) / np.linalg.norm(d - c)
            if all(np.linalg.norm(np.cross(p - c, u)) < 1e-6 and -1e-6 <= np.dot(p - c, u) <= np.linalg.norm(d - c) + 1e-6
                   for p in (a, b)):
                covered = True
                break
        if not covered:
            used.append((i, j))
    pts_txt = ",\n    ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in pts3)
    return f'''# {name} ({SHAPES[name][1]}) projected to 3D.
# Rotation {angles}, {"perspective" if perspective else "orthographic"} projection.
size = {size_mm}          # overall size, mm
strut = {strut_mm}         # tube diameter, mm
ball = strut * 1.6     # corner ball diameter, mm

points = [
    {pts_txt},
]
edges = {used}

pieces = [cq.Solid.makeSphere(ball / 2, cq.Vector(*p), angleDegrees1=-90, angleDegrees2=90)
          for p in points]
for i, j in edges:
    a, b = cq.Vector(*points[i]), cq.Vector(*points[j])
    pieces.append(cq.Solid.makeCylinder(strut / 2, (b - a).Length, a, (b - a).normalized()))
fused = pieces[0].fuse(*pieces[1:]).clean()
if not fused.isValid():
    fused = fused.fix()          # repair tiny gaps where tubes cross at shallow angles
result = cq.Workplane("XY").add(fused)
'''
