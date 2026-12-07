"""Step 4b: strength. Voxel finite-element analysis: will the part snap under load?

The part is filled with small cubes (8-node hex elements), held where it is fixed,
pushed where the loads are, and solved for linear-elastic stress.
Units: mm, N, MPa.
"""
import numpy as np
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk

# Stiffness E (MPa), breaking/yield strength (MPa), Poisson's ratio.
# Plastics use typical 3D-printed values, which are lower than the raw material.
MATERIALS = {
    "PLA": (3000, 40, 0.35),
    "PETG": (2000, 40, 0.38),
    "ABS": (2000, 30, 0.35),
    "Nylon (PA12)": (1500, 45, 0.39),
    "Resin": (2500, 50, 0.35),
    "Carbon fibre plate": (50000, 500, 0.30),
    "Aluminium 6061": (69000, 276, 0.33),
    "Steel": (200000, 250, 0.29),
}

TARGET_ELEMENTS = 25000
MAX_ELEMENTS = 60000
OFFSETS = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
SIDES = {"left": (0, "min"), "right": (0, "max"), "front": (1, "min"),
         "back": (1, "max"), "bottom": (2, "min"), "top": (2, "max")}


class StrengthError(ValueError):
    pass


def _b_matrix(xi, eta, zeta, h):
    """h is the (x, y, z) size of one cell; cells are boxes sized to fit the part exactly."""
    signs = OFFSETS * 2 - 1
    dn = np.empty((8, 3))
    for i, (sx, sy, sz) in enumerate(signs):
        dn[i] = [sx * (1 + sy * eta) * (1 + sz * zeta),
                 sy * (1 + sx * xi) * (1 + sz * zeta),
                 sz * (1 + sx * xi) * (1 + sy * eta)]
    dn *= (1 / 8) * (2 / np.asarray(h))
    b = np.zeros((6, 24))
    for i, (dx, dy, dz) in enumerate(dn):
        c = 3 * i
        b[0, c], b[1, c + 1], b[2, c + 2] = dx, dy, dz
        b[3, c], b[3, c + 1] = dy, dx
        b[4, c + 1], b[4, c + 2] = dz, dy
        b[5, c], b[5, c + 2] = dz, dx
    return b


def _d_matrix(e, nu):
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e / (2 * (1 + nu))
    d = np.zeros((6, 6))
    d[:3, :3] = lam
    d[np.arange(3), np.arange(3)] += 2 * mu
    d[np.arange(3, 6), np.arange(3, 6)] = mu
    return d


def _g_matrix(xi, eta, zeta, h):
    """Strain from the 9 incompatible bending modes (1-xi^2, 1-eta^2, 1-zeta^2 per direction).

    Plain 8-node cubes are far too stiff in bending ("shear locking"); these extra
    internal modes let each cube curve, which fixes it.
    """
    dp = np.diag([-2 * xi, -2 * eta, -2 * zeta] * (2 / np.asarray(h)))
    g = np.zeros((6, 9))
    for m, (dx, dy, dz) in enumerate(dp):
        c = 3 * m
        g[0, c], g[1, c + 1], g[2, c + 2] = dx, dy, dz
        g[3, c], g[3, c + 1] = dy, dx
        g[4, c + 1], g[4, c + 2] = dz, dy
        g[5, c], g[5, c + 2] = dz, dx
    return g


def _element_stiffness(h, d):
    """Condensed 24x24 stiffness, plus the map from nodal to internal-mode displacements."""
    gp = 1 / np.sqrt(3)
    kuu, kua, kaa = np.zeros((24, 24)), np.zeros((24, 9)), np.zeros((9, 9))
    w = np.prod(h) / 8
    for xi in (-gp, gp):
        for eta in (-gp, gp):
            for zeta in (-gp, gp):
                b = _b_matrix(xi, eta, zeta, h)
                g = _g_matrix(xi, eta, zeta, h)
                kuu += b.T @ d @ b * w
                kua += b.T @ d @ g * w
                kaa += g.T @ d @ g * w
    alpha_map = -np.linalg.solve(kaa, kua.T)          # internal modes = alpha_map @ u_e
    return kuu + kua @ alpha_map, alpha_map


def _voxelize(shape, target):
    """Fill the part with cells close to `target` mm, each axis divided evenly so the
    grid matches the part's outer size exactly."""
    bb = shape.BoundingBox()
    origin = np.array([bb.xmin, bb.ymin, bb.zmin])
    lengths = np.array([bb.xlen, bb.ylen, bb.zlen])
    dims = np.maximum(np.round(lengths / target).astype(int), 1)
    h = lengths / dims
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in dims], indexing="ij")
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    centres = origin + (idx + 0.5) * h

    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(centres, deep=True))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    sel = vtk.vtkSelectEnclosedPoints()
    sel.SetInputData(cloud)
    sel.SetSurfaceData(shape.toVtkPolyData(0.05, 0.1))
    sel.SetTolerance(1e-6)
    sel.Update()
    inside = np.array([sel.IsInside(i) for i in range(len(centres))], dtype=bool)
    return origin, dims, h, idx[inside], centres[inside]


def _region(spec, elem_idx, centres, h):
    """Elements selected by {"side": "bottom"} or {"box": [[x0,y0,z0],[x1,y1,z1]]}."""
    if "side" in spec:
        if spec["side"] not in SIDES:
            raise StrengthError(f"Unknown side '{spec['side']}'. Use one of {list(SIDES)}.")
        axis, end = SIDES[spec["side"]]
        layer = elem_idx[:, axis].min() if end == "min" else elem_idx[:, axis].max()
        return np.where(elem_idx[:, axis] == layer)[0]
    if "box" in spec:
        lo, hi = np.array(spec["box"][0], float), np.array(spec["box"][1], float)
        lo, hi = np.minimum(lo, hi) - h / 2, np.maximum(lo, hi) + h / 2
        return np.where(np.all((centres >= lo) & (centres <= hi), axis=1))[0]
    raise StrengthError("Each region needs either 'side' or 'box'.")


def analyse(shape, spec, typical_wall=None):
    material = spec.get("material", "PLA")
    if material not in MATERIALS:
        raise StrengthError(f"Unknown material '{material}'. Use one of {list(MATERIALS)}.")
    e_mod, strength, nu = MATERIALS[material]

    vol = shape.Volume()
    target = (vol / TARGET_ELEMENTS) ** (1 / 3)
    if typical_wall and target > typical_wall / 3:
        target = max(typical_wall / 3, (vol / MAX_ELEMENTS) ** (1 / 3))

    origin, dims, h, elem_idx, centres = _voxelize(shape, target)
    ne = len(elem_idx)
    if ne < 8:
        raise StrengthError("The part is too small or thin to analyse at this resolution.")

    # Global grid node ids for each element, compacted to the nodes actually used
    nx1, ny1 = dims[0] + 1, dims[1] + 1
    corner = elem_idx[:, None, :] + OFFSETS[None, :, :]
    grid_ids = corner[..., 0] + nx1 * (corner[..., 1] + ny1 * corner[..., 2])
    used, enodes = np.unique(grid_ids, return_inverse=True)
    enodes = enodes.reshape(ne, 8)
    nn = len(used)
    node_xyz = origin + np.stack([used % nx1, (used // nx1) % ny1, used // (nx1 * ny1)], axis=1) * h

    edofs = (enodes[:, :, None] * 3 + np.arange(3)).reshape(ne, 24)
    d = _d_matrix(e_mod, nu)
    ke, alpha_map = _element_stiffness(h, d)
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    vals = np.tile(ke.ravel(), ne)
    k = coo_matrix((vals, (rows, cols)), shape=(3 * nn, 3 * nn)).tocsr()
    del rows, cols, vals

    # Boundary nodes: shared by fewer than 8 solid elements
    share = np.bincount(enodes.ravel(), minlength=nn)
    on_surface = share < 8

    fixed_specs = spec.get("fixed") or []
    if isinstance(fixed_specs, dict):
        fixed_specs = [fixed_specs]
    if not fixed_specs:
        raise StrengthError("Say where the part is held ('fixed'), e.g. {'side': 'bottom'}.")
    fixed_nodes = set()
    fixed_elems = set()
    for fs in fixed_specs:
        sel = _region(fs, elem_idx, centres, h)
        if len(sel) == 0:
            raise StrengthError(f"The fixed region {fs} does not touch the part.")
        fixed_elems.update(sel.tolist())
        fixed_nodes.update(enodes[sel].ravel().tolist())

    f = np.zeros(3 * nn)
    load_elems = set()
    total_force = np.zeros(3)
    for ls in spec.get("loads") or []:
        sel = _region(ls, elem_idx, centres, h)
        if len(sel) == 0:
            raise StrengthError(f"The load region {ls} does not touch the part.")
        load_elems.update(sel.tolist())
        nodes = np.unique(enodes[sel].ravel())
        nodes = nodes[on_surface[nodes]] if on_surface[nodes].any() else nodes
        force = np.array(ls["force_N"], float)
        total_force += force
        for a in range(3):
            np.add.at(f, nodes * 3 + a, force[a] / len(nodes))
    if not np.any(f):
        raise StrengthError("Add at least one load with a non-zero 'force_N'.")

    fixed_dofs = (np.array(sorted(fixed_nodes))[:, None] * 3 + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * nn), fixed_dofs)
    kff = k[free][:, free]
    diag = kff.diagonal()
    precond = LinearOperator(kff.shape, matvec=lambda x: x / diag)
    uf, info = cg(kff, f[free], rtol=1e-6, maxiter=20000, M=precond)
    u = np.zeros(3 * nn)
    u[free] = uf

    # Von Mises stress at each cube's 8 corners; keep the highest. Bending stress
    # peaks at the surface, so the corners catch it where the centre would not.
    ue = u[edofs]
    vm = np.zeros(ne)
    for sx_, sy_, sz_ in OFFSETS * 2 - 1:
        strain_map = _b_matrix(sx_, sy_, sz_, h) + _g_matrix(sx_, sy_, sz_, h) @ alpha_map
        sx, sy, sz, txy, tyz, tzx = ((ue @ strain_map.T) @ d).T
        vm = np.maximum(vm, np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                                    + 3 * (txy ** 2 + tyz ** 2 + tzx ** 2)))

    # Peak stress, ignoring cubes at or next to where the part is clamped or pushed:
    # those spikes come from how the load is applied, not from the design.
    tree = cKDTree(centres)
    bc = sorted(fixed_elems | load_elems)
    near_bc = np.zeros(ne, bool)
    for hit in tree.query_ball_point(centres[bc], r=1.5 * h.max()):
        near_bc[hit] = True
    away = ~near_bc if (~near_bc).sum() > 20 else np.ones(ne, bool)
    pool = vm[away]
    peak = float(np.percentile(pool, 99.9))
    candidates = np.where(away & (vm >= peak))[0]
    worst = int(candidates[np.argmin(vm[candidates])]) if len(candidates) else int(np.argmax(vm))

    disp = np.linalg.norm(u.reshape(-1, 3), axis=1)

    # Clamped cubes cannot move, so they read zero stress; colour them from their
    # free neighbours instead, which is where the real stress is.
    free_elems = np.ones(ne, bool)
    free_elems[sorted(fixed_elems)] = False
    colour_ids = np.where(free_elems)[0]
    colour_tree = cKDTree(centres[colour_ids])

    def colour_fn(points):
        _, nearest = colour_tree.query(points)
        return vm[colour_ids[nearest]]

    colour_fn.detail_mm = float(h.max())

    return {
        "material": material,
        "strength_mpa": strength,
        "peak_mpa": peak,
        "safety_factor": strength / peak if peak > 0 else float("inf"),
        "max_bend_mm": float(disp.max()),
        "bend_at": node_xyz[int(np.argmax(disp))].tolist(),
        "weakest_at": centres[worst].tolist(),
        "total_force_n": total_force.tolist(),
        "cube_size_mm": float(h.mean()),
        "cubes": int(ne),
        "solver_converged": info == 0,
    }, colour_fn
