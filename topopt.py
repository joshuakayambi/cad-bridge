"""Step 10: generative design by topology optimisation (SIMP).

The design space is filled with cubes (the same 8-node elements as strength.py). Each
cube gets a density between 0 (empty) and 1 (solid). Repeatedly: simulate the loads,
work out how much each cube stiffens the part, and move material from cubes that do
little to cubes that do a lot, until only the load paths are left. "keep" regions are
always solid, "avoid" regions always empty. Units: mm, N, MPa.
"""
import time

import numpy as np
import vtk
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree
from vtk.util.numpy_support import numpy_to_vtk

from strength import MATERIALS, OFFSETS, StrengthError, _d_matrix, _element_stiffness, _region

TARGET_ELEMENTS = 30000
MAX_ELEMENTS = 45000     # 32k cubes used about 1.8 GB for the solver; this laptop has 7.8 GB
PENALTY = 3.0            # SIMP penalty: half-dense cubes are made weak, so the answer turns solid/empty
E_MIN = 1e-6             # stiffness of an "empty" cube, relative to solid, so the maths stays solvable
MOVE = 0.2               # most a cube's density may change per round
UPSAMPLE = 3             # surface is cleaned up on a grid this many times finer than the cubes
MIN_FEATURE_MM = 1.2
AVOID_CLEAR_MM = 0.6     # grown material stays this far from avoid regions    # features thinner than this are trimmed off the final surface
SMOOTH_CUBES = 0.6      # blur of the density field before the surface is made
AVOID_MARGIN = 0.75     # final surface keeps this many cubes clear of avoid regions
SIMPLIFY_MM = 0.1       # final mesh may deviate this much from the smooth surface
STALE_STEPS = 25        # re-factorise the guiding solver once a solve needs more steps than this
SYMMETRIES = ("x", "y", "diagonal")


class TopOptError(StrengthError):
    pass


def _inside(shape, points):
    if shape is None or len(points) == 0:
        return np.zeros(len(points), bool)
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    sel = vtk.vtkSelectEnclosedPoints()
    sel.SetInputData(cloud)
    sel.SetSurfaceData(shape.toVtkPolyData(0.02, 0.1))
    sel.SetTolerance(1e-6)
    sel.Update()
    return np.array([sel.IsInside(i) for i in range(len(points))], dtype=bool)


def _grid(space, keep, cell_mm):
    boxes = [s.BoundingBox() for s in (space, keep) if s is not None]
    lo = np.array([min(b.xmin for b in boxes), min(b.ymin for b in boxes), min(b.zmin for b in boxes)])
    hi = np.array([max(b.xmax for b in boxes), max(b.ymax for b in boxes), max(b.zmax for b in boxes)])
    lengths = hi - lo
    if cell_mm is None:
        cell_mm = (np.prod(lengths) / TARGET_ELEMENTS) ** (1 / 3)
    dims = np.maximum(np.round(lengths / cell_mm).astype(int), 1)
    if np.prod(dims) > MAX_ELEMENTS * 3:
        raise TopOptError(f"cell_mm {cell_mm:.2f} gives {np.prod(dims)} cubes - too many for this laptop; use bigger cells.")
    h = lengths / dims
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in dims], indexing="ij")
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    return lo, dims, h, idx, lo + (idx + 0.5) * h


def _symmetry_groups(idx, dims, h, names):
    """Cubes that mirror onto each other share one density, so the result is symmetric."""
    for n in names:
        if n not in SYMMETRIES:
            raise TopOptError(f"Unknown symmetry '{n}'. Use any of {list(SYMMETRIES)}.")
    if "diagonal" in names and (dims[0] != dims[1] or abs(h[0] - h[1]) > 1e-6 * h[0]):
        raise TopOptError("Diagonal symmetry needs a square design space (same x and y size).")
    variants = [idx]
    for n in names:
        new = []
        for v in variants:
            w = v.copy()
            if n == "x":
                w[:, 0] = dims[0] - 1 - w[:, 0]
            elif n == "y":
                w[:, 1] = dims[1] - 1 - w[:, 1]
            else:
                w[:, [0, 1]] = w[:, [1, 0]]
            new.append(w)
        variants += new
    keys = np.stack([v[:, 0] + dims[0] * (v[:, 1] + dims[1] * v[:, 2]) for v in variants], axis=1)
    _, group = np.unique(keys.min(axis=1), return_inverse=True)
    return group


def optimise(space, keep, avoid, spec, progress=None):
    """Returns the density of every grid cube plus what is needed to turn it into a shape."""
    material = spec.get("material", "PLA")
    if material not in MATERIALS:
        raise TopOptError(f"Unknown material '{material}'. Use one of {list(MATERIALS)}.")
    e_mod, strength, nu = MATERIALS[material]
    volfrac = float(spec.get("volume_fraction", 0.3))
    if not 0.01 <= volfrac <= 0.9:
        raise TopOptError("volume_fraction must be between 0.01 and 0.9 (the share of the design space to fill).")
    max_iter = int(spec.get("iterations", 60))

    origin, dims, h, idx, centres = _grid(space, keep, spec.get("cell_mm"))
    in_space = _inside(space, centres)
    in_keep = _inside(keep, centres)
    in_avoid = _inside(avoid, centres)
    active = (in_space | in_keep) & ~in_avoid
    idx, centres, in_keep = idx[active], centres[active], in_keep[active]
    ne = len(idx)
    if ne < 50:
        raise TopOptError("The design space is too small at this cube size.")
    if ne > MAX_ELEMENTS:
        raise TopOptError(f"{ne} cubes is too many for this laptop; set a bigger cell_mm.")
    design = ~in_keep

    # mesh: nodes shared between neighbouring cubes
    nx1, ny1 = dims[0] + 1, dims[1] + 1
    corner = idx[:, None, :] + OFFSETS[None, :, :]
    grid_ids = corner[..., 0] + nx1 * (corner[..., 1] + ny1 * corner[..., 2])
    used, enodes = np.unique(grid_ids, return_inverse=True)
    enodes = enodes.reshape(ne, 8)
    nn = len(used)
    edofs = (enodes[:, :, None] * 3 + np.arange(3)).reshape(ne, 24)
    ke, _ = _element_stiffness(h, _d_matrix(e_mod, nu))

    # fixed supports
    fixed_specs = spec.get("fixed") or []
    if isinstance(fixed_specs, dict):
        fixed_specs = [fixed_specs]
    if not fixed_specs:
        raise TopOptError("Say where the part is held ('fixed'), e.g. [{'box': [[x0,y0,z0],[x1,y1,z1]]}].")
    fixed_nodes = set()
    for fs in fixed_specs:
        sel = _region(fs, idx, centres, h)
        if len(sel) == 0:
            raise TopOptError(f"The fixed region {fs} does not touch the design.")
        fixed_nodes.update(enodes[sel].ravel().tolist())
    fixed = np.zeros(3 * nn, bool)
    fixed[(np.array(sorted(fixed_nodes))[:, None] * 3 + np.arange(3)).ravel()] = True
    free = np.where(~fixed)[0]
    free_pos = -np.ones(3 * nn, int)
    free_pos[free] = np.arange(len(free))

    # load cases: the design must be stiff for all of them
    cases = spec.get("load_cases") or ([spec["loads"]] if spec.get("loads") else [])
    if not cases:
        raise TopOptError("Give 'loads' (one case) or 'load_cases' (a list of cases, each a list of loads).")
    forces = []
    for case in cases:
        f = np.zeros(3 * nn)
        for ls in case:
            sel = _region(ls, idx, centres, h)
            if len(sel) == 0:
                raise TopOptError(f"The load region {ls} does not touch the design.")
            nodes = np.unique(enodes[sel].ravel())
            force = np.array(ls["force_N"], float)
            for a in range(3):
                np.add.at(f, nodes * 3 + a, force[a] / len(nodes))
        if not np.any(f[free]):
            raise TopOptError("A load case has no force (or it all lands on fixed cubes).")
        forces.append(f[free])

    # stiffness pattern built once; each round only the values change
    rows = np.repeat(edofs, 24, axis=1).ravel()
    cols = np.tile(edofs, (1, 24)).ravel()
    keepmask = (free_pos[rows] >= 0) & (free_pos[cols] >= 0)
    r, c = free_pos[rows[keepmask]], free_pos[cols[keepmask]]
    entry_elem = np.repeat(np.arange(ne), 576)[keepmask]
    entry_ke = np.tile(ke.ravel(), ne)[keepmask]
    del rows, cols
    nf = len(free)
    keys = r.astype(np.int64) * nf + c
    del r, c
    ukeys, inverse = np.unique(keys, return_inverse=True)
    del keys
    k_rows, k_cols = (ukeys // nf).astype(np.int32), (ukeys % nf).astype(np.int32)
    indptr = np.searchsorted(k_rows, np.arange(nf + 1)).astype(np.int32)

    # density filter: each cube's density is a weighted average of its neighbours, which
    # stops chequerboards and sets the thinnest member to about two cubes
    rmin = float(spec.get("min_member_mm", 2.2 * h.max()))
    tree = cKDTree(centres)
    pairs = tree.query_pairs(rmin, output_type="ndarray")
    dist = np.linalg.norm(centres[pairs[:, 0]] - centres[pairs[:, 1]], axis=1)
    w = rmin - dist
    hf = coo_matrix((np.concatenate([w, w, np.full(ne, rmin)]),
                     (np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(ne)]),
                      np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(ne)]))), shape=(ne, ne)).tocsr()
    hs = np.asarray(hf.sum(axis=1)).ravel()

    group = _symmetry_groups(idx, dims, h, spec.get("symmetry") or [])
    group_size = np.bincount(group)

    def symmetrise(v):
        return (np.bincount(group, weights=v) / group_size)[group]

    x = np.where(design, volfrac, 1.0)
    target = volfrac * design.sum()
    us = [np.zeros(nf) for _ in forces]
    history = []
    t0 = time.time()
    lu, stale, factorisations = None, True, 0

    def factorise(k):
        nonlocal lu, factorisations
        lu = None                                       # free the old one first (they are large)
        lu = splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        factorisations += 1

    def counted_cg(k, f, x0, precond):
        steps = [0]
        u, info = cg(k, f, x0=x0, rtol=1e-6, maxiter=200, M=precond,
                     callback=lambda _: steps.__setitem__(0, steps[0] + 1))
        return u, info, steps[0]

    for it in range(1, max_iter + 1):
        xp = np.where(design, (hf @ x) / hs, 1.0)
        stiff = E_MIN + xp ** PENALTY * (1 - E_MIN)
        k = csr_matrix((np.bincount(inverse, weights=entry_ke * stiff[entry_elem]), k_cols, indptr), shape=(nf, nf))
        # The exact factorisation of an earlier round guides the iterative solver; densities
        # change little between rounds, so it stays a good guide and is only redone when stale.
        if stale:
            factorise(k)
            stale = False
        precond = LinearOperator(k.shape, matvec=lu.solve)
        compliance, dc = 0.0, np.zeros(ne)
        for n, f in enumerate(forces):
            u, info, steps = counted_cg(k, f, us[n], precond)
            if info != 0:                               # guide too far out of date: redo it now
                factorise(k)
                precond = LinearOperator(k.shape, matvec=lu.solve)
                u, info, steps = counted_cg(k, f, us[n], precond)
            stale = stale or steps > STALE_STEPS
            us[n] = u
            uf = np.zeros(3 * nn)
            uf[free] = u
            ue = uf[edofs]
            energy = np.einsum("ij,jk,ik->i", ue, ke, ue)
            compliance += float(f @ u)
            dc -= PENALTY * xp ** (PENALTY - 1) * (1 - E_MIN) * energy
        # back through the filter, symmetrise, then the optimality-criteria update. Keep cubes
        # are always solid (not filtered), so they add nothing to either sensitivity.
        dc = hf.T @ np.where(design, dc / hs, 0.0)
        dv = hf.T @ np.where(design, 1 / hs, 0.0)
        dc, dv = symmetrise(dc), symmetrise(dv)
        dc = np.minimum(dc, -1e-30)
        lo_l, hi_l = 1e-12, 1e12
        while hi_l / lo_l > 1 + 1e-4:
            mid = np.sqrt(lo_l * hi_l)
            xn = np.clip(x * np.sqrt(-dc / (mid * dv)), np.maximum(0.001, x - MOVE), np.minimum(1.0, x + MOVE))
            xn = np.where(design, xn, 1.0)
            if ((hf @ xn) / hs)[design].sum() > target:
                lo_l = mid
            else:
                hi_l = mid
        change = float(np.abs(xn - x).max())
        x = xn
        history.append({"round": it, "compliance": compliance, "change": change, "seconds": time.time() - t0})
        if progress:
            progress(it, max_iter, compliance, change)
        if it >= 10 and change < 0.01:
            break

    xp = np.where(design, (hf @ x) / hs, 1.0)
    return {
        "origin": origin, "dims": dims, "h": h, "idx": idx, "density": xp, "keep": in_keep,
        "history": history, "material": material, "cubes": ne, "cell_mm": h.tolist(),
        "factorisations": factorisations,
        "solid_share": float((xp[design] > 0.5).mean()),
    }


def _level_keeping(values, count, default):
    """The cut-off that leaves `count` of these values above it (kept between 0.2 and 0.8,
    so a smoothed field is never cut where it is mostly blur)."""
    if count <= 0 or count >= len(values):
        return default
    return float(np.clip(np.partition(values, len(values) - count)[len(values) - count], 0.2, 0.8))


def to_mesh(result,keep_mesh=None, avoid_mesh=None, space_mesh=None, avoid_shape=None, iso=0.5):
    """Smooth surface around the solid cubes (marching tetrahedra via manifold3d), trimmed
    to the design space (the surface would otherwise bulge half a cube past its edges and
    leave paper-thin flaps), then the exact keep shape added and the avoid shape cut out.

    With avoid_shape, cubes within about a cube of an avoid region are emptied first
    (except right beside keep regions, so joints stay full strength): the smooth surface
    then clears the avoid region instead of brushing it, which would leave knife-thin skins
    when the exact avoid shape is cut out."""
    import manifold3d as mf
    from scipy.ndimage import (binary_dilation, binary_opening, distance_transform_edt, gaussian_filter,
                               map_coordinates)

    dims, h, origin = result["dims"], result["h"], result["origin"]
    density = np.array(result["density"], float)
    dist = None
    if avoid_shape is not None:
        # triangles only: the edge lines CadQuery adds crash the distance filter
        raw = avoid_shape.toVtkPolyData(0.02, 0.1)
        surface = vtk.vtkPolyData()
        surface.SetPoints(raw.GetPoints())
        surface.SetPolys(raw.GetPolys())
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(surface)
        tri.Update()
        dist = vtk.vtkImplicitPolyDataDistance()
        dist.SetInput(tri.GetOutput())
        centres = origin + (result["idx"] + 0.5) * h
        d = np.array([dist.EvaluateFunction(p) for p in centres])
        keep_grid = np.zeros(tuple(dims), bool)
        ki = result["idx"][np.asarray(result["keep"], bool)]
        keep_grid[ki[:, 0], ki[:, 1], ki[:, 2]] = True
        near_keep = binary_dilation(keep_grid, iterations=1)[tuple(result["idx"].T)]
        density[(d < AVOID_MARGIN * h.max()) & ~near_keep] = 0.0

    grid = np.zeros(tuple(dims + 2))                   # one empty layer all round closes the surface
    i, j, k = (result["idx"] + 1).T
    grid[i, j, k] = density
    # a light blur closes pin-holes and paper-thin shells left by half-dense cubes; cubes
    # outside the design (avoid regions, beyond the space) are then emptied again, or the
    # blur would creep the surface up against avoid walls and leave a film when they are cut
    active = np.zeros_like(grid, bool)
    active[i, j, k] = True
    # Blurring against the empty cubes outside would shave the outer faces inward (thin
    # slabs lost up to a quarter of their material), so first copy each edge cube's density
    # outward, blur, then empty the outside again: faces stay where the design puts them.
    _, nearest = distance_transform_edt(~active, return_indices=True)
    raw = grid
    grid = gaussian_filter(grid[tuple(nearest)], SMOOTH_CUBES) * active
    start = origin - 0.5 * h                            # grid[0] is the centre of the empty cube just outside

    # On a finer grid, open the solid (erode then grow back) to cut off anything thinner than
    # about MIN_FEATURE_MM - e.g. the knife-edge flange tips the optimiser makes on I-beam
    # arms - then blur slightly so the surface comes out smooth.
    fine_h = h / UPSAMPLE
    fine_start = start - h / 2 + fine_h / 2            # centre of the first fine cell
    coords = [(np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in grid.shape]
    gi = np.meshgrid(*coords, indexing="ij")
    fine_active = map_coordinates(active.astype(float), gi, order=0, mode="constant") > 0.5
    # Smoothing rounds thin members down, so cut the smoothed field where it keeps exactly
    # as much material as the unsmoothed design had (instead of at a fixed 50%).
    target = int((fine_active & (map_coordinates(raw, gi, order=1, mode="constant") > iso)).sum())
    smooth = map_coordinates(grid, gi, order=1, mode="constant")
    fine = fine_active & (smooth > _level_keeping(smooth[fine_active], target, iso))
    reach = max(1, int(np.ceil(MIN_FEATURE_MM / 2 / fine_h.min() - 1e-9)))   # round up: never thinner than asked
    ball = np.linalg.norm(np.mgrid[-reach:reach + 1, -reach:reach + 1, -reach:reach + 1], axis=0) <= reach + 0.01
    fine = binary_opening(fine, structure=ball)
    if dist is not None:
        # keep the grown material clear of every avoid region (the exact keep shape is
        # added back afterwards, so joints keep their full strength)
        solid = np.argwhere(fine)
        pts = vtk.vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(fine_start + solid * fine_h), deep=True))
        values = vtk.vtkDoubleArray()
        dist.FunctionValue(pts.GetData(), values)
        clear = np.array([values.GetValue(n) for n in range(values.GetNumberOfTuples())]) >= AVOID_CLEAR_MM
        fine[tuple(solid[~clear].T)] = False
    field = gaussian_filter(fine.astype(float), 1.0)
    level = _level_keeping(field.ravel(), int(fine.sum()), 0.5)    # again keep the volume

    def density_at(x, y, z):
        q = (np.array((x, y, z)) - fine_start) / fine_h
        return float(map_coordinates(field, q.reshape(3, 1), order=1, mode="constant")[0]) - level

    lo, hi = origin - h, origin + h * dims + h
    shape = mf.Manifold.level_set(density_at, [*lo, *hi], float(fine_h.min()), 0.0)
    region = None
    if space_mesh is not None:
        region = space_mesh + keep_mesh if keep_mesh is not None else space_mesh
        shape = shape ^ region
    # Simplify only the grown material, before the exact keep/avoid shapes go in: simplifying
    # may move points by up to SIMPLIFY_MM, which would nudge exact faces and leave fins.
    shape = shape.simplify(SIMPLIFY_MM)
    if region is not None:
        shape = shape ^ region
    if keep_mesh is not None:
        shape = shape + keep_mesh
    if avoid_mesh is not None:
        shape = shape - avoid_mesh
    return shape


def tidy(shape):
    """Merge points closer than 0.001 mm, which removes the near-zero-area sliver triangles
    the surface snapping leaves; OCC cannot make a valid solid with them. Keeps the
    original if the tidied mesh would not be watertight."""
    import manifold3d as mf
    from vtk.util.numpy_support import vtk_to_numpy

    mesh = shape.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    t = np.asarray(mesh.tri_verts).astype(np.int64)
    poly = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(v), deep=True))
    poly.SetPoints(pts)
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtk(np.arange(0, 3 * len(t) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtk(np.ascontiguousarray(t.ravel()), deep=True))
    poly.SetPolys(cells)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(1e-3)
    clean.ConvertPolysToLinesOff()
    clean.ConvertLinesToPointsOff()
    clean.Update()
    out = clean.GetOutput()
    faces = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    verts = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32)
    tidied = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces.astype(np.uint32)))
    if tidied.status() != mf.Error.NoError or tidied.is_empty():
        return shape
    return tidied


def save_stl(shape, path):
    """Binary STL of a manifold3d shape."""
    mesh = shape.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("a", "<f4", 3), ("b", "<f4", 3), ("c", "<f4", 3), ("attr", "<u2")])
    rec["n"], rec["a"], rec["b"], rec["c"] = n, a, b, c
    with open(path, "wb") as fh:
        fh.write(b"CAD Bridge generative design".ljust(80, b" "))
        fh.write(np.uint32(len(t)).tobytes())
        fh.write(rec.tobytes())


def stl_to_cq(path):
    """A closed STL as a CadQuery solid, so the usual checks can run on it."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.StlAPI import StlAPI_Reader
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Shape

    raw = TopoDS_Shape()
    if not StlAPI_Reader().Read(raw, str(path)):
        raise TopOptError(f"Could not read {path}.")
    sewing = BRepBuilderAPI_Sewing(1e-4)          # the reader gives loose triangles: stitch them
    sewing.Add(raw)
    sewing.Perform()
    maker = BRepBuilderAPI_MakeSolid()
    explorer = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    while explorer.More():
        maker.Add(TopoDS.Shell_s(explorer.Current()))
        explorer.Next()
    fix = ShapeFix_Solid(maker.Solid())
    fix.Perform()
    solid = cq.Solid(fix.Solid())
    if solid.Volume() < 0:                       # inside-out shell: flip it
        solid = cq.Solid(solid.wrapped.Reversed())
    return solid


def cq_to_manifold(shape):
    """Watertight triangle mesh of a CadQuery shape, for exact boolean operations."""
    import manifold3d as mf
    from vtk.util.numpy_support import vtk_to_numpy

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(shape.toVtkPolyData(0.01, 0.1))
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.SetTolerance(1e-7)
    clean.Update()
    poly = clean.GetOutput()
    verts = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
    faces = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)[:, 1:].astype(np.uint32)
    m = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces))
    if m.status() != mf.Error.NoError:
        raise TopOptError(f"Could not make a closed mesh of a keep/avoid shape ({m.status()}).")
    return m
