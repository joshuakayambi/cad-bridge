"""Step 2: the eyes. Render a CadQuery part to a PNG from four angles."""
from pathlib import Path

import cadquery as cq
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

# (label, camera direction) for each of the four panels
VIEWS = [
    ("Isometric", (1, -1, 0.8)),
    ("Top", (0, 0, 1)),
    ("Front", (0, -1, 0)),
    ("Right", (1, 0, 0)),
]

PART_COLOUR = (0.36, 0.56, 0.85)
EDGE_COLOUR = (0.1, 0.1, 0.15)
BACKGROUND = (0.97, 0.97, 0.98)


def _to_shape(part):
    if isinstance(part, cq.Workplane):
        return part.val()
    return part


def _stress_lut(top):
    """Blue (relaxed) -> green -> yellow -> red (at breaking point)."""
    lut = vtk.vtkLookupTable()
    lut.SetRange(0, top)
    lut.SetHueRange(0.66, 0.0)
    lut.SetAboveRangeColor(0.55, 0.0, 0.0, 1.0)
    lut.UseAboveRangeColorOn()
    lut.Build()
    return lut


def _actors(shape, colour_fn=None, colour_max=None):
    outline = shape.toVtkPolyData(0.05, 0.1)
    poly = outline
    if colour_fn is not None:
        # Flat faces have very few mesh points; split them finely so the heat map
        # follows the stress instead of smearing between distant corners.
        detail = getattr(colour_fn, "detail_mm", 1.0)
        fine = vtk.vtkAdaptiveSubdivisionFilter()
        fine.SetInputData(outline)
        fine.SetMaximumEdgeLength(detail)
        fine.SetMaximumNumberOfTriangles(2_000_000)
        fine.Update()
        poly = fine.GetOutput()
        pts = vtk_to_numpy(poly.GetPoints().GetData())
        poly.GetPointData().SetScalars(numpy_to_vtk(colour_fn(pts), deep=True))

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SetFeatureAngle(30)
    normals.SplittingOn()

    body_mapper = vtk.vtkPolyDataMapper()
    body_mapper.SetInputConnection(normals.GetOutputPort())
    body = vtk.vtkActor()
    body.SetMapper(body_mapper)
    if colour_fn is not None:
        body_mapper.SetLookupTable(_stress_lut(colour_max))
        body_mapper.SetScalarRange(0, colour_max)
        body_mapper.ScalarVisibilityOn()
    else:
        body_mapper.ScalarVisibilityOff()
        body.GetProperty().SetColor(PART_COLOUR)
    body.GetProperty().SetSpecular(0.2)

    # Outline the sharp edges so features read clearly in the picture
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(outline)
    edges.BoundaryEdgesOn()
    edges.FeatureEdgesOn()
    edges.SetFeatureAngle(30)
    edges.ManifoldEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.ColoringOff()
    edge_mapper = vtk.vtkPolyDataMapper()
    edge_mapper.SetInputConnection(edges.GetOutputPort())
    edge_mapper.ScalarVisibilityOff()
    edge = vtk.vtkActor()
    edge.SetMapper(edge_mapper)
    edge.GetProperty().SetColor(EDGE_COLOUR)
    edge.GetProperty().SetLineWidth(1.5)

    return body, edge


def _marker_actor(points, radius):
    pts = vtk.vtkPoints()
    for p in points:
        pts.InsertNextPoint(p)
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(radius)
    glyphs = vtk.vtkGlyph3D()
    glyphs.SetInputData(cloud)
    glyphs.SetSourceConnection(sphere.GetOutputPort())
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyphs.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.9, 0.15, 0.15)
    return actor


STATIC_COLOUR = (0.62, 0.64, 0.68)
HIT_COLOUR = (0.88, 0.16, 0.16)


def render_scene(items, png_path, bounds, size=600, caption=None):
    """One isometric view of several parts, each with its own colour.

    items: list of (shape, (r, g, b)). bounds: (centre, radius) kept fixed across
    animation frames so the camera does not jump.
    """
    centre, radius = bounds
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(size, size)
    ren = vtk.vtkRenderer()
    ren.SetBackground(BACKGROUND)
    for shape, colour in items:
        body, edge = _actors(shape)
        body.GetProperty().SetColor(colour)
        ren.AddActor(body)
        ren.AddActor(edge)

    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()
    direction = VIEWS[0][1]
    d = sum(c * c for c in direction) ** 0.5
    cam.SetFocalPoint(centre)
    cam.SetPosition(*(centre[k] + direction[k] / d * radius * 4 for k in range(3)))
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    cam.SetParallelScale(radius * 1.05)

    if caption:
        text = vtk.vtkTextActor()
        text.SetInput(caption)
        text.GetTextProperty().SetColor(0.2, 0.2, 0.25)
        text.GetTextProperty().SetFontSize(15)
        text.SetPosition(10, 10)
        ren.AddActor2D(text)

    window.AddRenderer(ren)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(png_path))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    window.Finalize()
    return Path(png_path)


def render(part, png_path, size=900, markers=None, colour_fn=None, colour_max=None,
           caption=None):
    """Save a 2x2 picture (isometric, top, front, right) of the part.

    markers: optional list of (x, y, z) points drawn as red dots, e.g. thin spots.
    colour_fn: optional function mapping an (n, 3) array of surface points to values,
        drawn as a blue-to-red heat map from 0 to colour_max (dark red above it).
    caption: optional text shown under the isometric view.
    """
    shape = _to_shape(part)
    bb = shape.BoundingBox()
    centre = (bb.center.x, bb.center.y, bb.center.z)
    radius = bb.DiagonalLength / 2

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(size, size)

    for i, (label, direction) in enumerate(VIEWS):
        body, edge = _actors(shape, colour_fn, colour_max)
        ren = vtk.vtkRenderer()
        col, row = i % 2, 1 - i // 2
        ren.SetViewport(col / 2, row / 2, (col + 1) / 2, (row + 1) / 2)
        ren.SetBackground(BACKGROUND)
        ren.AddActor(body)
        ren.AddActor(edge)
        if markers:
            ren.AddActor(_marker_actor(markers, max(radius * 0.015, 0.4)))

        cam = ren.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(centre)
        d = sum(c * c for c in direction) ** 0.5
        cam.SetPosition(*(centre[k] + direction[k] / d * radius * 4 for k in range(3)))
        cam.SetViewUp((0, 1, 0) if label == "Top" else (0, 0, 1))
        ren.ResetCamera()
        cam.SetParallelScale(radius * 1.1)

        text = vtk.vtkTextActor()
        text.SetInput(f"{label}   ({bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm)"
                      if i == 0 else label)
        text.GetTextProperty().SetColor(0.2, 0.2, 0.25)
        text.GetTextProperty().SetFontSize(16)
        text.SetPosition(10, 10)
        ren.AddActor2D(text)
        if caption and i == 0:
            cap = vtk.vtkTextActor()
            cap.SetInput(caption)
            cap.GetTextProperty().SetColor(0.2, 0.2, 0.25)
            cap.GetTextProperty().SetFontSize(14)
            cap.SetPosition(10, size // 2 - 30)
            ren.AddActor2D(cap)

        window.AddRenderer(ren)

    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(png_path))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    window.Finalize()
    return Path(png_path)
