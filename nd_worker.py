"""Animate a 4D/5D shape spinning through its extra dimensions, and write its sculpture code.

Usage: python nd_worker.py <spec_json> <out_dir> <name>
Prints a single JSON line with the outcome.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import vtk
from PIL import Image
from vtk.util.numpy_support import numpy_to_vtk

import nd

FRAMES = 48


def _frame(pts3, edges, tint, png, caption, radius):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(pts3), deep=True))
    lines = vtk.vtkCellArray()
    for i, j in edges:
        lines.InsertNextCell(2)
        lines.InsertCellPoint(i)
        lines.InsertCellPoint(j)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)
    poly.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(tint), deep=True))

    tubes = vtk.vtkTubeFilter()
    tubes.SetInputData(poly)
    tubes.SetRadius(radius * 0.018)
    tubes.SetNumberOfSides(12)
    lut = vtk.vtkLookupTable()
    lut.SetRange(-1, 1)
    lut.SetHueRange(0.62, 0.02)          # blue (near side) -> red (far side) of the extra dimension
    lut.Build()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tubes.GetOutputPort())
    mapper.SetLookupTable(lut)
    mapper.SetScalarRange(-1, 1)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)

    balls = vtk.vtkGlyph3D()
    balls.SetInputData(poly)
    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(radius * 0.03)
    balls.SetSourceConnection(sphere.GetOutputPort())
    balls.SetScaleModeToDataScalingOff()
    ball_mapper = vtk.vtkPolyDataMapper()
    ball_mapper.SetInputConnection(balls.GetOutputPort())
    ball_mapper.SetLookupTable(lut)
    ball_mapper.SetScalarRange(-1, 1)
    ball_actor = vtk.vtkActor()
    ball_actor.SetMapper(ball_mapper)

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.97, 0.97, 0.98)
    ren.AddActor(actor)
    ren.AddActor(ball_actor)
    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetFocalPoint(0, 0, 0)
    cam.SetPosition(radius * 4, -radius * 4, radius * 3)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    cam.SetParallelScale(radius * 1.1)
    text = vtk.vtkTextActor()
    text.SetInput(caption)
    text.GetTextProperty().SetColor(0.2, 0.2, 0.25)
    text.GetTextProperty().SetFontSize(15)
    text.SetPosition(10, 10)
    ren.AddActor2D(text)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetSize(560, 560)
    window.AddRenderer(ren)
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(png))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    window.Finalize()


def main():
    spec, out_dir, name = json.loads(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    try:
        shape = spec["shape"]
        perspective = spec.get("perspective", True)
        _, _, n = nd.polytope(shape)
        # The default must only use axes the shape has: a 4D shape has no 5th (v) axis
        angles = spec.get("rotation") or ({"xw": 25, "yw": 15, "zv": 20, "xv": 10} if n == 5
                                          else {"xw": 25, "yw": 15, "zw": 20})
        spin = spec.get("spin") or (["xw", "yv"] if n == 5 else ["xw"])
        nd.rotation(n, {p: 0 for p in spin})                  # validates the spin planes

        # Fixed camera: size the view to the largest shadow over the whole spin
        frames = []
        for k in range(FRAMES):
            turn = 360 * k / FRAMES
            a = dict(angles)
            for p in spin:
                a[p] = a.get(p, 0) + turn
            frames.append((turn, nd.shadow(shape, a, perspective)))
        radius = max(np.linalg.norm(f[1][0], axis=1).max() for f in frames)

        images = []
        with tempfile.TemporaryDirectory() as tmp:
            for k, (turn, (pts3, edges, tint, _)) in enumerate(frames):
                png = Path(tmp) / f"f{k:03d}.png"
                _frame(pts3, edges, tint, png,
                       f"{shape}: spinning {'+'.join(spin)} planes, {turn:.0f} deg", radius)
                images.append(Image.open(png).convert("RGB"))
        gif = out_dir / f"{name}_spin.gif"
        images[0].save(gif, save_all=True, append_images=images[1:], duration=70, loop=0)

        picks = [0, FRAMES // 8, FRAMES // 4, 3 * FRAMES // 8]
        w, h = images[0].size
        strip = Image.new("RGB", (w * 4, h), "white")
        for i, k in enumerate(picks):
            strip.paste(images[k], (i * w, 0))
        strip_png = out_dir / f"{name}_spin.png"
        strip.save(strip_png)

        code = nd.sculpture_code(shape, angles, spec.get("size_mm", 60), spec.get("strut_mm", 3), perspective)
        verts, edges, _ = nd.polytope(shape)
        print(json.dumps({"ok": True, "dims": n, "corners": len(verts), "edges": len(edges),
                          "description": nd.SHAPES[shape][1], "spin": spin,
                          "gif": str(gif), "png": str(strip_png), "code": code}))
    except nd.NDError as err:
        print(json.dumps({"ok": False, "error": str(err)}))
    except Exception:
        print(json.dumps({"ok": False, "error": traceback.format_exc(limit=3)}))


if __name__ == "__main__":
    main()
