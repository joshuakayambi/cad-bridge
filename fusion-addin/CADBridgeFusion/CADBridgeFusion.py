"""CAD Bridge connection inside Fusion.

Listens on 127.0.0.1 only. Each request carries Python code that runs on Fusion's
main thread (the Fusion API is not thread-safe) with these names available:
  adsk, app, ui, design (active design or None), root (its root component or None),
  new_design(name)  -> (design, root) in a fresh parametric document
  export_step(path, component=None)
  snapshot(path, width=1200, height=800)  - isometric, zoomed to fit
The code may set `result` to anything JSON-friendly; print() output is returned too.
A random token (written next to this file) must accompany every request.
"""
import io
import json
import os
import secrets
import threading
import traceback
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import adsk.core
import adsk.fusion

PORT = 47110
EVENT_ID = "CADBridgeFusionRun"
HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN_FILE = os.path.join(HERE, "token.txt")

_app = None
_server = None
_event = None
_handlers = []
_jobs = {}
_jobs_lock = threading.Lock()


def _design():
    return adsk.fusion.Design.cast(_app.activeProduct)


def new_design(name=None):
    # CAD Bridge models are Z-up; a Y-up document shows them lying on their side
    prefs = _app.preferences.generalPreferences
    prefs.defaultModelingOrientation = adsk.core.DefaultModelingOrientations.ZUpModelingOrientation
    doc = _app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    doc.activate()                  # Fusion's Home page can otherwise stay in front
    design = adsk.fusion.Design.cast(_app.activeProduct)
    design.designType = adsk.fusion.DesignTypes.ParametricDesignType
    if name:
        doc.name = name
    return design, design.rootComponent


def export_step(path, component=None):
    design = _design()
    em = design.exportManager
    opts = em.createSTEPExportOptions(path, component or design.rootComponent)
    if not em.execute(opts):
        raise RuntimeError("Fusion could not export the STEP file.")
    return path


def snapshot(path, width=1200, height=800):
    vp = _app.activeViewport
    if vp is None and _app.activeDocument:       # Home page in front: show the design
        _app.activeDocument.activate()
        adsk.doEvents()
        vp = _app.activeViewport
    if vp is None:
        raise RuntimeError("No design is showing in Fusion, so there is nothing to photograph.")
    cam = vp.camera
    cam.viewOrientation = adsk.core.ViewOrientations.IsoTopRightViewOrientation
    cam.isFitView = True
    vp.camera = cam
    vp.fit()
    adsk.doEvents()
    if not vp.saveAsImageFile(path, width, height):
        raise RuntimeError("Fusion could not save the picture.")
    return path


def _run(code):
    design = _design()
    scope = {
        "adsk": adsk, "app": _app, "ui": _app.userInterface,
        "design": design, "root": design.rootComponent if design else None,
        "new_design": new_design, "export_step": export_step, "snapshot": snapshot,
    }
    out = io.StringIO()
    try:
        with redirect_stdout(out):
            exec(compile(code, "<cad-bridge>", "exec"), scope)
        res = scope.get("result")
        try:
            json.dumps(res)
        except TypeError:
            res = repr(res)
        return {"ok": True, "result": res, "output": out.getvalue()}
    except Exception:
        return {"ok": False, "error": traceback.format_exc(limit=4), "output": out.getvalue()}


class _RunHandler(adsk.core.CustomEventHandler):
    def notify(self, args):
        job_id = args.additionalInfo
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None:
            return
        job["reply"] = _run(job["code"])
        job["done"].set()


class _Http(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorised(self):
        return secrets.compare_digest(self.headers.get("X-CAD-Bridge-Token", ""), _token)

    def do_GET(self):
        if not self._authorised():
            return self._send(403, {"ok": False, "error": "bad token"})
        design = _design()
        self._send(200, {"ok": True, "fusion": _app.version,
                         "document": _app.activeDocument.name if _app.activeDocument else None,
                         "has_design": design is not None})

    def do_POST(self):
        if not self._authorised():
            return self._send(403, {"ok": False, "error": "bad token"})
        length = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
            code = req["code"]
            timeout = float(req.get("timeout", 300))
        except Exception:
            return self._send(400, {"ok": False, "error": "send JSON like {\"code\": \"...\"}"})
        job_id = secrets.token_hex(8)
        job = {"code": code, "done": threading.Event(), "reply": None}
        with _jobs_lock:
            _jobs[job_id] = job
        try:
            _app.fireCustomEvent(EVENT_ID, job_id)
            if not job["done"].wait(timeout):
                return self._send(504, {"ok": False, "error": f"Fusion did not finish within {timeout:.0f} s "
                                                               "(is a dialog open in Fusion?)"})
            self._send(200, job["reply"])
        finally:
            with _jobs_lock:
                _jobs.pop(job_id, None)


_token = ""


def run(context):
    global _app, _server, _event, _token
    try:
        _app = adsk.core.Application.get()
        _token = secrets.token_hex(16)
        with open(TOKEN_FILE, "w") as f:
            f.write(_token)
        _event = _app.registerCustomEvent(EVENT_ID)
        handler = _RunHandler()
        _event.add(handler)
        _handlers.append(handler)
        _server = ThreadingHTTPServer(("127.0.0.1", PORT), _Http)
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    except Exception:
        if _app:
            _app.userInterface.messageBox("CAD Bridge add-in failed to start:\n" + traceback.format_exc())


def stop(context):
    global _server
    try:
        if _server:
            _server.shutdown()
            _server.server_close()
            _server = None
        if _event:
            for h in _handlers:
                _event.remove(h)
            _app.unregisterCustomEvent(EVENT_ID)
        if os.path.exists(TOKEN_FILE):
            os.remove(TOKEN_FILE)
    except Exception:
        pass
