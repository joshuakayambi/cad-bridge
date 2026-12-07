"""Step 9: live Autodesk Fusion control through the CADBridgeFusion add-in.

The add-in (in Fusion's API\\AddIns folder) listens on 127.0.0.1 only and runs Python
on Fusion's main thread. A token it writes at start-up must accompany every request.
Kept free of heavy imports: server.py imports this directly.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

PORT = 47110
ADDIN_DIR = Path(os.environ.get("APPDATA", "")) / "Autodesk" / "Autodesk Fusion 360" / "API" / "AddIns" / "CADBridgeFusion"
TOKEN_FILE = ADDIN_DIR / "token.txt"


class FusionError(Exception):
    pass


def _installed():
    root = Path(os.environ.get("LOCALAPPDATA", "")) / "Autodesk" / "webdeploy" / "production"
    return any(root.glob("*/Fusion360.exe")) if root.exists() else False


def _request(method, body=None, timeout=310):
    if not TOKEN_FILE.exists():
        if not _installed():
            raise FusionError("Fusion is not installed on this computer.")
        if not (ADDIN_DIR / "CADBridgeFusion.py").exists():
            raise FusionError("The CADBridgeFusion add-in is missing from Fusion's AddIns folder.")
        raise FusionError("Fusion is not running, or the CADBridgeFusion add-in has not started "
                          "(start Fusion; the add-in runs on start-up).")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/", data=data, method=method,
                                 headers={"X-CAD-Bridge-Token": TOKEN_FILE.read_text().strip(),
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as err:
        try:
            return json.loads(err.read())
        except Exception:
            raise FusionError(f"Fusion add-in answered HTTP {err.code}.")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
        raise FusionError(f"Could not reach Fusion ({err}). Is Fusion still open?")


def status():
    return _request("GET", timeout=10)


def run(code, timeout=300):
    return _request("POST", {"code": code, "timeout": timeout}, timeout=timeout + 10)
