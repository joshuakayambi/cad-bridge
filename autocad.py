"""Step 8a: live AutoCAD control over COM (full AutoCAD on Windows; AutoCAD LT has no COM API).

Usage: python autocad.py <action> [argument]
  status            - is AutoCAD running / installed, which version
  open <dxf>        - open a drawing in AutoCAD
  import <step>     - import a 3D part into the current drawing
  command <text>    - send a command line (or AutoLISP) to the current drawing
Prints a single JSON line with the outcome.
"""
import json
import sys
import winreg
from pathlib import Path

PROGID = "AutoCAD.Application"


def _reg_default(path):
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, path) as key:
            return winreg.QueryValue(key, None)
    except OSError:
        return None


def _versioned(base):
    """'AutoCAD.Application.26', '.23', ... newest first. A new AutoCAD registers its numbered
    ProgID but can leave the plain one pointing at an older, uninstalled release."""
    found = []
    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "") as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            name = winreg.EnumKey(root, i)
            if name.startswith(base + ".") and name[len(base) + 1:].isdigit():
                found.append(name)
    return sorted(found, key=lambda n: int(n.rsplit(".", 1)[1]), reverse=True)


def _installed():
    """The ProgID whose program file really exists. Uninstalled AutoCADs can leave their
    registry entries behind pointing at a deleted acad.exe, so follow the entry to the file."""
    candidates = [PROGID, *_versioned(PROGID), "AutoCADLT.Application", *_versioned("AutoCADLT.Application")]
    for progid in candidates:
        clsid = _reg_default(rf"{progid}\CLSID")
        server = clsid and _reg_default(rf"CLSID\{clsid}\LocalServer32")
        if not server:
            continue
        exe = server.split(" /")[0].strip().strip('"')
        if Path(exe).exists():
            return progid
    return None


def _connect(progid, start):
    import win32com.client

    try:
        return win32com.client.GetActiveObject(progid), False
    except Exception:
        if not start:
            return None, False
    acad = win32com.client.Dispatch(progid)        # launches AutoCAD (can take a minute)
    acad.Visible = True
    return acad, True


def _lisp_path(path):
    return path.replace("\\", "/")


def main():
    action = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else ""
    installed = _installed()
    if installed is None:
        print(json.dumps({"ok": False, "error": "AutoCAD is not installed on this computer. The DXF and STEP "
                          "files still work: open them in AutoCAD once it is installed."}))
        return
    if installed.startswith("AutoCADLT.Application"):
        print(json.dumps({"ok": False, "error": "Only AutoCAD LT is installed. LT cannot be controlled by other "
                          "programs, so open the DXF/STEP files manually (File > Open)."}))
        return

    try:
        acad, started = _connect(installed, start=action != "status")
        if acad is None:
            print(json.dumps({"ok": True, "running": False, "installed": True,
                              "message": "AutoCAD is installed but not running."}))
            return
        if action == "status":
            docs = acad.Documents
            print(json.dumps({"ok": True, "running": True, "version": acad.Version, "name": acad.Name,
                              "open_drawings": [docs.Item(i).Name for i in range(docs.Count)],
                              "active": acad.ActiveDocument.Name if docs.Count else None}))
        elif action == "open":
            doc = acad.Documents.Open(arg)
            print(json.dumps({"ok": True, "started": started, "opened": doc.Name}))
        elif action == "import":
            doc = acad.ActiveDocument if acad.Documents.Count else acad.Documents.Add()
            # FILEDIA 0 makes IMPORT take the file name on the command line instead of a dialog
            doc.SendCommand(f'(progn (setvar "FILEDIA" 0) (command "_.IMPORT" "{_lisp_path(arg)}") '
                            f'(setvar "FILEDIA" 1) (command "_.ZOOM" "_E") (princ)) ')
            print(json.dumps({"ok": True, "started": started, "imported_into": doc.Name}))
        elif action == "command":
            doc = acad.ActiveDocument if acad.Documents.Count else acad.Documents.Add()
            doc.SendCommand(arg if arg.endswith(("\n", " ")) else arg + "\n")
            print(json.dumps({"ok": True, "started": started, "sent_to": doc.Name}))
        else:
            print(json.dumps({"ok": False, "error": f"Unknown action '{action}'."}))
    except Exception as err:
        print(json.dumps({"ok": False, "error": f"AutoCAD did not accept the request: {err}. If a dialog or "
                          f"command is open in AutoCAD, press Esc there and try again."}))


if __name__ == "__main__":
    main()
