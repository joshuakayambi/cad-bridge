@echo off
rem CAD Bridge one-click setup: makes a Python environment, installs the
rem libraries, and registers CAD Bridge with Claude Code.
cd /d "%~dp0"

echo Checking for Python 3.14...
py -3.14 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python 3.14 was not found.
    echo Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^),
    echo then run this file again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment...
    py -3.14 -m venv .venv || goto :fail
)

echo Installing libraries ^(about 1 GB download, can take a while^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail

echo Checking the install...
".venv\Scripts\python.exe" -c "import cadquery, vtk, ezdxf, ifcopenshell, manifold3d, scipy, win32com.client, mcp; print('All libraries OK')" || goto :fail

echo Registering CAD Bridge with Claude Code...
call claude mcp remove cad-bridge -s user >nul 2>&1
call claude mcp add cad-bridge -s user -- "%~dp0.venv\Scripts\python.exe" "%~dp0server.py" || goto :fail

echo.
echo Done. Close Claude Code completely and open it again, then type /mcp
echo and check that cad-bridge says "connected".
pause
exit /b 0

:fail
echo.
echo Setup stopped because of the error above. Please open an issue on GitHub with a screenshot of this window.
pause
exit /b 1
