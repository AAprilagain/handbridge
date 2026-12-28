@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo HandBridge needs the local .venv. Run uv sync --locked in this folder.
    pause
    popd
    exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "MPLCONFIGDIR=%CD%\artifacts\mpl-cache"
".venv\Scripts\python.exe" -m handbridge --console-launch %*
set "result=%errorlevel%"
popd
exit /b %result%
