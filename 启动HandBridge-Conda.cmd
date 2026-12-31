@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "MPLCONFIGDIR=%CD%\artifacts\mpl-cache"
if /i "%CONDA_DEFAULT_ENV%"=="handbridge" goto launch
for %%D in ("%CONDA_PREFIX%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3") do (
    if not "%%~D"=="" if exist "%%~D\envs\handbridge\python.exe" (
        set "CONDA_PREFIX=%%~D\envs\handbridge"
        goto launch
    )
)
call conda.bat activate handbridge
if errorlevel 1 goto failed
:launch
if not exist "%CONDA_PREFIX%\python.exe" goto failed
set "PATH=%CONDA_PREFIX%;%CONDA_PREFIX%\Library\bin;%CONDA_PREFIX%\Scripts;%PATH%"
"%CONDA_PREFIX%\python.exe" -m handbridge --console-launch %*
set "result=%errorlevel%"
popd
exit /b %result%
:failed
echo Cannot find the handbridge environment. Open an Anaconda Prompt and activate handbridge.
popd
exit /b 1
