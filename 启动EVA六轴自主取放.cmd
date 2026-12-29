@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "TEMP=%CD%\.cache\eva_pick\tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%TEMP%" exit /b 1
if not exist ".venv\Scripts\python.exe" goto offline
".venv\Scripts\python.exe" -B -m eva_pick.live %*
if errorlevel 1 goto offline
exit /b 0
:offline
echo Python simulation runtime unavailable. Opening recorded runs.
start "" "%CD%\src\frontend\public\experiments\pick\index.html"
exit /b 0
