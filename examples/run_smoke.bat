@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and install CUDA PyTorch plus this project as described in README.md.
  exit /b 1
)
".venv\Scripts\python.exe" -m growlab.doctor --device cuda
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m growlab.suite --tier smoke --tasks recall --device cuda --out runs/smoke-windows --hours 0.1 --execute --resume
exit /b %errorlevel%
