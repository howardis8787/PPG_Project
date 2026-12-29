@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "MPLCONFIGDIR=%CD%\.mplconfig"
if not exist ".venv\Scripts\python.exe" goto failed
".venv\Scripts\python.exe" experiment_gui.py
if not errorlevel 1 exit /b 0
:failed
echo Check the error above or run install_windows.bat first.
pause
exit /b 1
