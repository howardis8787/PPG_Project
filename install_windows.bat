@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
for %%V in (3.12 3.11 3.10 3.9) do (
    py -%%V install.py --check >nul 2>&1 && (
        py -%%V install.py
        goto done
    )
)
python install.py --check >nul 2>&1 || goto missing
python install.py
:done
if errorlevel 1 goto failed
pause
exit /b 0
:missing
echo Install Python 3.12 64-bit with Tcl/Tk and Python Launcher from python.org.
:failed
echo Installation failed. Check the error above.
pause
exit /b 1
