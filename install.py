"""使用啟動腳本選定的 Python，在發行目錄內安裝。"""
import os
import subprocess
import sys
from pathlib import Path


def compatible():
    return (3,9) <= sys.version_info[:2] <= (3,12) and sys.maxsize > 2**32


if __name__ == "__main__":
    if not compatible():
        sys.exit("Install 64-bit Python 3.12 from python.org.")
    if "--check" in sys.argv:
        sys.exit(0)
    os.chdir(Path(__file__).resolve().parent)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PIP_CACHE_DIR"] = str(Path(".cache/pip").resolve())
    os.environ["MPLCONFIGDIR"] = str(Path(".mplconfig").resolve())
    exe = Path(".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
    if not exe.exists():
        subprocess.check_call([sys.executable,"-m","venv",".venv"])
    def run(*args):
        subprocess.check_call([str(exe),*args])
    run("install.py","--check")
    run("-c","import sys; assert sys.prefix != sys.base_prefix")
    if os.name == "nt":
        run("-c","import tkinter")
    run("-m","pip","install","--only-binary=:all:","-r","requirements.txt")
    run("-m","pip","check")
    run("-c","import serial, scipy, pandas, numpy, matplotlib, experiment_gui, analysis_gui, ml_gui, strategy_gui, dashboard")
    print("PPG installation complete.")
