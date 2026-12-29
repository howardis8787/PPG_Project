"""跨平台總表鎖與中文顯示。"""
import os
from pathlib import Path


def lock_summary(f):
    # 鎖定至 with 關檔，Windows 可鎖超過 EOF 的第一個位元組。
    if os.name == "nt":
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)


def chinese_font():
    from matplotlib.font_manager import FontProperties
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for path in [fonts/"msjh.ttc", fonts/"msyh.ttc",
                 Path("/System/Library/Fonts/STHeiti Medium.ttc")]:
        if path.is_file():
            return FontProperties(fname=str(path))
    return FontProperties()
