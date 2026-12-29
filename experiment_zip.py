"""只封裝單次已結束的實驗，排除總表及其他附件。"""
import csv
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

FILES = ("metadata.json", "summary.csv", "events.csv", "raw_ppg.csv",
         "heart_rate.csv", "live_recovery.csv")


def export_experiment(folder, output=Path(__file__).resolve().parent/"exports"):
    folder = Path(folder)
    files = []
    for name in FILES:
        path = folder/name
        if path.is_symlink():
            raise ValueError("不支援連結檔案")
        if path.is_file():
            files.append(path)
        elif name != "live_recovery.csv":
            raise ValueError("請進入單次已結束的實驗資料夾，缺少 " + name)
    meta = json.loads(files[0].read_text(encoding="utf-8"))
    with files[1].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source = meta.get("source")
    if (source not in ("hardware","simulation") or meta.get("state") not in ("COMPLETED","ABORTED")
            or not meta.get("experiment_id") or len(rows) != 1
            or any(rows[0].get(k) != meta[k] for k in ("source","experiment_id","state"))):
        raise ValueError("實驗狀態、來源或編號不一致，請確認已結束並存檔")
    # 不使用輸入檔案提供的路徑作為 ZIP 內部目錄。
    from uuid import UUID
    uid = UUID(meta["experiment_id"]).hex
    output.mkdir(parents=True, exist_ok=True)
    dest = output/f"{source.upper()}_{meta['state']}_{uid}_{uuid4().hex[:6]}.zip"
    temp = dest.with_suffix(".tmp")
    try:
        with ZipFile(temp, "x", ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, uid+"/"+p.name)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
