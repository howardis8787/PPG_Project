"""逐筆保存，完成時才加入正式總表。"""
import csv
from portable import lock_summary
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from recovery_analysis import C
from serial_reader import FS, GAP, BAUD, Sample
from live_recovery import COLUMNS, CFG

RAW = ["source", "state", *Sample.__annotations__, "analysis_start", "analysis_end",
       "bpm_method", "valid", "invalid_reason", "red_ac", "ir_ac", "red_filtered", "ir_filtered",
       "bpm", "ppi_s", "signal_quality", "finger_detected", "motion", "segment_start"]
HR = [k for k in RAW if not k.startswith(("red_", "ir_"))]
SCHEMA = dict(live_recovery=["source","experiment_id",*COLUMNS],raw_ppg=RAW, heart_rate=HR, events=["timestamp", "state", "event"])

ROOT = Path(__file__).resolve().parent / "data"


class Storage:
    def __init__(self, settings, simulation, root=ROOT):
        self.id = uuid4().hex
        self.simulation = simulation
        self.root = Path(root) if root is not None else None
        self.path = None
        self.files = {}
        self.writers = {}
        self.meta = dict(experiment_id=self.id, created=datetime.now().astimezone().isoformat(),
                         source="simulation" if simulation else "hardware", settings=settings,
                         algorithm="PPG-3.5", live_config=asdict(CFG), config=asdict(C), fs=FS, gap_s=GAP, baud=BAUD,
                         sensor="MAX30102", fifo_average=4, sample_rate=200, led="0x1F",
                         led_mode=2, pulse_width_us=411, adc_range=4096)
        if self.root is not None:
            base = self.root / "simulation" if simulation else self.root
            self.path = (base / settings["mode"].lower() / settings["participant_id"]
                         / f'session_{settings["session"]:03d}' / self.id)
            self.path.mkdir(parents=True)
            for name in SCHEMA:
                self.files[name] = (self.path/f"{name}.csv").open("x", encoding="utf-8", newline="", buffering=1)
                self.writers[name] = csv.DictWriter(self.files[name], fieldnames=SCHEMA[name])
                self.writers[name].writeheader()
            self.metadata("IDLE")

    def metadata(self, state):
        self.meta["state"] = state
        if self.path:
            temp = self.path/"metadata.tmp"
            temp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(self.path/"metadata.json")

    def append(self, name, row):
        if self.path:
            self.writers[name].writerow(row)

    def interrupt(self, t, state, reason):
        # 無封包時只在 HR 檔記錄狀態，絕不偽造原始感測資料。
        self.append("heart_rate", dict(source=self.meta["source"], state=state,
                                       receive_timestamp=t, valid=False, invalid_reason=reason))

    def forecast(self, result):
        self.append("live_recovery",dict(source=self.meta["source"],experiment_id=self.id,
            **{k:result[k] for k in COLUMNS}))

    def sample(self, row):
        self.append("raw_ppg", row)
        self.append("heart_rate", {k:v for k,v in row.items() if not k.startswith(("red_", "ir_"))})

    def finish(self, summary):
        if not self.path:
            return
        for f in self.files.values():
            f.close()
        row = dict(experiment_id=self.id, source=self.meta["source"], created=self.meta["created"],
                   **self.meta["settings"], **summary)
        with (self.path/"summary.tmp").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row)
            w.writeheader()
            w.writerow(row)
        (self.path/"summary.tmp").replace(self.path/"summary.csv")
        if not self.simulation and summary["state"] == "COMPLETED":
            with (self.root/"experiment_summary.csv").open("a+", encoding="utf-8", newline="") as f:
                lock_summary(f)
                f.seek(0)
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                if fields and set(fields) != set(row):
                    raise ValueError("Summary columns differ. Check schema.")
                if not any(r["experiment_id"] == self.id for r in reader):
                    f.seek(0, 2)
                    w = csv.DictWriter(f, fieldnames=fields or row.keys())
                    if not fields:
                        w.writeheader()
                    w.writerow(row)
        self.metadata(summary["state"])
