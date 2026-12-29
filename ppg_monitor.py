"""MAX30102 即時監測。採集、分析與寫檔在背景執行。"""
import argparse
import csv
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from serial_reader import PORT, GAP, FS, Decoder, ports, stream
from signal_processing import Processor

WINDOW = 10
ROOT = Path(__file__).resolve().parent / "data"


class Session(threading.Thread):
    def __init__(self, args):
        super().__init__(daemon=True)
        self.args = args
        self.source = "hardware" if args.simulate is None else "simulation"
        self.stop_event = threading.Event()
        self.rows = deque(maxlen=WINDOW*FS*2)
        self.lock = threading.Lock()
        self.valleys = []
        self.status = "Connecting"
        self.path = None
        self.decoder = Decoder()

    def run(self):
        file = None
        writer = None
        try:
            proc = Processor()
            for s in stream(self.stop_event, self.args.port, self.args.simulate, self.decoder):
                row = dict(source=self.source, **vars(s), **proc.push(s))
                if not self.args.no_save:
                    if writer is None:
                        folder = ROOT / self.source
                        folder.mkdir(parents=True, exist_ok=True)
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        self.path = folder / f"{self.source}_{stamp}.csv"
                        file = self.path.open("x", encoding="utf-8", newline="", buffering=1)
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                        print(self.path, flush=True)
                    writer.writerow(row)
                with self.lock:
                    self.rows.append(row)
                    self.valleys = proc.valleys
                    self.status = "Connected" if self.source == "hardware" else "Simulating"
            self.status = "Stopped"
        except Exception as exc:
            self.status = "Error / disconnected"
            print(self.status, exc, flush=True)
        finally:
            if file:
                file.close()

    def snapshot(self):
        with self.lock:
            return list(self.rows), self.valleys, self.status


def display(value, digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}"


def monitor(args):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.subplots_adjust(top=.78, bottom=.14, hspace=.39, left=.10, right=.96)
    fig.set_facecolor("#091422")
    simulation = args.simulate is not None
    label = f"SIMULATION   /   {args.simulate:g} BPM input" if simulation else args.port
    fig.text(.06, .94, "PPG   /   MAX30102", weight="bold", size=16)
    fig.text(.94, .94, label, ha="right", color="#ffcb70" if simulation else "#51e3cc")
    stats = fig.text(.06, .876, "", size=13, family="monospace")
    status = fig.text(.06, .835, "", size=10, color="#aac1db")
    footer = fig.text(.06, .048, "", size=9)
    lines = []
    for ax, title in zip(axes, ["RAW   /   ADC counts", "AC   /   DC removed", "FILTERED   /   IR valleys"]):
        ax.set_facecolor("#101f30")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(alpha=.12)
        ax.set_xlim(-WINDOW, 0)
        lines.append([ax.plot([], [], color=color, lw=1.2, label=name)[0]
                      for color, name in [("#ff7981", "Red"), ("#51e3cc", "IR")]])
        ax.legend(loc="upper right", ncol=2, fontsize=8)
    markers, = axes[-1].plot([], [], "v", color="#ffcf62", ms=5)
    axes[-1].set_xlabel("Time (s)")
    button = Button(fig.add_axes([.81, .025, .15, .06]), "Start", color="#126c71", hovercolor="#188a89")
    session = None

    def toggle(event):
        nonlocal session
        if session and session.is_alive():
            session.stop_event.set()
        else:
            session = Session(args)
            session.start()

    def draw():
        rows, valleys, state = session.snapshot() if session else ([], [], "Ready")
        live = session and session.is_alive()
        button.label.set_text("Stop" if live else "Start")
        r = rows[-1] if rows else {}
        now = time.monotonic() if live else r.get("receive_timestamp", 0)
        fresh = live and rows and now-r["receive_timestamp"] <= GAP
        if live and not fresh:
            state = "Waiting for data"
        bpm = display(r["bpm"]) if fresh else "N/A"
        rate = display(r["rx_hz"]) if fresh else "N/A"
        sqi = display(r["signal_quality"], 2) if fresh else "N/A"
        finger = ("YES" if r["finger_detected"] else "NO") if fresh else "N/A"
        stats.set_text(f"{bpm} BPM      RX {rate} Hz      SQI {sqi}      Finger {finger}")
        motion = "Motion suspected" if fresh and r["motion"] else ""
        reason = r.get("invalid_reason", "") if fresh else ("DATA_GAP" if live else "")
        if fresh and r.get("bpm_method"):
            reason = r["bpm_method"]
        elif fresh and "LOW_SQI" in reason and not r["motion"]:
            reason = "LOW_SQI  /  Rest hand on desk, use light steady contact"
        status.set_text(f"{state}  {reason}     |     Invalid lines {session.decoder.errors if session else 0}     {motion}")
        footer.set_text("Recording disabled" if args.no_save else
                        str(session.path.relative_to(ROOT.parent)) if session and session.path else "Auto-save CSV")
        # 缺口插入 NaN，避免跨段連線
        points = []
        for row in rows:
            x = row["estimated_sample_time"]-now
            if x < -WINDOW:
                continue
            if row["segment_start"]:
                points.append([np.nan]*7)
            points.append([x]+[row[ch+"_"+kind] for kind in ("raw","ac","filtered") for ch in ("red","ir")])
        data = np.array(points).reshape(-1, 7)
        visible = [(t-now, y) for t, y in valleys if t-now >= -WINDOW]
        markers.set_data(*zip(*visible)) if visible else markers.set_data([], [])
        for i, ax in enumerate(axes):
            for j, line in enumerate(lines[i]):
                line.set_data(data[:, 0], data[:, 1+2*i+j])
            ax.relim()
            ax.autoscale_view(scalex=False)
        fig.canvas.draw_idle()

    button.on_clicked(toggle)
    timer = fig.canvas.new_timer(interval=100)
    timer.add_callback(draw)
    timer.start()
    draw()
    try:
        plt.show()
    finally:
        timer.stop()
        if session:
            session.stop_event.set()
            session.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-ports", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", default=PORT)
    source.add_argument("--simulate", nargs="?", const=72., type=float, metavar="BPM")
    parser.add_argument("--no-save", action="store_true")
    from experiment_gui import add_options
    add_options(parser)
    args = parser.parse_args()
    if args.list_ports:
        print("\n".join(ports()) or "No ports")
        return
    if args.simulate is not None and not 40 <= args.simulate <= 210:
        parser.error("Simulation range: 40-210 BPM")
    if not args.port and args.simulate is None and not args.live_demo:
        from port_picker import choose_port
        args.port = choose_port()
        if not args.port:
            return
    if args.experiment or args.live_demo:
        from experiment_gui import launch
        launch(args)
    else:
        monitor(args)


if __name__ == "__main__":
    main()
