"""序列資料封包、接收時鐘與離線來源。"""
import math
import re
import time
from collections import deque
from dataclasses import dataclass

import serial
from serial.tools import list_ports

PORT = None
BAUD = 115200
FS = 50
GAP = 0.25
RATE_WINDOW = 3


def ports():
    return sorted(p.device for p in list_ports.comports())


@dataclass(frozen=True)
class Sample:
    sample_index: int
    receive_timestamp: float
    estimated_sample_time: float
    red_raw: int
    ir_raw: int
    gap: bool
    rx_hz: float


class Decoder:
    def __init__(self):
        self.sync = False
        self.partial = b""
        self.discard = False
        self.errors = self.index = 0
        self.break_next = False
        self.last = self.estimate = None
        self.times = deque()

    def feed(self, chunk, now):
        # 過長行必須丟棄到換行，避免把尾端誤認成完整封包。
        *lines, self.partial = (self.partial + chunk).split(b"\n")
        valid = []
        for line in lines:
            if self.sync:
                self.sync = self.discard = False
                continue
            if self.discard or not re.fullmatch(rb"[0-9]{1,6},[0-9]{1,6}\r?", line):
                self.errors += 1
                self.break_next = True
                self.discard = False
                continue
            red, ir = map(int, line.split(b","))
            if max(red, ir) >= 2**18:
                self.errors += 1
                self.break_next = True
                continue
            valid.append((red, ir, self.break_next))
            self.break_next = False
        if len(self.partial) > 32:
            self.partial = b""
            self.discard = True

        # 同批共用接收時間。由批尾回推，上一批太近時縮短間距。
        if not valid:
            return
        gap = self.last is not None and now - self.last > GAP
        if gap:
            self.times.clear()
        step = 1 / FS
        if self.estimate is not None:
            step = min(step, (now - self.estimate) / len(valid))
        self.last = now
        self.times.extend([now] * len(valid))
        while self.times[0] < now - RATE_WINDOW:
            self.times.popleft()
        span = now - self.times[0]
        rate = (len(self.times)-1) / span if span >= 1 else None
        for i, (red, ir, bad) in enumerate(valid):
            self.estimate = now - (len(valid)-1-i)*step
            yield Sample(self.index, now, self.estimate, red, ir, bad or gap, rate)
            self.index += 1
            gap = False


def synthetic(t, bpm):
    # 已知頻率的負向主波，僅供模擬
    phase = 2 * math.pi * bpm * t / 60
    wave = -math.cos(phase) - 0.25 * math.cos(2 * phase)
    return round(88000 + 170*wave), round(106000 + 500*wave)


def open_port(port):
    import os
    options = {} if os.name == "nt" else {"exclusive": True}
    return serial.Serial(port, BAUD, timeout=0.05, **options)


def stream(stop, port, simulation, decoder):
    if simulation is not None:
        start = time.monotonic()
        i = 0
        while not stop.wait(max(0, start + i/FS - time.monotonic())):
            red, ir = synthetic(i/FS, simulation)
            yield from decoder.feed(f"{red},{ir}\n".encode(), time.monotonic())
            i += 1
        return
    with open_port(port) as device:
        device.reset_input_buffer()
        decoder.sync = True  # 開始時先同步行界線
        while not stop.is_set():
            chunk = device.read(min(4096, device.in_waiting or 1))
            if chunk:
                yield from decoder.feed(chunk, time.monotonic())
