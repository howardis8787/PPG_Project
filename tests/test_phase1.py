"""固定種子合成測試，不產生實驗檔案。"""
import csv
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ppg_monitor import Session
from serial_reader import Decoder, FS, Sample, synthetic
from signal_processing import Processor


def sample(i, bpm=72, drift=0, ir=None):
    t = i/FS
    red, value = synthetic(t, bpm)
    value += round(drift*math.sin(t*.7))
    return Sample(i, t, t, red, value if ir is None else ir, False, FS)


class PhaseOne(unittest.TestCase):
    def run_signal(self, bpm=72, drift=0):
        self.p = Processor()
        for i in range(600):
            result = self.p.push(sample(i, bpm, drift))
        return result

    def test_rates(self):
        for bpm in [48, 72, 96, 120, 150, 180]:
            with self.subTest(bpm=bpm):
                r = self.run_signal(bpm)
                self.assertAlmostEqual(r["bpm"], bpm, delta=bpm*.035)
                self.assertAlmostEqual(r["ppi_s"], 60/bpm, delta=.021)
                self.assertTrue(self.p.valleys)

    def test_drift(self):
        self.assertAlmostEqual(self.run_signal(90, 950)["bpm"], 90, delta=2)

    def test_absent_flat_noise(self):
        rng = np.random.default_rng(34)
        for level, noise in [(0, 0), (100000, 0), (100000, 350)]:
            p = Processor()
            for i in range(600):
                r = p.push(sample(i, ir=int(level + noise*rng.normal())))
                self.assertIsNone(r["bpm"])

    def test_removal(self):
        self.assertIsNotNone(self.run_signal()["bpm"])
        r = self.p.push(sample(600, ir=9000))
        self.assertFalse(r["finger_detected"])
        self.assertIsNone(r["bpm"])

    def test_gap(self):
        self.run_signal()
        self.assertIsNone(self.p.push(sample(650))["bpm"])
        self.assertFalse(self.p.valleys)

    def test_motion(self):
        self.run_signal()
        r = self.p.push(sample(600, ir=130000))
        self.assertTrue(r["motion"])
        self.assertIsNone(r["bpm"])

    def test_packets(self):
        d = Decoder()
        self.assertEqual(list(d.feed(b"111,2", 0)), [])
        a, b = d.feed(b"22\r\n3,4\n", 1)
        self.assertEqual(a.ir_raw, 222)
        self.assertLess(a.estimated_sample_time, b.estimated_sample_time)
        self.assertEqual(a.receive_timestamp, b.receive_timestamp)
        list(d.feed(b"\xff\n-2,3\n300000,3\n"+b"x"*100, 1.01))
        c, = d.feed(b"2,4\n4,5\n", 1.02)
        self.assertTrue(c.gap)
        self.assertEqual(c.sample_index, 2)
        self.assertEqual(d.errors, 4)
        self.assertTrue(next(d.feed(b"1,2\n", 3)).gap)

    def test_rate(self):
        d = Decoder()
        for i in range(101):
            s, = d.feed(b"1,2\n", i/FS)
        self.assertAlmostEqual(s.rx_hz, FS)

    def test_csv_disconnect(self):
        def fake(*args):
            for i in range(400):
                yield sample(i)
            raise OSError("mock disconnect")

        with tempfile.TemporaryDirectory(dir=".") as folder, patch("ppg_monitor.ROOT", Path(folder)), patch("ppg_monitor.stream", fake):
            s = Session(SimpleNamespace(simulate=72, port=None, no_save=False))
            s.start()
            s.join(5)
            self.assertFalse(s.is_alive())
            self.assertIn("disconnected", s.status)
            self.assertEqual(s.path.parent.name, "simulation")
            with s.path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 400)
            self.assertEqual(rows[0]["bpm"], "")
            self.assertEqual(rows[-1]["source"], "simulation")
            self.assertAlmostEqual(float(rows[-1]["bpm"]), 72, delta=2)

    def test_gui(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        from matplotlib.backend_bases import TimerBase
        from ppg_monitor import monitor

        callbacks = {}
        def show():
            callbacks["toggle"](None)
            callbacks["draw"]()
            plt.gcf().canvas.draw()
            self.assertIn("SIMULATION", plt.gcf().texts[1].get_text())
            callbacks["toggle"](None)
            plt.close("all")

        with patch.object(Button, "on_clicked", lambda _, f: callbacks.update(toggle=f)), \
             patch.object(TimerBase, "add_callback", lambda _, f: callbacks.update(draw=f)), \
             patch.object(plt, "show", show):
            monitor(SimpleNamespace(simulate=72, port=None, no_save=True))
