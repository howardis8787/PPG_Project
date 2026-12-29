"""即時推估品質、事件零點及模擬操作測試。"""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from analysis_data import read
from experiment_gui import App, demo_window
from live_recovery import LiveRecovery,validate_target
from tests.test_phase2 import A,S

END=dict(hr_end=160.,hr_end_source="Continuous PPG")


def signal(seconds=60,tau=45,delay=0,flat=False):
    rows=[]
    for i in range(delay*50,seconds*50):
        t=i/50
        end=(i//5)/10
        rows.append(dict(estimated_sample_time=100+t,analysis_start=100+end-8,
                         analysis_end=100+end,bpm=160 if flat else 70+90*math.exp(-(end-4)/tau),
                         signal_quality=.92,motion=False,gap=False,finger_detected=True))
    return rows


class Forecast(unittest.TestCase):
    def test_tau_and_eta(self):
        for tau in [20,30,45,60,90]:
            r=LiveRecovery().update(signal(60,tau),100,160,70,END)
            self.assertAlmostEqual(r["tau_s"],tau,delta=.15)
            self.assertAlmostEqual(r["remaining_s"],max(0,math.log(10)*tau-60),delta=.4)
            if r["state"]=="FORECAST":
                self.assertLessEqual(r["lower_s"],r["remaining_s"])
                self.assertGreaterEqual(r["upper_s"],r["remaining_s"])

    def test_target(self):
        for v in ("",0,100,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                validate_target(v)
        p=LiveRecovery()
        rows=signal()
        self.assertGreater(p.update(rows,100,160,70,END)["remaining_s"],40)
        p.target=65
        m=p.update(rows,100,160,70,END)
        self.assertEqual(m["state"],"REACHED")
        self.assertEqual(m["remaining_s"],0)

    def test_missing_reference(self):
        rows=signal(delay=12)
        p=LiveRecovery()
        for ref in [dict(hr_end=150,hr_end_source="Missing"),{},dict(hr_end=150,hr_end_source="extrapolated estimate")]:
            m=p.update(rows,100,160,70,ref)
            self.assertEqual(m["state"],"MISSING_END")
            self.assertIsNone(m["progress_pct"])
        self.assertAlmostEqual(p.update(rows,100,160,70,dict(END,hr_end_source="External Reference"))["remaining_s"],43.62,delta=.4)
        self.assertIsNone(p.update(rows,100,160,158,END)["remaining_s"])

    def test_reject_signal_loss(self):
        p=LiveRecovery()
        rows=signal()
        self.assertIsNotNone(p.update(rows,100,160,70,END)["remaining_s"])
        for k,v in [("motion",True),("finger_detected",False),("signal_quality",.1),("gap",True)]:
            m=p.update(rows[:-1]+[dict(rows[-1],**{k:v})],100,160,70,END)
            self.assertIsNone(m["remaining_s"])
            self.assertIsNone(m["tau_s"])
        for now,offline in [(161,False),(160,True)]:
            self.assertEqual(p.update(rows,100,now,70,END,offline)["state"],"SIGNAL_LOST")

    def test_insufficient(self):
        self.assertEqual(LiveRecovery().update(signal(18),100,118,70,END)["state"],"COLLECTING")
        self.assertEqual(LiveRecovery().update(signal(flat=True),100,160,70,END)["state"],"UNSTABLE")
        m=LiveRecovery().update(signal(105),100,205,70,END)
        self.assertEqual(m["state"],"WAIT_OBSERVED")
        self.assertIsNone(m["remaining_s"])

    def test_demo(self):
        with patch("serial.Serial",side_effect=AssertionError), patch("experiment_gui.time.monotonic",return_value=0) as clock:
            app=demo_window()
            self.addCleanup(plt.close,app.fig)
            self.addCleanup(app.close)
            self.assertIsNone(app.exp.store.path)
            self.assertEqual(app.page,"Live")
            clock.return_value=12
            app.update()
            self.assertAlmostEqual(app.result["remaining_s"],44,delta=1)
            app.pause_demo()
            clock.return_value=15
            app.update()
            self.assertEqual(app.clock(),110.)
            app.pause_demo()
            self.assertEqual(app.clock(),110.)
            deadline=app.exp.deadline
            app.fields["target"]="65"
            app.apply_target()
            self.assertEqual(app.result["state"],"REACHED")
            self.assertEqual(app.exp.state,"RECOVERY")
            self.assertEqual(app.exp.deadline,deadline)
            clock.return_value=35
            app.update()
            self.assertEqual(app.exp.state,"PERFORMANCE_INPUT")
            self.assertEqual(app.page,"Review")
            app.start_demo()
            self.assertEqual(app.exp.state,"RECOVERY")

    def test_log(self):
        from copy import copy
        args=copy(A)
        args.no_save=False
        with tempfile.TemporaryDirectory(dir=".") as folder,patch("experiment_gui.ROOT",Path(folder)),patch("experiment_gui.time.monotonic",return_value=0) as clock:
            app=App(args)
            self.addCleanup(plt.close,app.fig)
            app.fields.update(S)
            app.click("Start Baseline")
            clock.return_value=3
            app.update()
            app.click("Start Exercise")
            clock.return_value=5
            app.click("End Exercise / Start Recovery")
            clock.return_value=11
            app.update()
            app.fields["target"]="75"
            app.apply_target()
            app.close()
            log=read(app.exp.store.path/"live_recovery.csv")
            self.assertEqual([float(r["target_pct"]) for r in log],[90.,75.])
            self.assertTrue(all(r["source"]=="simulation" for r in log))
            self.assertFalse((Path(folder)/"experiment_summary.csv").exists())
