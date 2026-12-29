"""暖機、時間積分、停止與延長量測回歸測試。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_phase2 import S, A, rows, App, Simulator, plt, read
from experiment import Experiment
from recovery_analysis import baseline_segments, C
from serial_reader import Sample, FS, synthetic


def run_samples(e, start, stop, contact=True, refresh=8):
    for i in range(round(start*FS),round(stop*FS)):
        t=i/FS
        red,ir=synthetic(t,70) if contact else (6000,7000)
        e.add(Sample(i,t,t,red,ir,False,FS))
        if i%refresh==0:
            e.tick(t)


class BaselineTests(unittest.TestCase):
    def test_jitter(self):
        data=list(rows(60))
        for i,r in enumerate(data):
            # 4 / 36 ms 交替而平均仍為 50 Hz，舊上限只會算出 60%。
            if i%2:
                r["estimated_sample_time"]-=.016
            r["analysis_end"]=data[i-i%5]["estimated_sample_time"]
        stats,d=baseline_segments([(data,0,60)],60)
        self.assertAlmostEqual(stats["baseline_valid_ratio"],1)
        self.assertEqual(d["required_s"],42)
        self.assertAlmostEqual(d["valid_s"],60)

    def test_full_minute_and_gui_frequency(self):
        for refresh in (1,8,50):
            e=Experiment(dict(S,baseline_s=60),True,None)
            e.act("Start Baseline",0)
            run_samples(e,0,5,False,refresh)
            self.assertEqual(e.state,"WARMUP")
            run_samples(e,5,75,True,refresh)
            self.assertEqual(e.state,"READY")
            record=e.store.meta["baseline_history"][0]
            self.assertGreater(record["segment_start"],5+C.warmup_s)
            self.assertAlmostEqual(record["valid_s"],60)
            self.assertAlmostEqual(record["invalid_s"],0)

    def test_warmup_unstable(self):
        e=Experiment(S,True,None)
        e.act("Start Baseline",0)
        for r in rows(10):
            r["bpm"]=60 if int(r["analysis_end"])%2 else 80
            e.warmup(r)
        self.assertEqual(e.state,"WARMUP")

    def test_gap_and_overlap(self):
        data=[r for r in rows(60) if not 10<=r["estimated_sample_time"]<20]
        for r in data[:100]:
            r.update(bpm=None,invalid_reason="NO_FINGER|MOTION",motion=True,finger_detected=False)
        _,d=baseline_segments([(data,0,60)],60,[(12,20)])
        self.assertAlmostEqual(d["invalid_s"],12)
        for key,n in dict(NO_FINGER=2,MOTION=2,DATA_GAP=10,DISCONNECTED=8).items():
            self.assertAlmostEqual(d["reasons"][key],n)

    def test_review_extend_history(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            e=Experiment(S,True,Path(folder))
            e.act("Start Baseline",0)
            run_samples(e,0,12)
            run_samples(e,12,26,False)
            e.tick(55)
            self.assertEqual(e.state,"BASELINE_REVIEW")
            self.assertNotIn("Start Exercise",e.actions())
            self.assertIn("Extend Baseline",e.actions())
            self.assertFalse(e.gap_reported)
            e.act("Extend Baseline",56)
            self.assertEqual(e.state,"WARMUP")
            run_samples(e,56,93)
            self.assertEqual(e.state,"READY")
            meta=json.loads((e.store.path/"metadata.json").read_text())
            first,second=meta["baseline_history"]
            self.assertIsNone(first["hr_rest"])
            self.assertAlmostEqual(second["elapsed_s"],50)
            self.assertAlmostEqual(second["required_s"],35)
            self.assertAlmostEqual(second["valid_s"],first["valid_s"]+30)
            e.act("Abort Experiment",93)
            events=read(e.store.path/"events.csv")
            self.assertIn("Extend Baseline",[r["event"] for r in events])
            self.assertNotIn("DATA_GAP",[r["event"] for r in events])

    def test_late_timer(self):
        e=Experiment(S,True,None)
        e.act("Start Baseline",0)
        run_samples(e,0,10)
        deadline=e.deadline
        run_samples(e,10,deadline)
        e.tick(deadline+4)
        self.assertEqual(e.state,"READY")
        self.assertFalse(e.gap_reported)

    def test_gui_pause_and_resume(self):
        with patch("experiment_gui.time.monotonic",return_value=0) as clock:
            app=App(A)
            self.addCleanup(plt.close,app.fig)
            app.fields.update(S)
            app.click("Start Baseline")
            clock.return_value=1
            app.update()
            app.device.i=1400  # 無封包直到計時結束
            clock.return_value=2.8
            app.update()
            self.assertEqual(app.exp.state,"BASELINE_REVIEW")
            self.assertIsNone(app.device)
            self.assertNotIn("DATA_GAP",app.reason.get_text())
            self.assertIn("不足",app.reason.get_text())
            clock.return_value=4
            app.click("Extend Baseline")
            clock.return_value=8
            app.update()
            self.assertEqual(app.exp.state,"BASELINE_REVIEW")
            self.assertLess(app.diag["valid_s"],35)
            app.click("Extend Baseline")
            clock.return_value=12
            app.update()
            self.assertAlmostEqual(app.diag["elapsed_s"],80)
            self.assertEqual(app.exp.state,"READY")
            app.close()


    def test_rate_warning_is_not_gap(self):
        from signal_processing import Processor
        r=Processor().push(Sample(0,0,0,88000,106000,False,35))
        self.assertIn("RX_RATE",r["invalid_reason"])
        self.assertNotIn("DATA_GAP",r["invalid_reason"])

    def test_threshold(self):
        for good,passed in ((2099,False),(2100,True)):
            data=list(rows(60))
            for r in data[good:]:
                r.update(bpm=None)
            stats,d=baseline_segments([(data,0,60)],60)
            self.assertEqual(stats["hr_rest"] is not None,passed)
            self.assertAlmostEqual(d["valid_s"],good/FS)
