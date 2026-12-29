"""Phase 2 合成資料只存入獨立暫存目錄。"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiment import Experiment, METHODS, performance, setup
from experiment_gui import App, Simulator
from recovery_analysis import recovery, endpoint, baseline
from serial_reader import FS

S = dict(participant_id="P001", mode="Fitness", method=METHODS["Fitness"][0],
         exercise_type="Row",session=1,set_number=1,baseline_s=20,recovery_s=120)
A = SimpleNamespace(simulate=70.,initial=160.,tau=45.,delay=0.,artifact="none",fast=True,no_save=True)


def rows(seconds):
    for i in range(seconds*FS):
        t=i/FS
        end=(i//5)/10
        yield dict(estimated_sample_time=t,analysis_start=end-8,analysis_end=end,
                   signal_quality=.94,bpm=160-end/2,finger_detected=True,motion=False,gap=False)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class PhaseTwo(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_input(self):
        for k,v in [("participant_id","../real"),("method","R1"),("session",.5),("baseline_s",0)]:
            with self.assertRaises(ValueError):
                setup(dict(S,**{k:v}))
        with self.assertRaises(ValueError):
            performance("Fitness",{"rpe_next":11})

    def test_illegal(self):
        e=Experiment(S,True,None)
        for action in ("Save Experiment","Start Exercise","End Recovery"):
            with self.assertRaises(ValueError):
                e.act(action,0)
        e.act("Start Baseline",0)
        e.tick(20)
        self.assertEqual(e.state,"WARMUP")
        self.assertIsNone(e.deadline)
        self.assertNotIn("Start Exercise",e.actions())

    def test_hrr_windows(self):
        m=recovery(list(rows(180)),0,180,70,160)
        for n in (30,60,90,120,180):
            self.assertAlmostEqual(m[f"hrr{n}"],n/2,delta=.6)
            self.assertAlmostEqual(m[f"normalized{n}"],m[f"hrr{n}"]/90*100)
        self.assertEqual(m["hr30_from"],28)
        self.assertEqual(m["hr30_analysis_start"],20)
        self.assertLess(m["hr180_to"],180)
        self.assertAlmostEqual(m["recovery_slope"],-.5)

    def test_missing(self):
        m=recovery(list(rows(60)),0,60,70,None)
        self.assertIsNone(m["hrr30"])
        self.assertEqual(m["relative30"],15)
        self.assertIsNone(m["hr90"])
        self.assertIsNone(recovery(list(rows(30)),0,30,160,160)["normalized30"])

    def test_quality_and_gap(self):
        data=[r for r in rows(60) if not 25<=r["estimated_sample_time"]<35]
        for r in data[:500]:
            r["signal_quality"]=.2
        m=recovery(data,0,60,70,160)
        self.assertAlmostEqual(m["invalid_duration"],20)
        self.assertAlmostEqual(m["longest_invalid_duration"],10)
        self.assertEqual(m["data_gap_count"],1)
        self.assertIsNone(m["hr30"])
        self.assertEqual(m["recovery_latency"],10)
        self.assertIsNone(baseline(data,0,60)["hr_rest"])

    def test_sources(self):
        data=list(rows(10))
        self.assertEqual(endpoint(data,10)["hr_end_source"],"Continuous PPG")
        self.assertIsNone(endpoint(data,11)["hr_end"])
        self.assertEqual(endpoint([],10,166)["hr_end"],166)

    def test_retention(self):
        d=dict(distance=100,next_distance=100,duration=60,next_duration=75,incline=0,next_incline=0)
        self.assertEqual(performance("Running",dict(d,protocol="Fixed distance"))["retention_pct"],80)
        d.update(next_duration=60,next_distance=110,protocol="Fixed time")
        self.assertAlmostEqual(performance("Running",d)["retention_pct"],110)
        self.assertIsNone(performance("Running",dict(d,next_incline=1))["retention_pct"])
        f=dict(actual_reps=10,next_reps=8,weight=30,next_weight=30)
        self.assertEqual(performance("Fitness",f)["retention_pct"],80)
        self.assertTrue(performance("Fitness",{})["retention_reason"])

    def flow(self,simulation=True,root=None,args=A):
        e=Experiment(S,simulation,root)
        sim=Simulator(args)
        e.act("Start Baseline",0)
        sim.advance(e,28)
        e.tick(28)
        self.assertEqual(e.state,"READY")
        e.act("Start Exercise",28)
        sim.advance(e,40)
        e.act("End Exercise / Start Recovery",40)
        self.assertEqual(e.deadline,160)
        return e,sim

    def test_latency_no_finger(self):
        e,sim=self.flow(args=SimpleNamespace(**dict(vars(A),delay=5,artifact="all")))
        self.assertFalse(e.exercise[-1]["finger_detected"])
        sim.advance(e,160)
        e.tick(160)
        m=e.metrics(160)
        self.assertGreater(m["recovery_latency"],5)
        self.assertEqual(m["finger_contact_timestamp"],45)
        self.assertIsNone(m["hrr60"])
        self.assertIsNotNone(m["relative60"])
        self.assertGreaterEqual(m["data_gap_count"],1)
        self.assertGreater(m["motion_duration"],0)
        self.assertEqual(e.state,"PERFORMANCE_INPUT")

    def test_disconnect_no_save(self):
        e,_=self.flow()
        e.disconnected=True
        e.tick(170)
        self.assertEqual(e.stop,160)
        self.assertEqual(e.metrics(170)["invalid_duration"],120)
        e.act("Record Next Performance",171,{})
        e.act("Save Experiment",172)
        self.assertIsNone(e.store.path)
        self.assertFalse(list(self.root.iterdir()))

    def test_summary(self):
        for sim in [True,False,False]:
            e,src=self.flow(sim,self.root)
            src.advance(e,48)
            e.act("End Recovery",48)
            e.act("Record Next Performance",50,dict(external_hr=165,notes="測試,換行"))
            e.act("Save Experiment",51)
            e.store.finish(e.summary)
            p=e.store.path
            self.assertEqual(json.loads((p/"metadata.json").read_text())["state"],"COMPLETED")
            self.assertEqual(len(read(p/"raw_ppg.csv")),2400)
            self.assertIn("analysis_end",read(p/"heart_rate.csv")[0])
            self.assertEqual(read(p/"events.csv")[-1]["state"],"COMPLETED")
            self.assertEqual(read(p/"summary.csv")[0]["hr_end"],"165.0")
            if sim:
                self.assertFalse((self.root/"experiment_summary.csv").exists())
        self.assertEqual(len(read(self.root/"experiment_summary.csv")),2)
        self.assertEqual(len(list(self.root.rglob("summary.csv"))),3)

    def test_abort(self):
        e=Experiment(S,False,self.root)
        e.act("Start Baseline",0)
        Simulator(A).advance(e,3)
        e.act("Abort Experiment",3)
        self.assertEqual(read(e.store.path/"summary.csv")[0]["state"],"ABORTED")
        self.assertFalse((self.root/"experiment_summary.csv").exists())

    def test_gui_flow(self):
        with patch("experiment_gui.time.monotonic",return_value=0) as clock:
            app=App(A)
            self.addCleanup(plt.close,app.fig)
            app.cycle("mode",list(METHODS))
            self.assertTrue(app.fields["method"].startswith("R1"))
            app.fields.update(S)
            app.click("Start Baseline")
            clock.return_value=2.8
            app.update()
            app.click("Start Exercise")
            clock.return_value=4
            app.click("End Exercise / Start Recovery")
            clock.return_value=16
            app.update()
            self.assertEqual(app.page,"Performance")
            app.click("Record Next Performance")
            app.click("Save Experiment")
            self.assertEqual(app.exp.state,"COMPLETED")
            app.click("New Experiment")
            self.assertIsNone(app.exp)
            app.close()

    def test_reference_during_recovery(self):
        e,sim=self.flow()
        e.reference(41,"171")
        sim.advance(e,71)
        self.assertEqual(e.end["hr_end_timestamp"],40)
        self.assertEqual(e.end["hr_end_source"],"External Reference")
        self.assertIsNotNone(e.metrics(71)["hrr30"])

    def test_offline_files(self):
        e=Experiment(S,True,self.root)
        e.act("Start Baseline",0)
        e.disconnect(1)
        e.act("Abort Experiment",2)
        self.assertEqual(read(e.store.path/"raw_ppg.csv"),[])
        self.assertIn("DISCONNECTED",read(e.store.path/"heart_rate.csv")[0]["invalid_reason"])

    def test_stale_analysis(self):
        data=list(rows(60))
        for r in data:
            if r["estimated_sample_time"]>26:
                r["analysis_end"]=26
        self.assertIsNone(recovery(data,0,60,70,160)["hr30"])

    def test_running_form(self):
        app=App(A)
        self.addCleanup(plt.close,app.fig)
        app.cycle("mode",list(METHODS))
        app.change("Performance")
        app.fig.canvas.draw()
        self.assertEqual(app.fields["protocol"],"Fixed distance")
        app.close()
