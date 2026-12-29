"""離線分析所有輸出都使用隔離目錄。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from recovery_fitting import fit
from analysis_data import features,load,read,write
from simulation_dataset import generate
from experiment_comparison import records,select,strata
from statistical_analysis import evaluate,holm
from analysis_report import export
from analysis_gui import Dashboard,prepare,plt


class Fits(unittest.TestCase):
    t=np.arange(0,180.01,.1)

    def test_known(self):
        for tau in [20,30,45,60,90]:
            for model in "ABC":
                y=70+90*np.exp(-self.t/tau)
                m=fit(self.t,y,70,160,model)
                self.assertAlmostEqual(m["tau"],tau,places=4)
                self.assertIsNone(m["aic"])

    def test_noise_delay(self):
        t=self.t[130:]
        y=70+90*np.exp(-t/45)+np.random.default_rng(4).normal(0,1,len(t))
        m=fit(t,y)
        self.assertAlmostEqual(m["tau"],45,delta=2)
        self.assertEqual(m["initial_source"],"extrapolated estimate")
        self.assertEqual(m["time"][0],13)
        self.assertIsNotNone(fit(t,y,70,160,"B",iid=True)["aicc"])

    def test_missing(self):
        y=70+90*np.exp(-self.t/45)
        for m in "AB":
            self.assertIsNone(fit(self.t,y,70,None,m)["tau"])
        self.assertIsNone(fit(self.t,y,None,160,"A")["tau"])
        self.assertIsNotNone(fit(self.t,y,None,160,"B")["tau"])

    def test_reject(self):
        for y in (self.t*0+110,self.t*np.nan,70+90/(1+np.exp((self.t-80)/5)),70+90*np.exp(-self.t/550)):
            self.assertIsNone(fit(self.t,y)["tau"])
        self.assertIsNone(fit([],[])["tau"])

    def test_interval(self):
        t=np.arange(180.)
        y=70+90*np.exp(-t/45)+np.random.default_rng(31).normal(size=len(t))
        m=fit(t,y,70,160,"A",200)
        self.assertLess(m["tau_lo"],m["tau_hi"])
        self.assertNotIn("tau_lo",fit(t[:50],y[:50],70,160,"A",200))

    def test_auc_slope(self):
        t=self.t[:901]
        f=features(t,160-t,90,70,160,[])
        self.assertAlmostEqual(f["auc"],4050)
        self.assertAlmostEqual(f["slope_0_30"],-1)
        self.assertAlmostEqual(f["T50_observed"],45)
        self.assertAlmostEqual(f["T90_observed"],81)
        mask=(t<=20)|(t>=30)
        f=features(t[mask],np.full(mask.sum(),100),90,70,160,[])
        self.assertAlmostEqual(f["auc_seconds"],80)
        self.assertAlmostEqual(f["auc"],2400)
        self.assertIsNone(f["T95_observed"])
        self.assertIsNone(features(t,160-t,90,None,160,[])["auc"])


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=".")
        cls.root=Path(cls.tmp.name)
        cls.folder=generate(1,42,cls.root,duration=60)
        cls.rows=records(cls.folder)
        cls.bundle,_=prepare(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_isolation(self):
        self.assertEqual(len(self.rows),24)
        self.assertFalse((self.root/"experiment_summary.csv").exists())
        with self.assertRaises(ValueError):
            select([self.rows[0],dict(self.rows[1],source="hardware")])
        self.assertEqual(len(records(self.folder/"experiment_summary.csv")),24)

    def test_replay(self):
        p=self.rows[0]["folder"]
        before=(p/"heart_rate.csv").read_bytes()
        item=load(p)
        self.assertEqual(len(item["signal"]),601)
        self.assertEqual(before,(p/"heart_rate.csv").read_bytes())
        self.assertAlmostEqual(item["models"][2]["tau"],45)
        self.assertTrue(item["warnings"])

    def test_raw(self):
        f=self.root/"demo.csv"
        write(f,[dict(source="simulation",estimated_sample_time=i/50,red_raw=88000,
                      ir_raw=106000+500*np.sin(i/50*7)) for i in range(400)])
        item=load(f,True)
        self.assertTrue(any(r["bpm"] for r in item["signal"]))
        self.assertFalse(item["models"])

    def test_stats(self):
        trials=[]
        for i in range(8):
            for r in self.rows[:12]:
                trials.append(dict(r,participant_id=str(i),experiment_id=str(i)+r["experiment_id"],
                 retention_pct=80+i*int(r["method"][1]),hrr60=20+i))
        g=next(strata(select(trials)))[1]
        for param in (False,True):
            desc,tests,cor=evaluate(g,parametric=param)
            self.assertEqual(desc[0]["participants"],8)
            self.assertEqual(desc[0]["samples"],24)
            self.assertTrue(any(r.get("p_holm") is not None for r in tests))
            self.assertTrue(any(r["test"]==("RM ANOVA" if param else "Friedman") for r in tests))
            self.assertAlmostEqual(cor[0]["effect"],1)
        _,tests,_=evaluate(g.iloc[3:])
        self.assertTrue(any("Insufficient" in r["test"] for r in tests))
        p=[dict(p=.02),dict(p=.04),dict(p=.001)]
        holm(p)
        self.assertEqual(p[0]["p_holm"],.04)

    def test_group(self):
        self.assertEqual(len(list(strata(select(self.rows)))),2)
        self.assertEqual(len(select(self.rows,dict(mode="Fitness",method="F1"))),3)
        self.assertFalse(any("p" in r for r in self.bundle[3][1]))

    def test_gui(self):
        with patch("serial.Serial",side_effect=AssertionError):
            app=Dashboard()
            self.addCleanup(plt.close,app.fig)
            self.addCleanup(app.close)
            app.bundle=self.bundle
            app.total=24
            for i in range(6):
                app.change(i)
            app.change(1)
            app.play(True)
            app.tick()
            self.assertGreater(app.position,0)
            app.play()
            self.assertFalse(app.playing)

    def test_export(self):
        f=export(self.bundle,self.root/"reports")
        self.assertEqual(f.parent.name,"simulation")
        self.assertTrue((f/"analysis_report.pdf").read_bytes().startswith(b"%PDF"))
        for k in ["model_comparison","recovery_features","fitted_parameters","statistical_summary","correlation_matrix"]:
            self.assertTrue(read(f/(k+".csv")))
        for ext in ("pdf","svg","png"):
            self.assertTrue((f/"figures"/("Fitting."+ext)).exists())

    def test_phase2_roundtrip(self):
        from tests.test_phase2 import A,S,Simulator,Experiment
        with tempfile.TemporaryDirectory(dir=".") as folder:
            e=Experiment(S,True,Path(folder))
            s=Simulator(A)
            e.act("Start Baseline",0)
            s.advance(e,28)
            e.act("Start Exercise",28)
            s.advance(e,40)
            e.act("End Exercise / Start Recovery",40)
            s.advance(e,160)
            e.tick(160)
            e.act("Record Next Performance",161,dict(weight=20,next_weight=20,next_reps=8,actual_reps=10))
            e.act("Save Experiment",162)
            b,_=prepare(e.store.path)
            item=b[0]
            self.assertEqual(item["info"]["exercise_end_timestamp"],"40")
            self.assertAlmostEqual(item["info"]["hrr60"],e.summary["hrr60"])
            self.assertGreater(item["models"][2]["time"][0],7)
            self.assertEqual(item["warnings"],[])
            self.assertEqual(len(b[2]),1)

    def test_partial(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            p=Path(d)
            r=dict(source="hardware",experiment_id="test",hr_rest=71,hrr30=20,
                   exercise_end_timestamp=12,recovery_stop=72,state="COMPLETED")
            write(p/"summary.csv",[r])
            data=load(p)
            self.assertEqual(data["info"]["hrr30"],"20")
            self.assertFalse(data["models"])
            self.assertTrue(data["warnings"])

    def test_controls(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            base=generate(1,7,Path(folder),duration=30,control="positive",scenario="ideal",raw=True)
            r=records(base)
            self.assertEqual(len(load(r[0]["folder"],True)["signal"]),1500)
            self.assertGreater(float(r[0]["true_tau"]),float(r[9]["true_tau"]))

    def test_source_conflict(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            p=Path(folder)
            write(p/"summary.csv",[dict(source="simulation")])
            write(p/"heart_rate.csv",[dict(source="hardware")])
            with self.assertRaises(ValueError):
                load(p)
