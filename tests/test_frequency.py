"""Phase 3.1 合成波形、時間對齊及離線整合回歸。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np

from analysis_gui import Dashboard, prepare, plt
from analysis_report import export
from analysis_data import read
from frequency_analysis import analyze_frequency, spectrum, CFG
from serial_reader import FS


def wave(bpm=83):
    return 200*np.sin(2*np.pi*bpm*np.arange(FS*CFG.seconds)/(60*FS))


def samples():
    return [dict(estimated_sample_time=i/FS,ir_filtered=v,finger_detected=True,
                 gap=False,motion=False,bpm=83,signal_quality=.92,analysis_end=i/FS)
            for i,v in enumerate(wave())]


class Frequency(unittest.TestCase):
    def test_known(self):
        for bpm in (40,48,60,72,83,120,150,180,210):
            with self.subTest(bpm=bpm):
                self.assertAlmostEqual(spectrum(wave(bpm))[0]["bpm_freq"],bpm,delta=.1)

    def test_noisy_harmonics(self):
        y=wave(72)+.4*wave(144)+np.random.default_rng(1).normal(0,25,400)
        m=spectrum(y)[0]
        self.assertAlmostEqual(m["bpm_freq"],72,delta=.4)
        self.assertGreater(m["harmonic_power_ratio"],.05)
        self.assertGreater(m["spectral_snr_db"],0)
        self.assertTrue(0<m["spectral_entropy"]<1)

    def test_rejections(self):
        for key,value,reason in [("motion",True,"MOTION"),("gap",True,"DATA_GAP"),
                                 ("finger_detected",False,"NO_FINGER"),("segment_start",True,"SEGMENT_CHANGE")]:
            rows=samples()
            rows[55][key]=value
            r=analyze_frequency(rows)["windows"][0]
            self.assertEqual(r["reason"],reason)
            self.assertIsNone(r["bpm_freq"])
        rows=samples()
        del rows[30:48]
        self.assertEqual(analyze_frequency(rows)["windows"][0]["reason"],"DATA_GAP")

    def test_low_quality(self):
        for x in (np.zeros(400),np.random.default_rng(42).normal(0,100,400),wave(24)):
            rows=samples()
            for r,y in zip(rows,x):
                r["ir_filtered"]=y
            self.assertIsNone(analyze_frequency(rows)["windows"][0]["bpm_freq"])

    def test_quality_never_upgrades(self):
        rows=samples()
        r=analyze_frequency(rows)["windows"][0]
        self.assertEqual(r["reason"],"AGREE")
        self.assertLessEqual(r["enhanced_sqi"],r["sqi_time"])
        rows[-1]["bpm"]=166
        r=analyze_frequency(rows)["windows"][0]
        self.assertEqual(r["reason"],"DISAGREE")
        self.assertLess(r["enhanced_sqi"],.1)
        self.assertEqual(rows[-1]["bpm"],166)
        rows[-1]["bpm"]=None
        r=analyze_frequency(rows)["windows"][0]
        self.assertEqual(r["reason"],"NO_VALID_TIME_BPM")
        self.assertIsNone(r["enhanced_sqi"])

    def test_hr_only_and_short(self):
        for rows in ([],[{"bpm":80}],samples()[:300]):
            self.assertTrue(analyze_frequency(rows)["warning"])

    def test_stft_demo_export(self):
        with patch("serial.Serial",side_effect=AssertionError):
            bundle,n=prepare("fft-demo")
            spec=bundle[0]["spectrum"]
            windows=spec["windows"]
            self.assertEqual(len(windows),83)
            self.assertGreater(windows[0]["bpm_freq"],windows[-1]["bpm_freq"]+40)
            self.assertTrue(any(w["reason"]=="DATA_GAP" for w in windows))
            self.assertTrue(any(w["reason"]=="MOTION" for w in windows))
            app=Dashboard()
            self.addCleanup(plt.close,app.fig)
            self.addCleanup(app.close)
            app.bundle,app.total=bundle,n
            app.change(5)
            app.flip(1)
            self.assertEqual(app.page,1)
            with tempfile.TemporaryDirectory(dir=".") as d:
                folder=export(bundle,Path(d))
                rows=read(folder/"frequency_features.csv")
                self.assertEqual(len(rows),83)
                self.assertEqual(rows[0]["source"],"SIMULATION")
                self.assertTrue((folder/"figures/Frequency.png").exists())
