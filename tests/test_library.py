"""離線首頁、單次摘要及完整示範的測試。"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import matplotlib
matplotlib.use("Agg")
from analysis_data import write
from analysis_gui import Dashboard,prepare,plt
from analysis_library import history,unavailable,recording_stats


class Library(unittest.TestCase):
    def test_history(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root=Path(tmp)
            folder=root/"hardware"
            folder.mkdir()
            for day in ("01","03"):
                write(folder/f"hardware_202612{day}_120000_test.csv",
                      [dict(source="hardware",estimated_sample_time=i/50,bpm=75,signal_quality=.8,
                            finger_detected=True) for i in range(101)])
            entries=history(root)
            self.assertEqual(entries[0]["date"],"2026-12-03 12:00:00")
            self.assertAlmostEqual(entries[0]["ratio"],1)
            self.assertEqual(entries[0]["bpm"],75)
            b,_=prepare(entries[0]["path"])
            self.assertEqual(set(unavailable(b)),{2,3,4,5})
            self.assertEqual(recording_stats(b[0]["signal"])["duration"],2)

    def test_demo_and_home(self):
        app=Dashboard()
        self.addCleanup(plt.close,app.fig)
        self.addCleanup(app.close)
        app.library_job.result(timeout=20)
        app.tick()
        app.choose("fft-demo")
        app.future.result(timeout=20)
        app.tick()
        self.assertEqual(app.tab,5)
        app.change(0)
        app.hover(SimpleNamespace(inaxes=next(iter(app.hints))))
        self.assertIn("運動",app.footer.get_text())
        app.change(1)
        self.assertEqual(app.position,10.)
        app.library()
        app.choose("full-demo")
        app.future.result(timeout=40)
        app.tick()
        self.assertEqual(app.total,144)
        self.assertFalse(unavailable(app.bundle))
        self.assertEqual(app.bundle[0]["info"]["source"],"simulation")
        for i in range(7):
            app.change(i)
            self.assertEqual(app.tab,i)
