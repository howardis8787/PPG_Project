"""弱脈動、接觸漂移與雙通道備援。"""
import unittest
import numpy as np
from signal_processing import Processor, Config
from serial_reader import Sample,FS


def run(assist=True, red=True, noise=False):
    proc=Processor(Config(contact_assist=assist))
    rng=np.random.default_rng(42)
    rows=[]
    for i in range(20*FS):
        t=i/FS
        pulse=-45*np.cos(t*2*np.pi*1.4)
        drift=100*np.sin(t*2*np.pi*.45)
        ir=110000+pulse+drift
        ref=87000+.42*pulse+.52*drift if red else 87000
        if noise:
            ref,ir=87000+rng.normal()*60,110000+rng.normal()*60
        rows.append(proc.push(Sample(i,t,t,round(ref),round(ir),False,FS)))
    return proc,rows


class Contact(unittest.TestCase):
    def test_drift(self):
        _,old=run(False)
        _,new=run()
        values=[r["bpm"] for r in new if r["bpm_method"]=="IR+Red"]
        self.assertFalse(any(r["bpm"] for r in old))
        self.assertGreater(len(values),700)
        self.assertLess(np.max(np.abs(np.array(values)-84)),4)
        for a,b in zip(old,new):
            self.assertEqual(a["ir_filtered"],b["ir_filtered"])
            if b["bpm"]:
                self.assertGreaterEqual(b["signal_quality"],.60)
                self.assertAlmostEqual(b["analysis_end"]-b["analysis_start"],3.98)

    def test_reject_uncorroborated(self):
        for params in (dict(red=False),dict(noise=True)):
            _,rows=run(**params)
            self.assertFalse(any(r["bpm"] for r in rows))

    def test_reset(self):
        for gap,ir in ((False,7000),(True,110000),(False,130000)):
            proc,rows=run()
            self.assertTrue(rows[-1]["bpm"])
            out=proc.push(Sample(1000,20,20,87000,ir,gap,FS))
            self.assertIsNone(out["bpm"])
            self.assertFalse(out["bpm_method"])
