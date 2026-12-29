"""僅用合成信號及暫存輸出，不讀取公開資料或硬體紀錄。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import ml_pipeline
import ml_gui
from ml_signals import window,segments,extract
from ml_models import examples,splits,quality,INPUT,QUALITY,ENDS


def synthetic(bpm=90):
    t=np.arange(2500)/250
    phase=(t*bpm/60+.5)%1-.5
    ecg=np.exp(-(phase/.025)**2)
    ir=12000-500*np.cos(2*np.pi*t*bpm/60)
    return np.column_stack([ecg,ir*.7,ir])


def dataset():
    rows=[]
    for s in range(10):
        for c in [1,2,3]:
            for t in range(10,181,10):
                hr=65+s+30*(c-1)*np.exp(-t/(30+s))
                error=9 if (t//10+s)%5==0 else 1
                rows.append(dict(subject=s,condition=c,end=t,valley=hr+error,
                                 ecg=hr,fft=hr,cv=.04,amp=80,corr=.8,power=.7,delta=error))
    return pd.DataFrame(rows)


class TestML(unittest.TestCase):
    def test_known(self):
        for bpm in [60,90,135,165]:
            for sign in [-1,1]:
                result=window(sign*synthetic(bpm))
                for method in ['ecg','valley','fft']:
                    self.assertAlmostEqual(result[method],bpm,delta=4)

    def test_missing(self):
        for name in ['ecg','valley','fft']:
            self.assertTrue(np.isnan(window(np.zeros((2500,3)))[name]))
        data=np.tile(synthetic(),(3,1))
        data[3000]=np.nan
        self.assertEqual([r['end'] for r in segments(data,1,2)],[10,30])

    def test_invalid_archive(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            p=Path(tmp)/'fake.zip'
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                extract(p)

    def test_no_leakage(self):
        d=dataset()
        original=examples(d)
        d.loc[(d.condition>1)&(d.end>30),'valley']=42
        d['ecg']=111
        pd.testing.assert_frame_equal(original[INPUT],examples(d)[INPUT])
        self.assertNotIn('ecg',QUALITY)
        for train,test in splits(d):
            self.assertFalse(set(d.subject.iloc[train]) & set(d.subject.iloc[test]))
        with self.assertRaises(ValueError):
            list(splits(d[d.subject<4]))

    def test_single_class(self):
        d=dataset()
        d.valley=d.ecg
        q,s=quality(d)
        self.assertIsNone(s['auc'])
        self.assertTrue(q.probability.isna().all())

    def test_dashboard(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp, patch.object(ml_pipeline,'OUT',Path(tmp)), patch.object(ml_pipeline,'extract',return_value=dataset()):
            tables,stats,path=ml_pipeline.run(lambda _:None)
            self.assertEqual(len(tables[3]),20*len(ENDS))
            self.assertEqual(tables[3].groupby('subject').fold.nunique().max(),1)
            self.assertEqual(len(tables[4]),16)
            gui=ml_gui.Dashboard()
            try:
                for tab in range(4):
                    gui.change(tab)
                    gui.fig.canvas.draw()
                gui.toggle_actual()
                self.assertTrue(gui.reveal)
                gui.change(3,1)
                self.assertFalse(gui.reveal)
            finally:
                gui.pool.shutdown()
                ml_gui.plt.close(gui.fig)
