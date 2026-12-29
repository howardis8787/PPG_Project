"""只在記憶體產生訊號，測試不依賴本機真實資料。"""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
from decision import decide, predict, history, fit_public
from decision_gui import DecisionView
from experiment_gui import demo_window
from ml_models import ENDS


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.summary = history(SimpleNamespace(store=SimpleNamespace(simulation=True)), None)[1]
        self.f = dict(zip(ENDS, [120,105,92,85]))

    def test_ranking(self):
        from strategy import best_available
        from pushup8 import plan_for
        plan=plan_for('N')
        partial={'N4':dict(retention=76), 'N2':dict(retention=76)}
        self.assertEqual(best_available(partial,plan)[0],'N2')
        self.assertEqual(decide(partial,70,None,{},plan=plan)[1],'N2')
        self.assertIsNone(best_available({},plan)[0])

    @patch('decision.fit_public',return_value={})
    @patch('decision.pulse_window',return_value={'valley':90})
    @patch('decision.quality',return_value={'valid_ratio':.99,'data_gap_count':0})
    def test_jitter(self,*mocks):
        exp=SimpleNamespace(times={'exercise_end_timestamp':0},stats={'hr_rest':70},
            store=SimpleNamespace(simulation=False))
        for gap in (.05014,.081):
            grid=np.arange(1500)/50
            grid[1:10]=np.linspace(gap,.18,9)
            exp.rows=[dict(source='hardware',red_raw=1,ir_raw=2,estimated_sample_time=t) for t in grid]
            if gap<.08:
                predict(exp)
            else:
                with self.assertRaises(ValueError):
                    predict(exp)

    def test_policy(self):
        self.assertEqual(decide(self.summary,70,150,self.f)[:2], ('C','B'))
        self.assertEqual(decide(self.summary,70,150,self.f,recovery=55)[1], 'C')
        self.assertIsNone(decide(self.summary,70,150,self.f,recovery=85)[1])
        self.assertIsNone(decide(self.summary,70,150,self.f,target=95)[1])
        self.assertIsNone(decide({},70,150,self.f)[1])

    def test_no_fallback(self):
        for end in (None,70,78,float('nan')):
            self.assertIsNone(decide(self.summary,70,end,self.f)[1])
        for f in ({},dict(self.f, **{'x':1})):
            f[90] = np.nan
            self.assertIsNone(decide(self.summary,70,150,f)[1])

    @patch('decision.read_history',return_value=([],[]))
    def test_key(self, read):
        e = SimpleNamespace(store=SimpleNamespace(simulation=False),
            s=dict(participant_id='P008',exercise_type='curl',mode='Fitness'))
        self.assertEqual(history(e,'6')[0], ('P008','啞鈴彎舉',6))
        read.assert_called_once()

    @patch('decision.latest',return_value=None)
    def test_absent(self, latest):
        fit_public.cache_clear()
        with self.assertRaises(ValueError):
            fit_public()

    @patch('decision.fit_public')
    def test_demo(self, fit):
        class Model:
            def __init__(self,t):
                self.t=t

            def predict(self,x):
                assert x.shape == (1,4)
                return [self.t]

        fit.return_value = {t:(Model(v),40,210) for t,v in self.f.items()}
        a=demo_window()
        self.addCleanup(plt.close,a.fig)
        e=a.exp
        a.clock=lambda:50
        d=DecisionView(a)
        self.addCleanup(plt.close,d.fig)
        self.assertIsNone(d.pick)
        a.device.advance(e,81)
        a.clock=lambda:81
        d.refresh()
        self.assertEqual(d.pick,'B')
        a.decision=d
        a.update()
        self.assertIn('90s  105.0',a.ml_line.get_text())
        self.assertTrue(any(line.get_label()=='ML prediction' for line in a.curve.lines))
        self.assertIn('119',d.clock_label.get_text())
        d.adjust('recovery',-20)
        self.assertEqual(d.pick,'C')
        fit.assert_called_once()
        e.disconnected=True
        d.refresh()
        self.assertIsNone(d.pick)
        e.rows[100]['gap']=True
        with self.assertRaises(ValueError):
            predict(e)
        e.rows[100]['source']='reconstructed'
        with self.assertRaisesRegex(ValueError,'來源'):
            predict(e)

    def test_first_predicted_window(self):
        from decision import first_target
        ratios=dict(zip(ENDS,[35,70,65,85]))
        self.assertEqual(first_target(ratios,70),90)
        self.assertEqual(first_target(ratios,75),150)
        self.assertIsNone(first_target(ratios,90))
        self.assertIsNone(first_target({},70))
        ratios[60]=np.nan
        self.assertIsNone(first_target(ratios,70))

    # Demo 終點 160、基準約 70，70% 與 75% 分別對應 97 和 92.5 BPM。
    @patch('decision_gui.predict',return_value=dict(zip(ENDS,[120,105,95,85])))
    def test_new_user_clock(self,model):
        a=demo_window()
        self.addCleanup(plt.close,a.fig)
        e=a.exp
        a.device.advance(e,81)
        a.clock=lambda:81
        d=DecisionView(a)
        self.addCleanup(plt.close,d.fig)
        d.toggle_history()
        self.assertIsNone(d.pick)
        self.assertEqual(d.eta,120)
        self.assertIn('89 秒',d.countdown.get_text())
        d.adjust('recovery',5)
        self.assertEqual(d.eta,150)
        self.assertIn('119 秒',d.countdown.get_text())
        d.adjust('recovery',10)
        self.assertIsNone(d.eta)
        d.adjust('recovery',-10)
        e.disconnected=True
        d.refresh()
        self.assertIsNone(d.eta)
        e.disconnected=False
        e.end['hr_end']=None
        d.refresh()
        self.assertIsNone(d.eta)
        e.end['hr_end']=160
        e.act('End Recovery',81)
        d.refresh()
        self.assertIn('停止倒數',d.countdown.get_text())
        model.assert_called_once()
