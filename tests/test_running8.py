import json
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
from running8 import read_running, RUN_BOOK, SPORT
from pushup8_gui import Pushups
from pushup8 import summary8
from dashboard import Home

class RunningProtocol(unittest.TestCase):
    def test_running_flow(self):
        from types import SimpleNamespace as S
        from experiment_gui import App, Simulator
        from experiment import Experiment
        from running8 import RUN_METHOD8
        from decision_gui import DecisionView
        args=S(simulate=70.,fast=False,no_save=True,initial=160.,tau=45.,delay=0.,artifact='none')
        a=App(args)
        self.addCleanup(plt.close,a.fig)
        a.select_eight()
        a.select_eight(True)
        a.select_eight(True)
        self.assertEqual(RUN_METHOD8[a.fields['method']],'N2')
        a.fields.update(participant_id='P001',baseline_s='20',distance='250',next_distance='225',
                        incline='0',next_incline='0')
        e=a.exp=Experiment(a.fields,True,None)
        sim=Simulator(args)
        e.act('Start Baseline',0)
        sim.advance(e,30)
        e.act('Start Exercise',30)
        sim.advance(e,90)
        e.act('End Exercise / Start Recovery',90)
        sim.advance(e,211)
        with self.assertRaises(ValueError):
            e.act('Record Next Performance',212,dict(a.fields,duration='30'))
        e.act('Record Next Performance',213,a.fields)
        e.act('Save Experiment',214,a.fields)
        self.assertEqual(e.summary['retention_pct'],90)
        a.clock=lambda:215
        a.change('Performance')
        self.assertTrue(any(getattr(w,'label',None) and w.label.get_text()=='ML / Strategy' for w in a.widgets))
        d=DecisionView(a)
        self.addCleanup(plt.close,d.fig)
        self.assertEqual(d.pick,'N3')
        self.assertTrue(d.running)
        a.click('New Experiment')
        self.assertEqual(a.fields['duration'],'60')
        a.select_eight()
        self.assertEqual(a.fields['exercise_type'],'pushup')

