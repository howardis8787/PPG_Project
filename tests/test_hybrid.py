"""只用暫存重建波形驗證來源隔離、推薦獨立及首頁分流。"""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_data import load, read
from dashboard import Home, APPS
from hybrid import prepare_copy, load_bundle, export, replay
from hybrid_gui import Dashboard
from strategy import Trial
from serial_reader import synthetic

KEY=('P099','伏地挺身',0)
UID='D1R2_T88_P099_B'


class Hybrid(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.store=self.root/'reconstructed'
        self.p=self.root/(UID+'_ppg.csv')
        with self.p.open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['source','estimated_sample_time','red_raw','ir_raw'])
            for i in range(600):
                writer.writerow(['hardware',i/50,*synthetic(i/50,90)])
        self.rows=[Trial('T88',KEY,'B',150,20,18,3,'',UID),
                   Trial('T89',KEY,'C',90,20,15,4,''),
                   Trial('T90',KEY,'A',95,20,16,3,'')]

    def test_source(self):
        original=self.p.read_bytes()
        dest=prepare_copy(self.p,self.store)
        self.assertEqual(self.p.read_bytes(),original)
        with self.assertRaises(ValueError):
            replay(self.p)
        for f in (dest,self.p):
            with self.assertRaises(ValueError):
                load(f)
        with self.assertRaises(FileExistsError):
            prepare_copy(self.p,self.store)
        s=replay(dest)
        self.assertEqual(s['source'],'reconstructed')
        self.assertIsNone(s['tau'])

    def test_matching_and_export(self):
        prepare_copy(self.p,self.store)
        with patch('hybrid.read_history',return_value=(self.rows,[])):
            bundle=load_bundle(store=self.store)
        self.assertEqual(list(bundle[1]),['T88'])
        with patch('hybrid.read_history',return_value=(self.rows[1:],[])):
            self.assertFalse(load_bundle(store=self.store)[1])
        path=export(bundle,self.root/'reports')
        other=export((self.rows,{},[]),self.root/'reports')
        self.assertEqual((path/'manual_performance.csv').read_bytes(),
                         (other/'manual_performance.csv').read_bytes())
        self.assertTrue((path/'RECONSTRUCTED_demo.csv').exists())
        self.assertFalse((other/'RECONSTRUCTED_demo.csv').exists())
        gui=Dashboard(bundle)
        self.addCleanup(plt.close,gui.fig)
        gui.toggle()
        gui.reload((self.rows,{},[]))
        gui.move(1)
        gui.reload(([],{},[]))
        gui.fig.canvas.draw()

    @patch('dashboard.subprocess.Popen')
    def test_home(self,spawn):
        h=Home()
        self.addCleanup(plt.close,h.fig)
        spawn.return_value.poll.return_value=None
        h.launch(0)
        h.launch(1)
        h.launch(0)
        self.assertEqual(spawn.call_count,1)
        spawn.return_value.poll.return_value=0
        for i in range(1,len(APPS)):
            h.launch(i)
            args=spawn.call_args.args[0]
            self.assertTrue(Path(args[1]).is_file())
            self.assertEqual(args[2:],list(APPS[i][2:]))
