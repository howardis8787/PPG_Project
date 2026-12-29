"""八條件只使用記憶體測試紀錄，不覆寫本機工作簿。"""
from datetime import date
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

from experiment import setup
from pushup8 import PLAN8, METHOD8, STATES, HEAD, read8, plan_for
from decision import history, decide
from strategy import choose


def raw(k,n):
    return [f'P001-{k}','P001',k,PLAN8[k][1],STATES[k[0]],date(2026,12,1),
            n,STATES[k[0]],120,20,n,'是','完成']


class Eight(unittest.TestCase):
    def data(self,items):
        wb=MagicMock()
        wb['試次紀錄'].values=[HEAD,*items]
        with patch('pushup8.load_workbook',return_value=wb):
            return read8()

    def test_all(self):
        rows,errors=self.data([raw(k,i+14) for i,k in enumerate(PLAN8)])
        self.assertEqual((len(rows),errors),(8,[]))
        for method,code in METHOD8.items():
            settings=dict(method=method,exercise_type='pushup',mode='Fitness',participant_id='P001',
                          session=1,set_number=1,baseline_s=60,recovery_s=120)
            exp=SimpleNamespace(store=SimpleNamespace(simulation=False),s=setup(settings))
            with patch('decision.read8',return_value=(rows,[])):
                _,summary=history(exp,0)
            plan=plan_for(code)
            self.assertEqual(set(summary),set(plan))
            self.assertEqual(len(summary),4)
            best=code[0]+'4'
            f={60:110,90:100,120:90,150:85}
            self.assertEqual(decide(summary,70,150,f,plan=plan)[:2],(best,best))
            f[120]=110
            self.assertEqual(decide(summary,70,150,f,plan=plan)[1],best)
            self.assertEqual(decide(summary,70,None,{},target=100,plan=plan)[1],best)
            summary.pop(code)
            self.assertIsNone(choose(summary,80,plan)[0])
            with self.assertRaises(ValueError):
                setup(dict(settings,exercise_type='curl'))
            with self.assertRaises(ValueError):
                setup(dict(settings,recovery_s=90))

    def test_reject(self):
        for i,value in [(7,'有'),(7,'不確定'),(8,90),(9,0),(10,None),(11,'否'),(12,'中止')]:
            r=raw('N1',12)
            r[i]=value
            self.assertFalse(self.data([r])[0])
        r=raw('N1',12)
        self.assertEqual(len(self.data([r,r])[1]),2)
        r[10]=0
        self.assertEqual(self.data([r])[0][0].retention,0)

    @patch('decision.read8',side_effect=AssertionError)
    def test_demo(self,read):
        for m,k in METHOD8.items():
            e=SimpleNamespace(store=SimpleNamespace(simulation=True),s={'method':m})
            self.assertEqual(set(history(e,None)[1]),set(plan_for(k)))

    def test_v2_separation(self):
        from pushup8 import read_simulation
        header=HEAD.copy()+['']*11+['資料來源','偏離與備註']
        header[7]='肌酸分層副本'
        trial=raw('N1',16)+[None]*11+['simulation','模擬資料']
        trial[8],trial[12]=124,'納入'
        wb=MagicMock()
        wb['試次紀錄'].values=[header,trial]
        with patch('pushup8.load_workbook',return_value=wb):
            self.assertEqual(read_simulation()[0][0].seconds,124)
            with self.assertRaises(ValueError):
                read8()
            trial[8]=119
            self.assertFalse(read_simulation()[0])
            trial[24]='hardware'
            with self.assertRaises(ValueError):
                read_simulation()

    def test_confirmed_duration_and_source(self):
        h=HEAD+['']*11+['資料來源','來源更正']
        r=raw('N2',18)+[None]*11+['manual_confirmed','團隊確認']
        wb=MagicMock()
        wb['試次紀錄'].values=[h,r]
        with patch('pushup8.load_workbook',return_value=wb):
            for sec in (119,120,121,124,125):
                r[8]=sec
                self.assertEqual(bool(read8()[0]),120<=sec<=124)
                self.assertEqual(bool(read8(strict=True)[0]),sec==120)
            r[24]='simulation'
            with self.assertRaises(ValueError):
                read8()
