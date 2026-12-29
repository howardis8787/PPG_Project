"""歷史建議測試只使用暫存資料。"""
import unittest
import tempfile
from pathlib import Path
from openpyxl import Workbook
from strategy import Trial, compare, choose, export, read_history, FIELDS
from strategy_gui import Dashboard, plt

KEY=('P001','啞鈴彎舉',8)


def samples():
    return [Trial(code,KEY,code,sec,20,count,4,'') for code,sec,count in
            [('A',92,15),('B',152,18),('C',93,16)]]


class StrategyTest(unittest.TestCase):
    def test_priorities(self):
        s=compare(samples(),KEY)
        self.assertEqual(choose(s)[0],'B')
        self.assertEqual(choose(s,80)[0],'C')
        self.assertIsNone(choose(s,95)[0])
        self.assertIsNone(choose(compare(samples()[:2],KEY))[0])

    def test_tie_and_isolation(self):
        trials=samples()+[Trial('other',('P002','啞鈴彎舉',8),'B',150,20,20,1,''),
                          Trial('x',KEY,'A',91,20,21,None,'')]
        s=compare(trials,KEY)
        self.assertEqual(s['A']['retention'],90)
        self.assertEqual(s['B']['n'],1)
        self.assertEqual(choose(s)[0],'A')
        self.assertIn('並列',choose(s)[1])

    def test_import_and_view(self):
        with tempfile.TemporaryDirectory(dir='.') as d:
            path=Path(d)/'測試 檔.xlsx'
            w=Workbook()
            sheet=w.active
            sheet.title='人工紀錄'
            sheet.append(FIELDS)
            for t in samples():
                sheet.append([t.trial,*KEY[:2],t.code,'F4' if t.code=='C' else 'F1',t.seconds,8,8,20,t.second,'是','完成'])
            for trial,kg in [('d',9),('e',8),('e',8)]:
                sheet.append([trial,*KEY[:2],'A','F1',90,8,kg,20,20,'是','完成'])
            w.save(path)
            rows,bad=read_history(path)
            self.assertEqual((len(rows),len(bad)),(3,3))
            self.assertTrue(export(rows,bad,Path(d)).is_file())
            gui=Dashboard(path)
            try:
                gui.set_mode(True,5)
                gui.fig.canvas.draw()
                gui.path=Path(d)/'missing.xlsx'
                gui.reload()
                self.assertFalse(gui.keys)
            finally:
                plt.close(gui.fig)
