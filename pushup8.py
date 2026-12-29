"""伏地挺身 4×2。肌酸為已確認的分層資料，不是可由系統推薦的處置。"""
from collections import Counter
from datetime import date
from pathlib import Path
from math import isfinite
from openpyxl import load_workbook
from strategy import Trial, compare

LEGACY = Path(__file__).resolve().parent / 'outputs/pushup8/伏地挺身八條件.xlsx'
BOOK = LEGACY.parent.parent / 'pushup8_confirmed/伏地挺身八條件_正式.xlsx'
SIM_BOOK = LEGACY.parent.parent / 'pushup8_v2/伏地挺身八條件_模擬.xlsx'
REST = 120
STATES = {'N':'無', 'Y':'有'}
NAMES = ['站立', '坐姿', '步行', '收操']
PLAN8 = {f'{s}{i}': (s, name, REST) for s in STATES for i,name in enumerate(NAMES,1)}
METHOD8 = {f"{s}{i} {en} Cr{'+' if s=='Y' else '-'}": f'{s}{i}'
           for s in STATES for i,en in enumerate(('Stand','Sit','Walk','Cool'),1)}
HEAD = '試次 匿名編號 條件 休息方式 肌酸分層 日期 順序 確認肌酸 實休秒 前組合格 後組合格 規格一致 狀態'.split()


def plan_for(code):
    return {k:v for k,v in PLAN8.items() if k[0]==code[0]}


def read8(path=BOOK, *, strict=False):
    # 只對已確認 v2 批次使用實際觀察範圍，舊格式仍限 120 秒。
    return _read(path, False, strict)


def read_simulation(path=SIM_BOOK):
    """只供模擬頁面顯示，必須保留來源欄及逐筆模擬標記。"""
    return _read(path, True)


def _read(path, simulation, strict=False):
    expected = HEAD.copy()
    if simulation:
        expected[7] = '肌酸分層副本'

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        it = iter(wb['試次紀錄'].values)
        header = list(next(it, ()))
        if header[:len(HEAD)] != expected or (simulation and header[24:25]!=['資料來源']):
            raise ValueError('試次紀錄欄位不符')
        confirmed = not simulation and header[24:26]==['資料來源','來源更正']
        data = []
        for i,r in enumerate(it,2):
            if not any(x is not None for x in r[5:13]):
                continue
            if simulation:
                if len(r)<26 or r[24]!='simulation' or '模擬資料' not in str(r[25]):
                    raise ValueError(f'第 {i} 列缺少模擬標記，拒絕混合資料')
            elif any('模擬資料' in str(v) or str(v).lower()=='simulation' for v in r[13:]):
                raise ValueError('正式檔含模擬紀錄')
            elif confirmed and (len(r)<26 or r[24]!='manual_confirmed' or not r[25]):
                raise ValueError(f'第 {i} 列缺少人工實測來源更正紀錄')
            data.append((i,r[:13]))
    finally:
        wb.close()
    def accept_seconds(sec):
        if simulation:
            return sec >= REST
        return REST <= sec <= 124 if confirmed and not strict else sec == REST

    ids = Counter(r[0] for _,r in data)
    pairs = Counter((r[1],r[2]) for _,r in data)
    rows, errors = [], []
    for i,r in data:
        trial,pid,k,name,state,day,order,actual,sec,a,b,same,status = r
        if k not in PLAN8 or pid not in [f'P00{j}' for j in range(1,6)] or trial != f'{pid}-{k}':
            why = '編號或條件不符'
        elif ids[trial]!=1 or pairs[pid,k]!=1:
            why = '重複試次'
        elif name != PLAN8[k][1] or state != STATES[k[0]] or actual != state:
            why = '方式或肌酸狀態未確認'
        elif status!=('納入' if simulation else '完成') or same!='是':
            why = '未完成或規格不同'
        elif not isinstance(day,date) or not all(type(v) in (int,float) and isfinite(v) for v in (order,sec,a,b)):
            why = '日期、順序、秒數或次數缺漏'
        elif order<1 or order%1 or not accept_seconds(sec) or a<=0 or b<0 or a%1 or b%1:
            why = '順序、休息時間或次數不符'
        else:
            rows.append(Trial(trial,(pid,'伏地挺身',0),k,sec,int(a),int(b),None,'simulation' if simulation else ('manual_confirmed' if confirmed else '')))
            continue
        errors.append((i,why))
    return rows,errors


def summary8(rows,pid,code):
    return compare(rows,(pid,'伏地挺身',0),plan_for(code))
