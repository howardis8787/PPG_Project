"""只讀 60 秒跑步實測表，與正式伏地挺身資料分開。"""
import hashlib
import json
from collections import Counter
from math import isfinite
from openpyxl import load_workbook
from pushup8 import BOOK, PLAN8, STATES, METHOD8
from strategy import Trial

RUN_BOOK = BOOK.with_name('creatine_recovery_running_40_trials_simulated.xlsx')
SPORT = '跑步'
# 儲存時使用獨立方法名，避免與徒手紀錄或舊版 Running 混用。
RUN_METHOD8 = {'Run '+name:code for name,code in METHOD8.items()}
ALL_METHOD8 = {**METHOD8, **RUN_METHOD8}
RUN_SECONDS = 60
HEADER = '試次代碼 匿名編號 條件 休息方式 肌酸補充 測試日期 測試順序 實際休息秒數 前組距離(m) 後組距離(m) 狀態 保留率 規格一致 休息末RPE 補充天數 最近補充日期 靜息BPM 終點BPM 30秒BPM 60秒BPM 90秒BPM 120秒BPM 備註'.split()


def fingerprint(header, records):
    # 依試次內容確認更正範圍，排除 Excel 自動重算的保留率。
    values = [header]+[r[:11]+r[12:] for r in records]
    return hashlib.sha256(json.dumps(values, default=str).encode()).hexdigest()


def read_running(path=RUN_BOOK, *, strict=False):
    book = load_workbook(path, read_only=True)
    try:
        header, *records = book['試次紀錄'].values
    finally:
        book.close()
    if list(header) != HEADER:
        raise ValueError('跑步資料欄位不符，請檢查試次紀錄')
    confirmation = json.loads(RUN_BOOK.with_suffix('.confirmed.json').read_text())
    if confirmation['source'] != 'manual_confirmed' or fingerprint(header,records) != confirmation['digest']:
        raise ValueError('跑步試次與已確認版本不同，請重新核對來源')
    keys = Counter(r[1:3] for r in records)
    rows, errors = [], []
    for i, r in enumerate(records, 2):
        trial, pid, code, name, state = r[:5]
        sec, a, b = r[7:10]
        if code not in PLAN8 or pid not in ('P001','P002','P003','P004','P005') or trial != f'{pid}-{code}':
            why = '編號不符'
        elif keys[pid,code] != 1:
            why = '重複紀錄'
        elif (state,name) != (STATES[code[0]],PLAN8[code][1]) or r[10] != '納入' or r[12] != '是':
            why = '條件或狀態不符'
        elif not all(type(x) in (float,int) and isfinite(x) for x in (sec,a,b)) or a<=0 or b<0:
            why = '距離或時間無效'
        elif not 120<=sec<=(120 if strict else 124):
            why = '休息秒數不符'
        else:
            rows.append(Trial(trial,(pid,SPORT,0),code,sec,a,b,None,'manual_confirmed'))
            continue
        errors.append((i,why))
    return rows,errors
