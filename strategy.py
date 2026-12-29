"""Phase 4.7 人工紀錄。只比較同人、同動作、同負重的歷史結果。"""
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from uuid import uuid4

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / 'outputs/fitness3d/PPG_三天正式實驗.xlsx'
PLAN = {'A': ('F1', '坐姿自然休息', 90), 'B': ('F1', '坐姿自然休息', 150),
        'C': ('F4', '節律呼吸', 90)}
FIELDS = '試次 匿名編號 動作 條件 實行策略 實際休息秒數 前組負重_kg 後組負重_kg 前組合格次數 後組合格次數 動作規格相同 執行狀態'.split()
FIELDS = [s.replace('_',' ') for s in FIELDS]


@dataclass(frozen=True)
class Trial:
    trial: str
    key: tuple
    code: str
    seconds: float
    first: int
    second: int
    rpe: object
    note: str
    recording: str = ""

    @property
    def retention(self):
        return self.second / self.first * 100


def parse(row):
    trial, person, exercise, code, method, seconds, kg, after, first, second, same, status = (
        row[k] for k in FIELDS)
    if status != '完成' or same != '是':
        raise ValueError('未完成或動作規格不一致')
    if not re.fullmatch(r'P[0-9]{3,8}',str(person)) or exercise not in ('啞鈴彎舉','伏地挺身'):
        raise ValueError('請核對匿名編號與動作')
    if code not in PLAN:
        raise ValueError('未知條件')
    expected, _, planned = PLAN[code]
    if str(method).split('_')[0] != expected or ('_' in str(method) and not str(method).endswith(f'({planned}s)')):
        raise ValueError('策略與條件不符')
    if not all(type(x) in (float,int) and math.isfinite(x) for x in (seconds,kg,after,first,second)):
        raise ValueError('缺少秒數、負重或次數')
    if kg != after or kg < 0 or seconds <= 0 or first <= 0 or second < 0 or first%1 or second%1:
        raise ValueError('負重不一致或秒數、次數異常')
    rpe = row.get('休息末 RPE')
    if type(rpe) not in (int,float) or not 0 <= rpe <= 10:
        rpe = None
    return Trial(str(trial),(person,exercise,kg),code,seconds,int(first),int(second),rpe,
                 str(row.get('偏離或缺測原因') or ''), str(row.get('量測檔名或實驗編號') or '').strip())


def read_history(path=DEFAULT):
    wb = load_workbook(path,read_only=True,data_only=True)
    try:
        if '人工紀錄' not in wb.sheetnames:
            raise ValueError('找不到「人工紀錄」工作表')
        it = iter(wb['人工紀錄'].values)
        names = next(it,())
        if any(names.count(k)!=1 for k in FIELDS):
            raise ValueError('欄位缺漏或重複，請使用三天正式實驗格式')
        rows = [(i,dict(zip(names,r))) for i,r in enumerate(it,2) if any(v is not None for v in r)]
    finally:
        wb.close()
    counts = Counter(r['試次'] for _,r in rows)
    records, excluded = [], []
    for i,r in rows:
        try:
            if not r['試次'] or counts[r['試次']]!=1:
                raise ValueError('試次空白或重複')
            records.append(parse(r))
        except ValueError as exc:
            excluded.append((i,str(exc)))
    return records,excluded


def compare(records,key,plan=PLAN):
    # 先以次數重算每筆比例，再平均。其他人的資料不參與排序。
    result = {}
    for code,(_,method,planned) in plan.items():
        rows = [r for r in records if r.key==key and r.code==code]
        if not rows:
            continue
        rpes = [r.rpe for r in rows if r.rpe is not None]
        result[code] = dict(method=method,planned=planned,n=len(rows),
            seconds=mean(r.seconds for r in rows),retention=mean(r.retention for r in rows),
            rpe=mean(rpes) if rpes else None,rows=rows)
    return result


def best_available(summary, plan):
    """依已有的同類歷史排序，保留率同分時取較短時間、較小代碼。"""
    available = {k:summary[k] for k in plan if k in summary and math.isfinite(summary[k]['retention'])}
    if not available:
        return None, '尚無同類歷史紀錄'
    top = max(v['retention'] for v in available.values())
    tied = sorted((k for k,v in available.items() if math.isclose(v['retention'],top)),
                  key=lambda k:(plan[k][2], k))
    note = '、'.join(plan[k][1] for k in tied) + (' 並列最高' if len(tied)>1 else ' 最高')
    return tied[0], f'{note} {top:.1f}%  ·  已有 {len(available)}/{len(plan)} 種紀錄'


def choose(summary,target=None,plan=PLAN):
    """預設依歷史保留率排序。指定目標時先篩選，再比較計畫休息時間。"""
    if set(summary)!=set(plan):
        return None,'缺少可比條件，暫不排序'
    options=list(summary)
    if target is not None:
        if not math.isfinite(target) or target<=0:
            raise ValueError('目標須為正值')
        options=[k for k in options if summary[k]['retention']>=target]
        if not options:
            return None,'沒有歷史平均保留率達標的條件'
        options=[k for k in options if summary[k]['planned']==min(summary[j]['planned'] for j in options)]
    best=max(summary[k]['retention'] for k in options)
    tied=[k for k in options if math.isclose(summary[k]['retention'],best)]
    pick=min(tied,key=lambda k:summary[k]['planned'])
    if len(tied)>1:
        return pick,'、'.join(tied)+' 表現並列，優先較短條件，同時長依代碼列首項'
    return pick,'歷史平均保留率最高' if target is None else '歷史達標條件中，先選較短時間，再比保留率'


def export(records,excluded,folder=ROOT/'exports'):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/('fitness_history_'+uuid4().hex[:10]+'.csv')
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['編號','動作','負重 kg','條件','策略','預定秒數','平均實際秒數','紀錄數',
                         '平均保留率 %','休息末 RPE','表現優先首選','排序說明','偏離註記筆數','全表排除筆數'])
        for key in sorted({r.key for r in records}):
            stats=compare(records,key)
            best,why=choose(stats)
            for code,v in stats.items():
                writer.writerow([*key,code,v['method'],v['planned'],v['seconds'],v['n'],v['retention'],
                                 v['rpe'],best,why,sum(bool(r.note) for r in v['rows']),len(excluded)])
    return path
