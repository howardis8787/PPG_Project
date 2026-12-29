"""可重跑的離線實驗，公開資料和測試資料不寫入硬體總表。"""
import json
import sys
from datetime import datetime
from uuid import uuid4

import pandas as pd
import sklearn

from ml_signals import ROOT, ARCHIVE, SHA, extract
from ml_models import agreement, quality, forecast, scores, QUALITY, INPUT, ENDS

OUT=ROOT/'analysis/public/pz2zzr8vhm-v1'
TABLES=['windows','agreement','quality','predictions','metrics']


def evaluate(df,notify=print):
    notify('Phase 4.2–4.3  ECG / SQI')
    q,stats=quality(df)
    notify('Phase 4.4–4.5  GroupKFold × 5')
    predictions=forecast(df)
    metrics=scores(predictions)
    if metrics.empty:
        raise ValueError("沒有可配對的預測結果")
    return [df,agreement(df),q,predictions,metrics],stats


def run(notify=print):
    notify("Phase 4.1  SHA-256 / Raw_Data")
    df=extract(ARCHIVE,notify)
    tables,stats=evaluate(df,notify)
    folder=OUT/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
    folder.mkdir(parents=True)
    for name,table in zip(TABLES,tables):
        table.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')
    meta=dict(source='public',doi='10.17632/pz2zzr8vhm.1',sha256=SHA,
              author="Shiyong Li",license="CC BY 4.0",
              transformed="250 Hz ECG, 50 Hz resampled PPG, ten-second non-overlapping windows",
              sqi_features=QUALITY,forecast_features=INPUT,window_ends=ENDS,
              records=df.groupby(["subject","condition"]).ngroups,
              subjects=int(df.subject.nunique()),usable_recovery=tables[3].groupby(["subject","condition"]).ngroups,
              created=folder.name,python=sys.version.split()[0],sklearn=sklearn.__version__,
              sqi=stats,split='GroupKFold 5 by subject',time_origin='recording start',
              target='mean ECG rate in trailing 10 s',seed=42)
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
    return tables,stats,folder


def latest():
    for p in sorted(OUT.glob('*/manifest.json'),reverse=True):
        meta=json.loads(p.read_text(encoding='utf-8'))
        if meta.get('source')=='public' and meta.get('sha256')==SHA:
            return [pd.read_csv(p.parent/(n+'.csv')) for n in TABLES],meta['sqi'],p.parent
    return None


if __name__=='__main__':
    tables,stats,path=run()
    print(path,stats)
    print(tables[1].to_string(index=False))
    print(tables[-1].to_string(index=False))
