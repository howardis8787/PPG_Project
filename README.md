# PPG Project

個人化運動恢復研究工具 · Python / ESP32-S3 / MAX30102

記錄紅光與紅外光訊號、偵測脈搏波谷、分析運動後心率變化，並比較不同休息方式的歷史表現。僅供研究與教學，無法判定醫療狀態或運動安全。

## 快速開始

使用 64 位元 Python 3.9–3.12。macOS 執行 install_mac.command，再開啟 run_dashboard.command。Windows 執行 install_windows.bat，再開啟 run_dashboard.bat。亦可使用以下命令。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python dashboard.py
```

無硬體時，選「示範與舊版」的即時恢復示範，或執行下列命令。

```sh
.venv/bin/python ppg_monitor.py --simulate 90
.venv/bin/python -m unittest discover -v
```

## 硬體與分析

- 預先燒錄 ESP32-S3，使用 MAX30102（SDA 8、SCL 9），115200 baud，每行輸出 Red,IR，名目 50 Hz。本倉庫未含韌體。
- 正式實驗支援徒手伏地挺身及 60 秒跑步，紀錄基線、運動、恢復及前後組表現。詳見[操作手冊](README_組員版.md)。
- ML / Strategy 歷史回放可切換 Persistence、Exponential、Ridge、Random Forest。心率預測和個人歷史保留率排名分開計算。未經跨裝置或跨運動驗證。
- 公開資料分析使用 Li, S. (2026), [Mendeley Data v1](https://doi.org/10.17632/pz2zzr8vhm.1)，CC BY 4.0。請自行取得資料，執行 ml_pipeline.py --help 查看參數。Ridge 和隨機森林需本機公開資料分析結果。

## 資料與授權

不含人體實驗資料、團隊試算表、模型報告或公開資料集。部分歷史比較功能需要使用者自行提供符合格式的本機資料。請勿將任何受試者資料、憑證或匯出結果加入版本控制。團隊程式碼暫未指定授權條款。
