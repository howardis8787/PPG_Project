# PPG Project v1.0 組員操作手冊

適用於已燒錄的 ESP32-S3 + MAX30102。請維持現有接線和韌體。研究資料僅供運動表現分析，不能判定醫療或運動安全。

## 第一次安裝

1. 將 ZIP 完整解壓到自己可寫入的本機資料夾。中文名稱和空格皆可。Windows 建議用短路徑，避免深層資料夾過長。不要在壓縮檔內直接執行。
2. 建議先從 [Python 官網](https://www.python.org/downloads/) 安裝 64 位元 Python 3.12。支援的腳本版本為 CPython 3.9～3.12。Windows 10/11 x64 請勾選 Python Launcher、Add Python to PATH、pip 和 Tcl/Tk。macOS 選 universal2 安裝程式。無需安裝 VS Code 或 Arduino IDE。
3. 保持連網，雙擊對應的安裝檔。看到 PPG installation complete 後即可使用。首次安裝會在本資料夾建立 .venv，請勿複製別台電腦的 .venv。搬移專案後請在新解壓的目錄重新安裝。
4. macOS 如果因下載來源而阻擋，先確認來源可信，再依系統提示於「隱私權與安全性」允許指定腳本。若解壓工具遺失執行權限，用內建封存工具重新解壓，或在專案資料夾執行 `chmod +x *.command`。

|用途|Windows 10/11|macOS|
|---|---|---|
|第一次安裝|install_windows.bat|install_mac.command|
|測試感測器|run_monitor.bat|run_monitor.command|
|正式實驗|run_experiment.bat|run_experiment.command|
|分析、匯出|run_analysis.bat|run_analysis.command|

## 接上同一塊板子

用可傳輸資料的 USB 線連接。關閉其他占用序列埠的程式。啟動 Monitor，按 Refresh，點選下拉選單。只有一個埠時會預選。多個埠時，可比較拔除及接上後新增的項目。Windows 常見 COM3 或 COM4，Mac 常見 /dev/cu.usbmodem 或 /dev/cu.usbserial 開頭。請勿選藍牙耳機。

按 Connect 測試 115200 baud 的 Red,IR 封包。測試成功會先釋放連線，進入主視窗，按 Start 或 Start Baseline 才重新開埠收訊。手臂放桌面，指腹輕放並遮住感測區，觀察約 20 秒，確認 Finger、穩定 BPM、SQI 和接近 50 Hz 的接收率。按 Stop 並關閉 Monitor 再開 Experiment。要換裝置請結束當次操作再重開。

## 完成一次實驗

1. 開 Experiment，選埠並 Connect。在 Setup 填分配到的匿名編號（例如 P001）、相同規範的運動名稱、Session、Set Number、Fitness 或 Running 和休息方法。避免姓名及聯絡資料。按實驗計畫設定 Baseline 和 Recovery，試流程可填 60 秒和 180 秒。
2. 按 Start Baseline。WARMUP 不計時。正式基準要有至少 70% 有效資料，失敗可按 Extend Baseline 追加 30 秒。READY 後按 Start Exercise。
3. 運動結束瞬間按 End Exercise / Start Recovery，立刻穩定接觸感測器。若運動時手指離開，只有取得同步終點心率時才在 Performance 填 Sync end BPM 並按 Apply synced end BPM。缺值留白，勿使用事後第一筆代替。
4. 觀察 Live HR。終點心率缺失、有效資料不足或模型不穩時預測會顯示 N/A。實驗倒數和心率預估達標時間不同。達標不代表可以繼續運動。
5. 按研究安排記錄前後組表現與 RPE。按 Record Next Performance，再按 Save Experiment。修改後要重新 Record。中止的資料標記 ABORTED，不會列入正式總表。
6. 開 Analysis，選「瀏覽資料夾」，進入實驗編號目錄後按「載入目前資料夾」。單次實驗可看 Overview、Signal Replay、Recovery Fitting 和 Frequency。跨次比較需足夠的可比資料。離線分析不需接板子。

## 資料位置與回傳

- 正式實驗在 data/fitness 或 data/running 下，依匿名編號、session_001 等場次及實驗編號分層。正式總表在 data/experiment_summary.csv。單純 Monitor 存到 data/hardware。模擬存到 data/simulation，Live Demo 不存檔。
- 在 Analysis 首頁按「瀏覽資料夾」，逐層點進指定的實驗編號資料夾，看到 metadata.json 所在的這一層時按「匯出本次實驗 ZIP」。瀏覽器只列出子目錄和部分 CSV，無須點 CSV。若已載入圖表，先返回量測首頁重新瀏覽。
- 到專案的 exports 資料夾找新 ZIP。檔名包含來源、狀態及實驗編號。正式回傳請選 HARDWARE_COMPLETED 開頭。內含 raw_ppg、heart_rate、events、summary、可用的 live_recovery CSV 和 metadata.json。分析分頁的 Export 是研究報表，與原始資料 ZIP 用途不同。
- 檢查 Notes 沒有個資。ZIP 未加密，請只經研究小組授權的私密管道傳送該次檔案。勿傳整個 data、總表或 .venv。收到確認前保留原檔。接收者解壓到獨立資料夾後，以「瀏覽資料夾」進入該編號並載入。解壓不會自動合併正式總表。

## 常見問題

- 安裝找不到 Python 或沒有相容版本，確認是 64 位元 Python 3.12，重新啟動安裝腳本。網路下載失敗時確認網路和機構代理設定後重試。
- 沒有埠，換資料線或 USB 插孔再 Refresh。Windows 可在裝置管理員檢查連接埠及裝置狀態，依板子廠商指示安裝相符驅動。無需重刷韌體。
- Access denied 或 busy，關閉 Arduino Serial Monitor、其他量測視窗後重試。No Red,IR data 時確認選對埠、板子已開機，再按 Connect。
- SQI 低或持續 N/A，減少動作、避光、調整接觸壓力，先用 Monitor 確認波形。DATA_GAP 時檢查 USB。中斷後若埠號改變請中止並重新選埠。
- 中文顯示方塊，Windows 請安裝繁體中文字型。存檔失敗請先關閉 Excel 或同步程式並確認資料夾可寫。不要手動改 CSV 欄位名稱。

## v1.1 公開資料研究

run_ml.bat 或 run_ml.command 開啟 Phase 4。使用指定版本的外部資料，詳見 README.md 的 Phase 4 章節。一般量測不需要下載。請勿將組員量測放進 data/public。

## v1.2 人工紀錄休息策略

將獲授權使用的三天正式實驗表存為 outputs/fitness3d/PPG_三天正式實驗.xlsx，雙擊 run_strategy.bat 或 run_strategy.command。切換編號及動作，比較歷史表現。資料與匯出結果請在研究小組內保管。

## v1.3 一鍵啟動

完成安裝後雙擊 run_dashboard.command（macOS）或 run_dashboard.bat（Windows）。示範可直接開啟「即時恢復示範」和「完整分析 Demo」。分析、實驗等視窗獨立運作，切換硬體前請先儲存並關閉原量測視窗。

「整合分析 4.8」上方需要 v1.2 的人工實驗表，下方只顯示 data/reconstructed 中經確認的重建副本。請使用研究小組授權提供的副本，每列 source 必須為 reconstructed。重建訊號只供展示，未用於推薦或實測驗證。發行包不附研究資料。
