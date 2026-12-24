# 工地安全帽穿戴辨識與違規警示｜改版 v2

本版依老師建議，只辨識安全帽與未戴安全帽的頭部，保留 YOLO11n、Streamlit 照片介面、JSON 下載及命令列影像推論。舊版 12 類模型、混合生成影像、舊評估及範例已排除，不沿用舊分數。本版為待下載資料及訓練的原始碼交付，不是已訓練成果。

## 1. 下載原始公開資料

- Roboflow Hard Hat Workers v5 (raw_HeadHelmetClasses)：https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/5
- 原始研究 DOI：https://doi.org/10.3390/s20071868
- 原始資料 DOI：https://doi.org/10.7910/DVN/7CBGOS
- Roboflow 標示 Public Domain；v5 於 2022-09-30 發布，7035 張，4916/1413/706，沒有額外增強。

在版本 5 點 Download，選 YOLOv11（或 YOLOv8，均為 YOLO TXT 格式），下載 ZIP，不另加增強或重新分割。將 ZIP 改名 `hard-hat-workers-v5.zip` 放入 `data/raw/`。可能需登入 Roboflow。資料未包含在本交付包，需自行下載。保留原始 ZIP 和 README/授權；正式繳交前抽查或逐張審視資料來源、照片及標註，不把發布年代當作逐張真實性證明。若發現非真實照片，須在訓練前排除並記錄。程式檢查版本（如有 metadata）、影像數、標註、重複及 SHA256，但不能判斷照片真偽或場景相似性。

## 2. Windows 本機執行

在專案資料夾打開 PowerShell（建議 Python 3.12）。若原有環境相容可直接使用，否則：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ppe.prepare
.venv\Scripts\python.exe -m ppe.audit
.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe -m ppe.train --epochs 50 --batch 8 --imgsz 640
.venv\Scripts\python.exe -m streamlit run app.py
```

CPU 可省略指定 CUDA 的安裝指令；RTX 2060 6GB 記憶體不足可改 batch 4。首次下載通用 COCO 預訓練 yolo11n.pt 需要網路。未使用原始 PPE 自訂權重。訓練關閉 Mosaic、MixUp、Copy-Paste、CutMix 和隨機幾何/色彩增強；正常模型尺寸調整仍保留。原始資料切分不重抽，完全相同解碼像素以 test > val > train 優先保留。若訓練前需要額外人工剔除圖片，應記錄並同步更新 manifest，再執行稽核。不可用測試集分數調參。

## 3. Google Colab

開啟 `Helmet_Colab.ipynb`，選 GPU，依序執行。筆記本內嵌程式，會要求上傳從官方 v5 下載的 ZIP（或改成 Google Drive 檔案路徑）。實際訓練後才會產生模型及評估輸出。

## 4. 成果與限制

- `models/helmet_best.pt`：新訓練模型；`reports/dataset_stats.json`：清理後資料統計及來源；`reports/detector_metrics.json`：實際 test 評估；`runs/`：訓練及 PR/F1/混淆矩陣等圖表。
- `helmet` 綠框、`head` 紅框。未戴安全帽的頭部為待複核候選；未偵測到不代表合格，也不能直接當成違規人數。一般非工地場景不宜直接判違規。
- mAP50、mAP50-95、precision、recall 及各類 AP 為物件偵測指標，不是分類 accuracy；未完成訓練前不填寫任何分數。
- 來源資料可能有漏標與場景重複；本版去除完全相同的像素，不保證場景獨立。需人工檢查近似場景及另用真實工地影像測試。

命令列推論：`.venv\Scripts\python.exe -m ppe.infer --source "photo.jpg"`。影片逐影格輸出 JPG/JSON，不合成影片。網站可用 `run_app.bat` 啟動。
