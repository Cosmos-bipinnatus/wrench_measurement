# 主題三：扳手總長度自動量測系統（Wrench Overall Length Measurement）

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://aoihw4.streamlit.app/)

* **線上展示網址（Streamlit Community Cloud）**：https://aoihw4.streamlit.app/

本專案以 OpenCV、NumPy 與 Streamlit 實作 8 步自動光學檢測（AOI）管線，透過新台幣 50 元硬幣（直徑 `28 mm`）對 `20 / 25 / 31 cm` 三種工作距離各自獨立建立像素比例尺（`mm/px`），並以主成分分析（PCA）主軸極值計算扳手兩端最外緣總長度。

## 1. 環境與相依套件

* **開發環境**：Windows 本地開發，使用 `uv` 管理 Python 虛擬環境與套件。
* **核心相依套件**（詳見 `pyproject.toml` 與 `uv.lock`）：
  * `opencv-python-headless`
  * `numpy == 2.5.5`
  * `pandas == 3.1.1`
  * `streamlit == 1.67.0`

安裝環境指令：

```bash
uv sync
```

## 2. 資料取得與專案架構

請將課程提供之扳手影像資料集壓縮檔解壓縮至專案根目錄下的 `Datasets/`，目錄結構如下：

```text
topic3_wrench_measurement/
├── pyproject.toml          # uv 專案與套件設定
├── uv.lock                 # 鎖定套件版本
├── requirements.txt        # Streamlit Cloud Python 相依套件
├── packages.txt            # Streamlit Cloud 系統函式庫（libgl1、libglib2.0-0）
├── README.md               # 本說明文件
├── batch_eval.py           # 30 張影像批次量測與 CSV／標註圖匯出
├── app.py                  # Streamlit 互動視覺化與即時調參介面
├── core/
│   ├── preprocess.py       # 流程 01–05：讀圖、前處理、硬幣校正、去背景中線
│   ├── measure.py          # 流程 06–08：閉運算、PCA 量測、換算與標註
│   └── pipeline.py         # 串接 8 步流程與 10 支基準長度對照表
├── Datasets/               # 課程資料集（20/、25/、31/ 共 30 張 .jpg 與 長度.txt）
└── outputs/                # 執行 batch_eval.py 後自動生成（results.csv 與標註圖）
```

## 3. 演算法流程與函式對照

| 流程步驟 | 模組檔案 | 對應函式 | 關鍵參數／說明 |
| :--- | :--- | :--- | :--- |
| 01 讀取影像 | `core/preprocess.py` | `load_image()` | 相容 Windows 中文路徑解碼 |
| 02 灰階與模糊 | `core/preprocess.py` | `to_gray_and_blur()` | `ksize=7` 高斯模糊抑制雜訊 |
| 03 硬幣校正 | `core/preprocess.py` | `detect_coin_and_calibrate()` | 下半部 ROI + `cv2.HoughCircles()` 獨立計算 `mm/px` |
| 04 邊緣偵測 | `core/preprocess.py` | `detect_edges()` | `cv2.Canny(30, 100)` |
| 05 去背景中線 | `core/preprocess.py` | `remove_background_lines()` | `cv2.HoughLinesP()` 篩選近垂直線並抹除 |
| 06 輪廓重連 | `core/measure.py` | `close_edges()` | 橢圓核 `ksize=45, iterations=2` 修復斷裂輪廓 |
| 07 PCA 主軸量測 | `core/measure.py` | `extract_wrench_pca()` | 排除硬幣輪廓，SVD 主軸投影極值求總長度 |
| 08 換算與視覺化 | `core/measure.py` | `calculate_and_visualize()` | 繪製硬幣圓、PCA 外接框、主軸與端點，計算誤差 |

## 4. 執行方式

### 線上瀏覽
直接開啟已部署之 Streamlit 網頁：https://aoihw4.streamlit.app/

### 本地批次評估全資料集（30 張影像）

```bash
uv run python batch_eval.py
```

* **輸出結果**：於 `outputs/results.csv` 匯出完整逐筆量化表，並於 `outputs/images/{20,25,31}/` 儲存 30 張標註圖。

### 本地啟動 Streamlit 互動視覺化介面

```bash
uv run streamlit run app.py
```

* 瀏覽器開啟 `http://localhost:8501`，可切換工作距離與扳手編號、檢視 8 步中間處理影像、即時調整參數（如演示 `31_05.jpg` 於 `close_ksize=31` 與 `45` 的差異）及瀏覽批次誤差表。

## 5. 全資料集驗證結果摘要

* **成功率**：30 / 30 張（100%），異常或高誤差（`> 10%`）共 **0 筆**。
* **各工作距離誤差彙整**：

| 工作距離 (cm) | 樣本數 | 平均絕對誤差 (mm) | 最大絕對誤差 (mm)