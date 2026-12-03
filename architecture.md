# 系統工程架構文件（`architecture.md`）

本文件針對「扳手總長度自動光學檢測（Automated Optical Inspection, AOI）視覺量測系統」進行源碼級工程拆解，涵蓋模組分層、技術選型與跨平台相容處理、雙軌控制流（Control Flow）、端對端資料流（Dataflow）與介面契約（Interface Contracts）。

---

## 1. 專案架構與模組分層（Project Architecture）

### 1.1 四層單向依賴架構圖

系統遵循單向依賴（Unidirectional Dependency）與關注點分離（Separation of Concerns, SoC）原則，由下而上分為四層，底層演算法完全不感知上層執行環境與使用者介面（User Interface, UI）框架：

```mermaid
flowchart TD
    subgraph L4["環境與部署配置層（Environment & Deployment Layer）"]
        PYPROJ["pyproject.toml<br/>本地 uv 嚴格版本鎖定"]
        REQ["requirements.txt<br/>雲端無頭套件清單"]
        PKG["packages.txt<br/>Linux 系統動態連結庫"]
    end

    subgraph L3["應用入口層（Application Entry Layer）"]
        BATCH["batch_eval.py<br/>CLI 離線批次評估與報表匯出"]
        APP["app.py<br/>Streamlit 互動調參與視覺化介面"]
    end

    subgraph L2["管線編排層（Pipeline Orchestration Layer）"]
        PIPE["core/pipeline.py<br/>8 步流程串接、基準真值表、中間圖開關"]
    end

    subgraph L1["演算法核心層（Algorithm Core Layer）"]
        PRE["core/preprocess.py<br/>步驟 01–05：影像讀取、前處理、硬幣校正、去背景線"]
        MEAS["core/measure.py<br/>步驟 06–08：閉運算、PCA 主軸擷取、比例換算與繪圖"]
    end

    L4 -.->|"提供執行期套件與 OS 依賴"| L3
    L4 -.->|"提供執行期套件與 OS 依賴"| L2
    L4 -.->|"提供執行期套件與 OS 依賴"| L1
    BATCH -->|"呼叫 run_pipeline(return_intermediates=False)"| PIPE
    APP -->|"呼叫 run_pipeline(return_intermediates=True)"| PIPE
    PIPE -->|"依序調用前處理算子"| PRE
    PIPE -->|"依序調用量測與繪圖算子"| MEAS
```

### 1.2 檔案職責邊界與公開介面清單

| 階層 | 檔案路徑 | 職責邊界 | 對外暴露函式／常數 |
| :--- | :--- | :--- | :--- |
| **演算法核心層** | `core/preprocess.py` | 負責步驟 01–05：跨平台圖片解碼、灰階與平滑濾波、下半部感興趣區域（Region of Interest, ROI）硬幣偵測與比例尺建立、邊緣提取、近垂直背景黑線偵測與抹除。無任何檔案寫出或介面狀態。 | `load_image`<br/>`to_gray_and_blur`<br/>`detect_coin_and_calibrate`<br/>`detect_edges`<br/>`remove_background_lines` |
| **演算法核心層** | `core/measure.py` | 負責步驟 06–08：形態學閉運算重連輪廓、基於硬幣位置互斥與面積閾值的輪廓篩選、主成分分析（Principal Component Analysis, PCA）主軸端點與方向外接框（Oriented Bounding Box, OBB）計算、物理長度換算與視覺化標註繪製。 | `close_edges`<br/>`extract_wrench_pca`<br/>`calculate_and_visualize`<br/>`draw_pca_step` |
| **管線編排層** | `core/pipeline.py` | 維護 01–10 號扳手基準真值常數表，將步驟 01–08 封裝為單一無狀態入口函式，並透過布林旗標控制是否組裝中間步驟影像字典。 | `GROUND_TRUTH_MM`<br/>`run_pipeline` |
| **應用入口層** | `batch_eval.py` | 命令列介面（Command-Line Interface, CLI）批次腳本：掃描 `Datasets/{20,25,31}/*.jpg`，執行全量評估、輸出標註結果圖與 UTF-8 BOM 格式 `outputs/results.csv`，並於終端機列印統計摘要與高誤差異常清單。 | `save_image`<br/>`evaluate_dataset` |
| **應用入口層** | `app.py` | Streamlit 網頁應用：提供樣本選擇與 5 項演算法參數即時滑桿、快取管線呼叫、單張指標橫幅與 8 張中間／最終影像網格渲染，以及批次 CSV 互動篩選表。 | `_to_display`<br/>`_cached_run`（內部輔助） |
| **環境與部署層** | `pyproject.toml`<br/>`requirements.txt`<br/>`packages.txt` | 分別定義本地 `uv` 開發環境（Python `>=3.14` 與精確下限版本）、雲端容器 Python 套件清單，以及 Debian/Ubuntu 容器所需的底層圖形系統套件。 | — |

### 1.3 拆分為 `preprocess` / `measure` / `pipeline` 的架構用意

1. **單一職責原則（Single Responsibility Principle, SRP）與變更隔離**：將「影像訊號淨化與空間校正」（`preprocess.py`）與「幾何特徵擷取、物理換算與繪圖」（`measure.py`）拆離。當調整背景線抹除策略或硬幣偵測閾值時，不會觸碰後端奇異值分解（Singular Value Decomposition, SVD）投影與誤差計算程式碼。
2. **純函式可測性（Pure Function Testability）**：`preprocess.py` 與 `measure.py` 內除 `load_image` 外皆為「輸入 NumPy 陣列 → 輸出 NumPy 陣列或純量／字典」的無副作用純函式，方便針對單一算子獨立餵入合成遮罩做單元驗證。
3. **外觀模式（Facade Pattern）統一入口**：`pipeline.py` 吸收多步驟間的參數傳遞與資料分流細節，讓 `batch_eval.py` 與 `app.py` 僅依賴單一 `run_pipeline()` 簽章與 `GROUND_TRUTH_MM`，確保離線評估數據與網頁即時展示結果在演算法邏輯上 100% 同源，杜絕雙邊實作漂移（Implementation Drift）。

---

## 2. 實作技術簡介與工程取捨（Implementation Tech Brief）

### 2.1 套件與部署架構：雙軌相依管理與無頭容器相容

- **本地開發環境鎖定（`pyproject.toml` + `uv`）**：指定 `requires-python = ">=3.14"` 並明確約束 `numpy>=2.5.5`、`opencv-python-headless>=5.1.0.95`、`pandas>=3.1.1`、`streamlit>=1.67.0`。透過 `uv` 管理虛擬環境，確保本地批次評估的數值精度與新 API 行為一致。
- **雲端容器彈性部署（`requirements.txt` + `packages.txt`）**：Streamlit Community Cloud 等公有雲 Linux 容器的預設 Python 版本通常低於本地 3.14，因此獨立提供不鎖死高版號的 `requirements.txt` 供雲端環境解析相容預編譯套件輪（Wheel）。
- **無頭版 OpenCV 與系統動態庫補齊**：選用 `opencv-python-headless` 剔除桌面視窗圖形介面（Qt / GTK / HighGUI）依賴以縮減映像檔體積並避免伺服器端無 X11 Display 報錯；同時透過 `packages.txt` 指示容器套件管理器（`apt`）安裝 `libgl1` 與 `libglib2.0-0`，解決精簡版 Linux 容器載入 `cv2` 共享物件檔（`.so`）時缺少底層 OpenGL／GLib 函式庫的 `ImportError`。

### 2.2 跨平台與版本相容處理

- **Windows 中文路徑記憶體緩衝區輸入／輸出（Input/Output, I/O）**：OpenCV 底層 C++ 的 `cv2.imread` 與 `cv2.imwrite` 在 Windows 系統遇到含中文字符之路徑（例如上層目錄含中文名稱，或未來擴充中文檔名）時，常因 ANSI／UTF-8 編碼轉換失敗而靜默回傳 `None` 或寫檔失敗。專案於兩處徹底繞開 C++ 檔案系統 API：
  - **讀取端（`core/preprocess.py` → `load_image`）**：先以 `pathlib.Path.is_file()` 驗證存在性，再由 `np.fromfile(str(path), dtype=np.uint8)` 透過 Python/NumPy 寬字元介面讀入原始位元組陣列，最後交由 `cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)` 於記憶體解碼。
  - **寫出端（`batch_eval.py` → `save_image`）**：先以 `cv2.imencode(output_path.suffix, image)` 編碼為記憶體緩衝區 `buf`，再呼叫 `buf.tofile(str(output_path))` 落地；另於匯出 `results.csv` 時指定 `encoding="utf-8-sig"`（附帶 Byte Order Mark, BOM），避免 Windows Excel 直接開啟時產生亂碼。
- **OpenCV 5.x `HoughLinesP` 回傳維度正規化**：在 `core/preprocess.py` 的 `remove_background_lines` 中，不同 OpenCV 版本或邊界條件下 `cv2.HoughLinesP` 非空回傳陣列常見形狀為 `(N, 1, 4)`，亦可能因版本封裝差異呈 `(N, 4)`。程式碼統一執行 `lines.reshape(-1, 4)` 攤平為二維結構後再解構 `x1, y1, x2, y2`，消除維度索引相容風險。

### 2.3 互動介面與效能控管

- **Streamlit 腳本重跑模型與記憶體不足（Out of Memory, OOM）防護**：Streamlit 在任何前端元件（滑桿、下拉選單、多選篩選器）狀態變更時皆會由頭重新執行整支 `app.py`。由於原始輸入為高解析度（約八百萬畫素，8 Megapixels, 8MP）彩色影像，單次 `return_intermediates=True` 的管線輸出包含多張全尺寸三通道 `(H, W, 3)` 與單通道 `(H, W)` 陣列（單筆快取即佔用逾百 MB 記憶體）。因此 `_cached_run` 採用 `@st.cache_data(show_spinner=False, max_entries=3)`，以最近最少使用（Least Recently Used, LRU）淘汰機制將駐留記憶體的完整結果嚴格限制在 3 組以內，防止連續拖拉滑桿調參時塞爆雲端容器記憶體上限（通常約 1 GB）。
- **顯示端降採樣與色彩空間轉換（`app.py` → `_to_display`）**：
  - **抗鋸齒縮圖與傳輸加速**：將全尺寸影像送入 `st.image` 前，若寬度超過 `max_w`（網格設為 `800`，函式預設 `1200`），先以 `cv2.resize(..., interpolation=cv2.INTER_AREA)` 區域像素重採樣縮小。`INTER_AREA` 在大幅縮小高解析度影像時能抑制摩爾紋並保留細線邊緣（如 Canny 1px 邊緣與繪圖標註線），同時大幅降低後端 PNG 編碼耗時與瀏覽器網路傳輸量。
  - **BGR 轉 RGB 與單通道相容**：透過 `img.ndim == 3` 判斷通道數——三通道影像（原始圖、`07_pca`、`08_final`）執行 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` 對齊網頁標準色彩順序；二維單通道影像（灰階、模糊、邊緣、閉運算圖）則原樣回傳交由 Streamlit 以灰階渲染。

---

## 3. 雙軌執行工作流（Execution Workflows）

本系統提供兩條獨立的執行路徑，底層共享 `core.pipeline.run_pipeline`，但在記憶體配置、I/O 行為與錯誤呈現上採取不同策略：

```mermaid
flowchart LR
    subgraph WFA["Workflow A：離線批次評估（batch_eval.py）"]
        direction TB
        A1["掃描 Datasets/{20,25,31}/*.jpg<br/>依檔名排序共 30 張"] --> A2["解析檔名尾碼取得 wrench_id<br/>查表 GROUND_TRUTH_MM"]
        A2 --> A3["呼叫 run_pipeline()<br/>return_intermediates=False"]
        A3 --> A4["save_image() 寫出標註圖至<br/>outputs/images/{dist}/"]
        A4 --> A5["累積 records 轉為 DataFrame<br/>匯出 outputs/results.csv"]
        A5 --> A6["CLI 分組聚合統計（groupby distance_cm）<br/>與異常案例篩選（失敗或相對誤差 > 10%）"]
    end

    subgraph WFB["Workflow B：互動視覺化應用（app.py）"]
        direction TB
        B1["側邊欄初始化狀態<br/>dist / wrench_id + 5 組演算法滑桿"] --> B2{"組裝檔案路徑並檢查<br/>img_path.is_file()"}
        B2 -->|"不存在"| B2E["st.error 提示缺少影像"]
        B2 -->|"存在"| B3["_cached_run() 雜湊 7 個參數<br/>未命中時執行 run_pipeline(return_intermediates=True)"]
        B3 --> B4["Tab 1：渲染 5 張指標卡 + 狀態列<br/>+ 2×4 步驟影像網格（含 08_final）"]
        B1 --> B5{"Tab 2：檢查<br/>outputs/results.csv"}
        B5 -->|"不存在"| B5W["st.warning 提示先執行 batch_eval.py"]
        B5 -->|"存在"| B6["讀取 CSV 渲染距離分組統計表<br/>+ multiselect 工作距離明細篩選表"]
    end
```

### 3.1 Workflow A：離線批次評估（`batch_eval.py`）步驟拆解

1. **雙層目錄掃描與排序**：`evaluate_dataset()` 依序走訪 `distances=("20", "25", "31")` 子目錄，以 `sorted(dist_dir.glob("*.jpg"))` 確保按 `01` 至 `10` 號字典序穩定處理。
2. **識別碼解析與真值對映**：以 `int(img_file.stem.split("_")[-1])` 擷取扳手編號 `wrench_id`（例如 `"20_03"` → `3`），並由 `GROUND_TRUTH_MM.get(wrench_id)` 取得對應基準長度 `gt_mm`。
3. **低記憶體管線執行**：呼叫 `run_pipeline(img_file, ground_truth_mm=gt_mm)`（預設 `return_intermediates=False`、演算法參數全採預設值），執行完單張即釋放中間灰階／邊緣陣列，僅取回 `metrics` 與 `final_image`。
4. **標註圖落地與數值捨入紀錄**：呼叫 `save_image()` 將 `final_image` 寫入 `outputs/images/{dist}/{filename}`；將 `metrics` 內各項浮點數依欄位精度（`length_px`、`length_mm`、`abs_error_mm` 取小數 1 位；`rel_error_pct`、`angle_deg` 取 2 位；`mm_per_px` 取 4 位，若為 `None` 則保留 `None`）推入 `records`。
5. **報表匯出與終端機診斷**：轉成 `pd.DataFrame` 後寫出 `outputs/results.csv`。於 `__main__` 區塊對 `df[df["success"]]` 按 `distance_cm` 分組計算筆數、平均／最大絕對與相對誤差，最後以布林遮罩 `(~df["success"]) | (df["rel_error_pct"] > 10.0)` 列出偵測失敗或相對誤差逾 10% 之異常清單供調參定位。

### 3.2 Workflow B：互動視覺化應用（`app.py`）步驟拆解

1. **頁面與側邊欄狀態初始化**：設定寬版面（`layout="wide"`），於 `st.sidebar` 建立兩組樣本選擇器（`dist` 預設索引 2 即 `"31"` cm；`wrench_id` 預設索引 6 即 `07` 號）與 5 組即時演算法滑桿（`blur_ksize`、`canny_low`、`canny_high`、`close_ksize`、`close_iterations`）。
2. **快取鍵比對與管線調度（`tab1`）**：將 `(str(img_path), gt_mm, blur_ksize, canny_low, canny_high, close_ksize, close_iterations)` 共 7 個純量參數傳入 `_cached_run()`。快取命中時直接回傳字典；未命中時呼叫 `run_pipeline(..., return_intermediates=True)` 取得完整 8 張步驟圖。
3. **單張指標橫幅與 2×4 網格渲染（`tab1`）**：
   - 上方邊框容器以 `st.columns(5)` 渲染 5 張 `st.metric` 指標卡（基準長度、換算長度、換算比例、絕對誤差、相對誤差），並於 `st.caption` 補充檔名、`length_px`、`angle_deg` 與 `removed_lines_count`。
   - 下方將 `intermediates` 內的 8 張圖（`01_original`、`02_gray`、`02_blurred`、`04_edges`、`05_cleaned_edges`、`06_closed_edges`、`07_pca`、`08_final` 最終量測結果圖）排成 2 列 × 4 欄網格，每張經 `_to_display(step_img, max_w=800)` 縮放轉色後以 `width="stretch"` 呈現。
4. **離線批次結果檢視器（`tab2`）**：與即時運算解耦，直接讀取 `outputs/results.csv`（若未產生則顯示警告提示執行指令），渲染依 `distance_cm` 分組的 6 欄統計彙整表，並提供 `st.multiselect` 動態過濾 20 / 25 / 31 cm 的 30 筆逐筆明細。

---

## 4. 端對端資料流與介面契約（End-to-End Dataflow & Contracts）

### 4.1 `run_pipeline()` 內部有向無環圖（Directed Acyclic Graph, DAG）資料流

管線並非單純直線串列：步驟 02 產生的 `blurred` 會**分岔（Fork）**為「下半部 ROI 硬幣校正支線（步驟 03）」與「全圖邊緣與形態學主線（步驟 04–06）」，再於步驟 07（硬幣空間互斥篩選）與步驟 08（原圖疊合繪圖與物理單位換算）**匯流（Join）**。

```mermaid
flowchart TD
    IN(["輸入參數<br/>image_path, ground_truth_mm, return_intermediates,<br/>blur_ksize, canny_low, canny_high, close_ksize, close_iterations"])
    S01["01 load_image(image_path)<br/>輸出：img (H,W,3) uint8 BGR"]
    S02["02 to_gray_and_blur(img, ksize=blur_ksize)<br/>輸出：gray (H,W) uint8, blurred (H,W) uint8"]

    S03["03 detect_coin_and_calibrate(blurred)<br/>裁切下半部 42% ROI → HoughCircles<br/>輸出：coin_circle (cx,cy,r)|None, mm_per_px float|None"]

    S04["04 detect_edges(blurred, canny_low, canny_high)<br/>輸出：edges (H,W) uint8 {0,255}"]
    S05["05 remove_background_lines(edges)<br/>HoughLinesP 抹除 >=75° 線段<br/>輸出：cleaned_edges (H,W) uint8, removed_lines list"]
    S06["06 close_edges(cleaned_edges, close_ksize, close_iterations)<br/>橢圓核 MORPH_CLOSE<br/>輸出：closed_edges (H,W) uint8"]

    S07["07 extract_wrench_pca(closed_edges, coin_circle)<br/>面積篩選 + 1.3r 硬幣圓心互斥 + SVD 主軸投影<br/>輸出：pca_result dict|None"]
    S07V["07v draw_pca_step(closed_edges, pca_result)<br/>（僅 return_intermediates=True 執行）<br/>輸出：07_pca (H,W,3) uint8 BGR"]

    S08["08 calculate_and_visualize(img, coin_circle, mm_per_px, pca_result, ground_truth_mm)<br/>物理長度／誤差計算 + 原圖疊加幾何標註<br/>輸出：vis (H,W,3) uint8 BGR, metrics dict"]

    OUT(["管線回傳 output dict<br/>metrics, final_image, coin_circle,<br/>removed_lines_count, [intermediates]"])

    IN --> S01 --> S02
    S02 -->|"blurred（校正支線）"| S03
    S02 -->|"blurred（輪廓主線）"| S04
    S04 --> S05 --> S06 --> S07
    S03 -->|"coin_circle（排除硬幣輪廓）"| S07
    S01 -->|"img（底圖）"| S08
    S03 -->|"coin_circle, mm_per_px"| S08
    S07 -->|"pca_result"| S08
    S06 -.->|"closed_edges"| S07V
    S07 -.->|"pca_result"| S07V
    S08 --> OUT
    S07V -.->|"寫入 intermediates['07_pca']"| OUT
    S05 -->|"len(removed_lines)"| OUT
```

### 4.2 核心函式輸入／輸出契約表

| 模組與函式 | 輸入參數（名稱：型別 = 預設值） | 回傳型別與 NumPy 陣列規格（`shape` / `dtype`） | 例外拋出條件 |
| :--- | :--- | :--- | :--- |
| `preprocess.load_image` | `image_path: str \| Path` | `np.ndarray`：`(H, W, 3)`、`uint8`（BGR 色彩空間） | 檔案不存在拋 `FileNotFoundError`；`imdecode` 回傳 `None` 拋 `ValueError` |
| `preprocess.to_gray_and_blur` | `image: np.ndarray`<br/>`ksize: int = 7`<br/>`sigma: float = 0.0` | `tuple[np.ndarray, np.ndarray]`：<br/>`(gray, blurred)`，兩者皆為 `(H, W)`、`uint8` | `ksize < 3` 或為偶數時拋 `ValueError` |
| `preprocess.detect_coin_and_calibrate` | `blurred: np.ndarray`<br/>`coin_diameter_mm: float = 28.0`<br/>`roi_y_ratio: float = 0.58`<br/>`dp: float = 1.2`, `min_dist: float = 100.0`<br/>`param1: float = 60.0`, `param2: float = 35.0`<br/>`min_radius: int = 55`, `max_radius: int = 160` | `tuple[tuple[float, float, float] \| None, float \| None]`：<br/>成功回傳 `((cx, cy_full, r), mm_per_px)`（`cy_full` 已加回 `int(H * roi_y_ratio)` 偏移回全圖座標）；未偵測到回傳 `(None, None)` | 無（失敗以 `None` 表示） |
| `preprocess.detect_edges` | `blurred: np.ndarray`<br/>`low_threshold: int = 30`<br/>`high_threshold: int = 100` | `np.ndarray`：`(H, W)`、`uint8`（二值 `0` 或 `255`） | `low_threshold < 0` 或 `high_threshold <= low_threshold` 拋 `ValueError` |
| `preprocess.remove_background_lines` | `edges: np.ndarray`<br/>`rho: float = 1.0`, `theta: float = np.pi / 180.0`<br/>`threshold: int = 80`, `min_line_length: int = 150`<br/>`max_line_gap: int = 40`, `vertical_tol_deg: float = 15.0`<br/>`erase_thickness: int = 15` | `tuple[np.ndarray, list[tuple[int, int, int, int]]]`：<br/>`cleaned_edges` 為 `(H, W)`、`uint8`；`removed_lines` 為抹除線段 `(x1, y1, x2, y2)` 整數元組清單 | 無（無直線時回傳原圖拷貝與空串列 `[]`） |
| `measure.close_edges` | `cleaned_edges: np.ndarray`<br/>`ksize: int = 45`<br/>`iterations: int = 2` | `np.ndarray`：`(H, W)`、`uint8` | `ksize < 3` 或為偶數時拋 `ValueError` |
| `measure.extract_wrench_pca` | `closed_edges: np.ndarray`<br/>`coin_circle: tuple[float, float, float] \| None = None`<br/>`min_area: float = 2000.0` | `dict \| None`：成功回傳 `pca_result` 字典（結構詳見 4.3）；無合格候選輪廓時回傳 `None` | 無（失敗以 `None` 表示） |
| `measure.calculate_and_visualize` | `image: np.ndarray`<br/>`coin_circle: tuple[float, float, float] \| None`<br/>`mm_per_px: float \| None`<br/>`pca_result: dict \| None`<br/>`ground_truth_mm: float \| None = None` | `tuple[np.ndarray, dict]`：<br/>`vis` 為 `(H, W, 3)`、`uint8`（BGR）；`metrics` 字典結構詳見 4.3 | 無 |
| `measure.draw_pca_step` | `closed_edges: np.ndarray`<br/>`pca_result: dict \| None` | `np.ndarray`：`(H, W, 3)`、`uint8`（BGR） | 無 |
| `pipeline.run_pipeline` | `image_path: str \| Path`<br/>`ground_truth_mm: float \| None = None`<br/>`return_intermediates: bool = False`<br/>`blur_ksize: int = 7`, `canny_low: int = 30`<br/>`canny_high: int = 100`, `close_ksize: int = 45`<br/>`close_iterations: int = 2` | `dict`：含 `"metrics"`、`"final_image"`、`"coin_circle"`、`"removed_lines_count"`，及條件式 `"intermediates"`（結構詳見 4.3） | 透傳步驟 01、02、04、06 之參數／I/O 例外 |

### 4.3 核心資料結構鍵值規格（Dictionary Schemas）

#### (1) `pca_result` 字典（由 `extract_wrench_pca` 產出）

| 鍵名（Key） | 型別／規格 | 工程語意說明 |
| :--- | :--- | :--- |
| `"contour"` | `np.ndarray`，`shape=(N, 1, 2)`，`dtype=int32` | 篩選後面積最大的扳手外部輪廓點集（`CHAIN_APPROX_NONE` 保留全數邊界點）。 |
| `"length_px"` | `float` | 輪廓點沿 PCA 主軸投影之極大值減極小值（像素總長度）。 |
| `"width_px"` | `float` | 輪廓點沿正交次軸投影之極大值減極小值（像素寬度）。 |
| `"angle_deg"` | `float` | 主軸單位向量（強制約束 `major_axis[0] >= 0` 消除 180° 方向歧義）之傾角（度）。 |
| `"center"` | `tuple[float, float]` | 輪廓點雲算術平均質心 `(mean_x, mean_y)`。 |
| `"axis_endpoints"` | `tuple[tuple[float, float], tuple[float, float]]` | 主軸線上對應最小與最大投影量之兩個端點座標 `(axis_p1, axis_p2)`，用於繪製黃色量測軸線與藍色端點圓。 |
| `"extreme_points"` | `tuple[tuple[float, float], tuple[float, float]]` | 實際扳手輪廓上達成主軸最小與最大投影之原始邊界像素點，於 `07_pca` 標示為洋紅色圓點。 |
| `"box_corners"` | `np.ndarray`，`shape=(4, 2)`，`dtype=float64` | 由主軸與次軸極值組合成的 4 個 PCA 方向外接框頂點座標。 |

#### (2) `metrics` 字典（由 `calculate_and_visualize` 產出）與 `batch_eval.py` CSV 欄位對照

| `metrics` 鍵名 | 型別 | 預設初始值 | `results.csv` 對應欄位與外加欄位 |
| :--- | :--- | :--- | :--- |
| `"success"` | `bool` | `False` | `success`（僅當 `pca_result` 與 `mm_per_px` 皆非 `None` 時翻轉為 `True`） |
| `"length_px"` | `float \| None` | `None` | `length_px`（四捨五入至小數 1 位） |
| `"mm_per_px"` | `float \| None` | `mm_per_px` | `mm_per_px`（四捨五入至小數 4 位） |
| `"length_mm"` | `float \| None` | `None` | `length_mm`（`length_px * mm_per_px`，四捨五入至小數 1 位） |
| `"angle_deg"` | `float \| None` | `None` | `angle_deg`（四捨五入至小數 2 位） |
| `"ground_truth_mm"` | `float \| None` | `ground_truth_mm` | `ground_truth_mm` |
| `"abs_error_mm"` | `float \| None` | `None` | `abs_error_mm`（當 `ground_truth_mm > 0` 時計算，小數 1 位） |
| `"rel_error_pct"` | `float \| None` | `None` | `rel_error_pct`（百分比數值，小數 2 位） |
| — | — | — | `batch_eval.py` 額外注入：`distance_cm` (`int`)、`wrench_id` (`int`)、`filename` (`str`) |

#### (3) `output["intermediates"]` 字典（當 `return_intermediates=True` 時掛載）

| 鍵名（Key） | 陣列規格（`shape` / `dtype`） | 對應流程與內容說明 |
| :--- | :--- | :--- |
| `"01_original"` | `(H, W, 3)` / `uint8` BGR | 步驟 01 原始輸入彩色影像 `img` |
| `"02_gray"` | `(H, W)` / `uint8` | 步驟 02 灰階轉換影像 `gray` |
| `"02_blurred"` | `(H, W)` / `uint8` | 步驟 02 高斯模糊平滑影像 `blurred` |
| `"04_edges"` | `(H, W)` / `uint8` | 步驟 04 Canny 二值邊緣圖 `edges` |
| `"05_cleaned_edges"` | `(H, W)` / `uint8` | 步驟 05 抹除近垂直背景線後的邊緣圖 `cleaned_edges` |
| `"06_closed_edges"` | `(H, W)` / `uint8` | 步驟 06 形態學閉運算重連後的二值圖 `closed_edges` |
| `"07_pca"` | `(H, W, 3)` / `uint8` BGR | 步驟 07 `draw_pca_step` 疊加綠色輪廓、紅框、黃軸、藍／洋紅端點之診斷圖 |
| `"08_final"` | `(H, W, 3)` / `uint8` BGR | 步驟 08 最終標註結果圖 `vis`（與 `output["final_image"]` 指向同一陣列物件） |

> 註：步驟 03（`detect_coin_and_calibrate`）產出為幾何座標元組與比例尺純量，不額外複製一張全尺寸影像緩衝區，其視覺化直接整合於 `"08_final"` 的綠色硬幣圓與文字標註中。

### 4.4 容錯與空值傳遞機制（Failure Propagation）

系統將「參數設定錯誤／檔案遺失」與「視覺特徵偵測失敗」嚴格區分：前者立即拋出例外阻斷錯誤配置（Fail-Fast），後者則透過 `None` 安全穿透下游算子（Graceful Degradation），確保 30 張批次評估不會因單張反光或漏檢而中斷：

1. **硬幣偵測失敗（`detect_coin_and_calibrate` 回傳 `(None, None)`）**：
   - **流向 `extract_wrench_pca`**：`if coin_circle is not None:` 守衛條件跳過 `1.3 * r` 圓心距離互斥檢查，仍正常依 `min_area` 與最大面積選出扳手輪廓並算出 `pca_result`（保留像素級幾何量測能力，注意若硬幣輪廓面積大於扳手時可能誤選，但扳手面積通常遠大於硬幣）。
   - **流向 `calculate_and_visualize`**：跳過綠色硬幣圓繪製；進入 `if pca_result is not None:` 分支後，仍會記錄 `metrics["length_px"]` 與 `metrics["angle_deg"]`，並在 `vis` 上繪出紅色外接框、黃色主軸與藍色端點供除錯檢視；但因 `if mm_per_px is not None:` 為假，`length_mm`、`abs_error_mm`、`rel_error_pct` 維持 `None`，且 `metrics["success"]` 保持 `False`。
2. **扳手輪廓擷取失敗（`extract_wrench_pca` 回傳 `None`）**：
   - **流向 `draw_pca_step`**：首行先將 `closed_edges` 轉為三通道 BGR 底圖，隨即由 `if pca_result is None: return vis` 提前返回純閉運算底圖，不會發生 `NoneType` 鍵值存取崩潰。
   - **流向 `calculate_and_visualize`**：若硬幣有偵測成功，仍會在 `vis` 畫出硬幣圓與 `mm/px` 比例尺，但跳過整個 `if pca_result is not None:` 區塊，`metrics["success"]` 為 `False`、長度與誤差欄位全數為 `None`。
3. **下游消費端的空值防護**：
   - `batch_eval.py`：每一數值欄位皆以三元運算式 `round(val, n) if val is not None else None` 處理，寫入 Pandas DataFrame 後自動轉為 `NaN` 並在 CSV 中呈現為空字串，統計區塊亦先以 `df[df["success"]]` 濾除失敗樣本再聚合。
   - `app.py`：指標卡對 `m["length_mm"]` 與 `m["mm_per_px"]` 為空時顯示 `"失敗"`，對誤差為 `None` 時顯示 `"-"`，`st.caption` 則切換顯示 `"檔案：... ｜ 偵測失敗"`，避免字串格式化 `:.1f` 觸發 `TypeError`。

---

## 5. 系統架構快速檢核（Engineering Q&A）

### Q1：`batch_eval.py` 與 `app.py` 共用同一個 `run_pipeline()`，如何同時兼顧批次高吞吐省記憶體與網頁除錯視覺化？
- `run_pipeline()` 設計了 `return_intermediates: bool = False` 參數作為閘門。
- 當 `batch_eval.py` 預設以 `False` 呼叫時，管線**不會執行** `draw_pca_step()`（省去一次 8MP 灰階轉三通道拷貝與多邊形繪圖開銷），且函式結束時 `gray`、`blurred`、`edges`、`cleaned_edges`、`closed_edges` 等區域變數立即脫離作用域供垃圾回收（Garbage Collection, GC）釋放，僅回傳單張 `final_image` 與輕量 `metrics`。
- 當 `app.py` 顯式傳入 `return_intermediates=True` 時，才執行 `draw_pca_step()` 並將 8 個階段的陣列參考封裝進 `output["intermediates"]`（其中 `"01_original"` 與 `"08_final"` 直接重用 `img` 與 `vis` 參考，避免重複拷貝）。

### Q2：在 `app.py` 中，為何拖拉側邊欄滑桿會觸發演算法重算，但在頁面上切換「Tab 1 / Tab 2」或修改 Tab 2 的距離篩選器卻不會重算影像？
- Streamlit 雖會在每次前端互動（包含修改 `tab2` 的 `st.multiselect`）時由上而下重跑整支 `app.py`，但耗時的管線呼叫被封裝在裝飾了 `@st.cache_data(show_spinner=False, max_entries=3)` 的 `_cached_run()` 內。
- Streamlit 會對 `_cached_run` 的 7 個純量輸入參數（`image_path, gt_mm, blur_ksize, canny_low, canny_high, close_ksize, close_iterations`）計算雜湊鍵（Cache Key）：
  - **調整側邊欄樣本或 5 個滑桿**：7 個參數之一改變 → 快取未命中（Cache Miss）→ 重新執行 `run_pipeline()` 並更新快取（超過 3 筆時驅逐最舊項目）。
  - **操作 Tab 2 的 `dist_filter` 多選框**：7 個傳入 `_cached_run` 的參數完全未變 → 快取直接命中（Cache Hit）→ 零延遲取回既有字典，不重複執行 OpenCV 與 SVD 運算。

### Q3：為何 `detect_coin_and_calibrate` 與 `extract_wrench_pca` 之間存在耦合？若少了 `coin_circle` 傳遞會發生什麼工程問題？
- 畫面中同時存在「扳手」與「50 元硬幣」兩個高對比前景物件，經過步驟 04–06 的 Canny 與 `ksize=45` 形態學閉運算後，`closed_edges` 內會同時形成扳手與硬幣兩個封閉連通外部輪廓（皆遠大於 `min_area=2000.0`）。
- `extract_wrench_pca` 接收 `coin_circle=(cx, cy, r)` 後，利用一階影像矩（Image Moments `m10/m00, m01/m00`）計算每個候選輪廓的幾何質心 `(px, py)`，並以 `np.hypot(px - cx, py - cy) < r * 1.3` 主動剔除落在硬幣範圍內的輪廓。
- 若移除此空間互斥傳遞，當扳手因劇烈反光斷裂成數個小區塊且單塊面積小於硬幣面積時，`max(candidates, key=cv2.contourArea)` 就會誤將硬幣當成扳手進行 PCA 量測，產出約 `28 mm` 的假陽性成功數據而非如實回報失敗或量測扳手本體。

### Q4：若未來資料集新增第 4 種工作距離（例如 `40 cm`）或新增第 `11` 號扳手，需修改哪幾個介面與參數？
1. **新增扳手編號（如 `11` 號）**：
   - `core/pipeline.py`：於 `GROUND_TRUTH_MM` 字典新增 `11: <基準長度mm>`。
   - `app.py`：將第 51 行側邊欄 `st.selectbox("扳手編號", list(range(1, 11)), ...)` 改為 `list(GROUND_TRUTH_MM.keys())`（或擴充範圍），`batch_eval.py` 因動態解析檔名尾碼與查表，無須修改程式碼。
2. **新增工作距離（如 `40 cm`）**：
   - `batch_eval.py`：將 `evaluate_dataset` 的預設參數 `distances: tuple[str, ...] = ("20", "25", "31")` 擴充為含 `"40"`。
   - `app.py`：更新側邊欄 `st.selectbox("工作距離 (cm)", ...)` 與 `tab2` 的 `st.multiselect("篩選工作距離 (cm)", ...)` 選項清單。
   - `core/preprocess.py`（視影像尺度而定）：當工作距離拉遠至 `40 cm` 時，50 元硬幣像素半徑會縮小，須檢視 `detect_coin_and_calibrate` 的 `min_radius: int = 55` 下限是否需要下調，以免硬幣因小於最小搜尋半徑而漏檢。

### Q5：若要在管線中插入一個新的演算法步驟（例如在步驟 02 與 04 之間加入局部對比度增強 CLAHE），需要改動哪些檔案以維持架構契約一致？
1. **演算法實作（`core/preprocess.py`）**：新增純函式（例如 `apply_clahe(blurred: np.ndarray, clip_limit: float = 2.0) -> np.ndarray`），維持輸入與輸出皆為 `(H, W)` `uint8` 陣列，不摻雜檔案 I/O。
2. **管線串接與中間圖註冊（`core/pipeline.py`）**：於 `run_pipeline()` 簽章加入可調超參數（附預設值以維持向後相容，確保 `batch_eval.py` 免改動即可運作），將輸出串接至 `detect_edges`，並於 `if return_intermediates:` 區塊的 `output["intermediates"]` 字典新增對應鍵值（如 `"03b_clahe"`）。
3. **前端控制與網格展示（`app.py`）**：若需即時調參，於 `st.sidebar` 新增 `st.slider`，將該變數穿透傳入 `_cached_run()` 參數列（確保納入快取雜湊鍵）與內部的 `run_pipeline()`，最後於 `tab1` 的 `step_items` 清單加入新步驟圖卡即可。
