# 扳手總長度自動光學量測系統：底層數學原理與演算法機制深度解析

本文件針對自動光學檢測（Automated Optical Inspection, AOI）單目視覺扳手總長度量測系統，從數位訊號處理、計算幾何、數學形態學、線性代數至針孔光學誤差傳播模型，完整拆解系統內部的理論基礎、張量資料流與參數耦合機制。文中所有數學推導、演算法參數與實測誤差數據均嚴格對應專案核心模組（`core/preprocess.py`、`core/measure.py`、`core/pipeline.py`、`batch_eval.py`、`app.py`）與 30 組三距離實測結果（`outputs/results.csv`）。

---

## 1. 知識全景與依賴樹（Knowledge Inventory & Dependency Tree）

### 1.1 跨領域知識盤點

本系統雖為無監督傳統電腦視覺管線（Classical Computer Vision Pipeline），但其穩定運作橫跨六大數理與系統工程領域：

1. **影像前處理與空間域濾波（Image Preprocessing & Spatial Filtering）**
   - 人眼感光度加權色彩空間轉換（ITU-R BT.601 Luma Transform）
   - 二維離散卷積（2D Discrete Convolution）與可分離高斯核（Separable Gaussian Kernel）
   - 頻率域低通濾波（Low-Pass Filtering）與零振鈴效應（Zero-Ringing Property）
   - 二階微分拉普拉斯變異數（Laplacian Variance）與高頻雜訊／清晰度能量指標
2. **幾何特徵偵測與參數空間投票（Geometric Feature Detection & Hough Voting）**
   - Sobel 一階方向導數算子、梯度幅值（Gradient Magnitude）與相位角量化
   - 非極大值抑制（Non-Maximum Suppression, NMS）與雙閾值滯後連接（Hysteresis Thresholding）
   - 霍夫梯度圓轉換（Hough Gradient Circle Transform）之二階段參數空間降維機制
   - 極座標赫塞法線式（Hesse Normal Form）與機率霍夫直線轉換（Probabilistic Hough Line Transform）
   - 感興趣區域（Region of Interest, ROI）空間先驗約束與極角篩選
3. **數學形態學與二值拓撲修復（Mathematical Morphology & Topological Restoration）**
   - 閔可夫斯基加法／減法（Minkowski Addition & Subtraction）：膨脹（Dilation）與腐蝕（Erosion）
   - 形態學閉運算（Morphological Closing）之對偶性（Duality）與冪等性（Idempotence）
   - 橢圓結構元素（Elliptical Structuring Element）各向同性近似與多迭代等效橋接跨度
4. **輪廓拓撲編碼與影像矩（Contour Topology & Image Moments）**
   - Suzuki-Abe 二值邊界追蹤演算法與外輪廓階層樹（External Contour Hierarchy）
   - 弗里曼鏈碼（Freeman Chain Code）：無壓縮點集（`CHAIN_APPROX_NONE`）與共線端點壓縮（`CHAIN_APPROX_SIMPLE`）之弧長取樣密度差異
   - 格林定理（Green's Theorem）多邊形面積積分與零階／一階空間矩質心定位
5. **線性代數與主成分分析（Linear Algebra & Principal Component Analysis）**
   - 二維點雲中心化（Mean Centering）與樣本共變異數矩陣（Sample Covariance Matrix）
   - 瑞利商（Rayleigh Quotient）最大化與正交主軸特徵向量推導
   - 奇異值分解（Singular Value Decomposition, SVD）免顯式矩陣乘法之數值穩定性
   - 正交基底純量投影（Orthogonal Scalar Projection）與主軸定向外接框（Oriented Bounding Box, OBB）重建
6. **針孔成像幾何與空間量測誤差模型（Pinhole Camera Geometry & Metrology Error Propagation）**
   - 針孔透視投影（Perspective Projection）與空間取樣解析度（Spatial Ground Sample Distance, `mm/px`）
   - 待測物與校正物高度差（Out-of-Plane Thickness Relief）引起之視差放大效應
   - 廣角離軸透視延展、鏡頭徑向畸變（Radial Distortion）與離散像素量化誤差傳播
7. **高解析度串流與互動快取架構（High-Resolution Pipeline & Caching Architecture）**
   - Windows 多位元組路徑緩衝區位元組串流編解碼（Memory Buffer I/O）
   - 無頭圖形函式庫（Headless OpenCV）移除視窗事件迴圈依賴
   - 面積積分重取樣（Area-Based Decimation）抗混疊縮放與有限容量記憶化快取（Bounded Memoization）

---

### 1.2 知識依賴樹（Knowledge Dependency Tree）

以下依賴樹展示底層數學與物理定律如何逐層向上支撐中階視覺算子，最終收斂為高精度自動光學尺度量測系統：

```text
====================================================================================================
  第四層：系統終極目標（AOI System Target）
====================================================================================================
                  ┌──────────────────────────────────────────────────────────────┐
                  │  [T] 單目視覺扳手總長度自動量測系統                           │
                  │      measured_mm = length_px × mm_per_px                     │
                  └───────────────────▲───────────────────────────▲──────────────┘
                                      │                           ┆ (解釋跨距離精度極限)
                    ┌─────────────────┴─────────────────┐         ┆
                    │                                   │         ┆
====================================================================================================
  第三層：領域子系統與誤差耦合控制（Subsystems）
====================================================================================================
  ┌─────────────────────────────┐   ┌─────────────────────────────┐   ┌───────────────────────────┐
  │ [S1] 單距離獨立硬幣比例尺校正 │   │ [S3] 旋轉不變扳手像素總長提取 │   │ [S4] 視差/畸變/量化誤差分析 │
  │      mm_per_px = 28.0 / 2r  │   │  length_px = max(t)-min(t)  │   │  ΔL_mm/L ≈ ΔL_px/L - Δr/r │
  └──────▲───────────▲──────────┘   └──────────────▲──────────────┘   └─────────────▲─────────────┘
         │           │                             │                                │
         │           ┆ (提供硬幣 (cx,cy,r) 排斥半徑) │                                │
         │           ┆                             │                                │
         │           ┆         ┌───────────────────┴───────────────────┐            │
         │           ┆         │ [S2] 背景干擾剝離與斷口重連             │            │
         │           ┆         │      去中線 + 88 px 跨度縫合           │            │
         │           ┆         └───────────────────▲───────────────────┘            │
         │           ┆                             │                                │
====================================================================================================
  第二層：中階電腦視覺算子（Mid-Level Vision Operators）
====================================================================================================
         │     ┌─────┴──────────────────────┐      │                                │
         │     │ [M6] 無壓縮外輪廓與質心排斥 │◄─────┤                                │
         │     │      findContours+moments  │      │                                │
         │     └─────────────┬──────────────┘      │                                │
         │                   ▼                     │                                │
         │     ┌────────────────────────────┐      │                                │
         │     │ [M7] PCA 主軸與投影極值     │──────┘                                │
         │     │      SVD vt[0] + 正交投影   │                                       │
         │     └─────────────▲──────────────┘                                       │
         │                   │                                                      │
  ┌──────┴────────────┐      │     ┌──────────────────────────┐                     │
  │ [M3] 霍夫梯度圓   │      │     │ [M5] 形態學閉運算拓撲縫合 │                     │
  │      HoughCircles │      │     │      MORPH_CLOSE 45×45   │                     │
  └──────▲───────▲────┘      │     └──────▲───────────▲───────┘                     │
         │       │           │            │           │                             │
         │       │     ┌─────┴────────────┴──┐        │                             │
         │       │     │ [M2] Canny 邊緣偵測 │        │                             │
         │       │     │  NMS+雙閾值(30,100) │        │                             │
         │       │     └─────▲──────┬────────┘        │                             │
         │       │           │      ▼                 │                             │
  ┌──────┴───────┴────┐      │  ┌─────────────────────┴───┐                         │
  │ [M1] 高斯平滑濾波 │──────┘  │ [M4] 機率霍夫直線濾波    │                         │
  │  GaussianBlur 7×7 │         │      HoughLinesP (≥75°)  │                         │
  └──────▲───────▲────┘         └─────────────────────────┘                         │
         │       │                                                                  │
====================================================================================================
  第一層：底層物理與純數學基礎（Foundations）
====================================================================================================
   ┌─────┴───┐ ┌─┴───────┐ ┌───────────┐ ┌─────────────┐ ┌───────────┐ ┌────────────┴───┐
   │[F2] 卷積│ │[F3] 偏微│ │[F4] 集合論│ │[F5] 格林定理│ │[F6] 譜分解│ │[F1] 針孔透視投影│
   │ 與低通  │ │ 分算子  │ │ 與閔可夫  │ │ 與空間矩    │ │ 與 SVD    │ │  x = f·X / Z   │
   │ (I * G) │ │ ∇I, ∇²I │ │ A⊕B, A⊖B  │ │ M_pq        │ │ X = UΣV^T │ └────────┬───────┘
   └─────────┘ └────┬────┘ └─────┬─────┘ └──────┬──────┘ └─────┬─────┘          │
                    └──────► [M2],[M3]   └─►[M5] └─►[M6]       └─►[M7]          └─► [S1],[S4]
```

---

## 2. 核心技術概念與數學原理深度解析

### 2.1 灰階轉換與高斯模糊（Grayscale Conversion & Gaussian Blur）

#### 核心定義
將三通道彩色影像降維為單通道亮度純量場（Luminance Scalar Field），並透過二維各向同性高斯核（Isotropic Gaussian Kernel）執行空間域低通卷積，在保留主要幾何物體邊界的前提下抑制高頻感測器熱雜訊與金屬表面微紋理。

#### 數學公式與底層機制
1. **亮度加權灰階轉換**：人類視網膜錐狀細胞對綠光波段最敏感、紅光次之、藍光最弱。OpenCV 的 `cv2.COLOR_BGR2GRAY` 遵循 ITU-R BT.601 標準加權係數，將順序為 $(B, G, R)$ 的像素映射為單通道灰階強度 $I(x, y)$：
   $$I(x, y) = 0.114 \cdot B(x, y) + 0.587 \cdot G(x, y) + 0.299 \cdot R(x, y)$$
   在實作底層，OpenCV 使用 14 位元定點整數運算避免浮點開銷：$I = (1868 \cdot B + 9617 \cdot G + 4899 \cdot R + 8192) \gg 14$。

2. **二維高斯卷積核與頻域低通特性**：連續二維零均值各向同性高斯函數定義為：
   $$G_{\sigma}(u, v) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{u^2 + v^2}{2\sigma^2}\right)$$
   對於奇數尺寸 $k \times k$（半徑 $m = \frac{k-1}{2}$）的離散核，平滑影像 $I_{\text{blur}}$ 為離散卷積：
   $$I_{\text{blur}}(x, y) = \frac{1}{Z} \sum_{u=-m}^{m} \sum_{v=-m}^{m} G_{\sigma}(u, v) \, I(x - u, y - v), \quad Z = \sum_{u=-m}^{m} \sum_{v=-m}^{m} G_{\sigma}(u, v)$$
   高斯函數具備兩項關鍵數學優勢：
   - **行列可分離性（Separability）**：$G_{\sigma}(u, v) = g_{\sigma}(u) \cdot g_{\sigma}(v)$，使二維卷積時間複雜度由 $\mathcal{O}(W H k^2)$ 降至兩次一維卷積的 $\mathcal{O}(2 W H k)$。
   - **傅立葉對偶性**：高斯函數的傅立葉轉換 $\mathcal{F}\{G_{\sigma}\}(\omega_x, \omega_y) = \exp\left(-\frac{\sigma^2(\omega_x^2 + \omega_y^2)}{2}\right)$ 仍為高斯函數，在頻率域單調衰減高頻分量，完全不會產生均值濾波（Box Filter，頻域為 $\operatorname{sinc}$ 函數）常見的吉布斯振鈴偽影（Gibbs Ringing Artifacts）。

3. **拉普拉斯變異數（Laplacian Variance）與高頻能量評估**：影像的一階與二階微分運算在頻域分別等效於乘以 $j\omega$ 與 $-\omega^2$，會劇烈放大高頻雜訊。評估影像銳利度與高頻雜訊能量的經典分析指標為拉普拉斯算子 $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$ 響應圖的全域統計變異數：
   $$\operatorname{Var}(\nabla^2 I) = \frac{1}{WH} \sum_{x=0}^{W-1} \sum_{y=0}^{H-1} \left(\nabla^2 I(x, y) - \mu_{\nabla^2}\right)^2$$
   當原始高解析度影像含有背景紙張纖維紋理、JPEG 區塊量化高頻諧波與鍍鉻扳手微反光顆粒時，$\operatorname{Var}(\nabla^2 I)$ 數值偏高；經過高斯濾波（拉普拉斯—高斯算子 Laplacian of Gaussian, LoG）後，波長小於 $\sigma$ 的微結構二階導數趨近於零，$\operatorname{Var}(\nabla^2 I)$ 顯著下降，確保後續 Sobel 梯度算子不會在平坦背景處觸發大量偽邊緣。（註：拉普拉斯變異數屬評估平滑程度與對焦清晰度的理論診斷指標，本專案執行期管線直接以固定或滑桿控制之高斯核抑制高頻能量，未額外插入動態拉普拉斯分支。）

#### 專案對應參數意義
於 `core/preprocess.py` 的 `to_gray_and_blur(image, ksize=7, sigma=0.0)` 中：
- `ksize=7`：使用 $7 \times 7$ 奇數對稱視窗（強制驗證 `ksize >= 3` 且為奇數，確保存在唯一中心錨點 $(0, 0)$，避免相位平移偏差）。
- `sigma=0.0`：觸發 OpenCV 內建標準差自動推導公式：
  $$\sigma = 0.3 \times \left(\frac{k - 1}{2} - 1\right) + 0.8$$
  代入 $k = 7$ 得 $\sigma = 0.3 \times (3 - 1) + 0.8 = 1.4\text{ px}$。此時半徑 $3\text{ px}$ 恰覆蓋約 $2.14\sigma$（涵蓋一維高斯分佈約 $96.8\%$ 的權重面積），截斷誤差極小。

#### 邊界失效條件
- **欠平滑（`ksize=3`）**：800 萬畫素（8MP）影像中，背景桌面刮痕與金屬拉絲紋理寬度常達 $2\text{--}3\text{ px}$，核過小將使偽邊緣穿透 Canny 低閾值，污染輪廓拓撲。
- **過平滑（`ksize >= 15`）**：大尺度高斯模糊會引起**邊緣位移效應（Edge Localization Shift）**與角點鈍化，不僅使扳手尖端輪廓向外擴散，也會平滑硬幣邊緣梯度峰值，導致霍夫圓半徑 $r$ 估計偏移並放大比例尺誤差。

---

### 2.2 針孔成像模型與硬幣比例尺校正（Pinhole Camera Model & Coin Scale Calibration）

#### 核心定義
利用同一拍攝平面上已知真實物理直徑（$D_{\text{coin}} = 28.0\text{ mm}$）的新台幣 50 元硬幣影像像素半徑，逆推當前工作距離下的單像素物理尺寸（空間解析度 `mm/px`），建立像素空間至歐氏物理空間的線性尺度映射。

#### 數學公式與底層機制
1. **針孔透視投影與比例尺推導**：設相機等效焦距為 $f$（單位：mm）、感光元件單一像素物理間距為 $p_s$（單位：mm/px），定義內部焦距像素常數 $f_{\text{px}} = f / p_s$。物空間中位於光軸垂直平面（深度 $Z$）上長度為 $L_{\text{mm}}$ 的線段，成像於感光元件上的像素長度 $L_{\text{px}}$ 滿足相似三角形關係：
   $$L_{\text{px}} = f_{\text{px}} \cdot \frac{L_{\text{mm}}}{Z} \implies s(Z) \triangleq \text{mm\_per\_px} = \frac{L_{\text{mm}}}{L_{\text{px}}} = \frac{Z}{f_{\text{px}}}$$
   將深度 $Z_{\text{coin}}$ 處測得之 50 元硬幣像素半徑 $r$（像素直徑 $d_{\text{px}} = 2r$）與法定直徑 $D_{\text{coin}} = 28.0\text{ mm}$ 代入，即得校正比例尺：
   $$\text{mm\_per\_px} = \frac{D_{\text{coin}}}{2r} = \frac{28.0}{2r}$$

2. **跨工作距離不可共用比例尺之物理必然性**：由於 $s(Z) = Z / f_{\text{px}}$ 與物距 $Z$ 成正比，當工作距離由 $20\text{ cm}$ 切換至 $25\text{ cm}$ 與 $31\text{ cm}$ 時，理論比例尺比值應接近 $20 : 25 : 31 = 1 : 1.25 : 1.55$。檢驗 `outputs/results.csv` 實測平均值：
   - $Z = 20\text{ cm}$：平均 $\bar{s}_{20} = 0.1157\text{ mm/px}$（對應 $\bar{r} \approx 121.0\text{ px}$）
   - $Z = 25\text{ cm}$：平均 $\bar{s}_{25} = 0.1428\text{ mm/px} \approx 1.234 \, \bar{s}_{20}$（對應 $\bar{r} \approx 98.0\text{ px}$）
   - $Z = 31\text{ cm}$：平均 $\bar{s}_{31} = 0.1806\text{ mm/px} \approx 1.561 \, \bar{s}_{20}$（對應 $\bar{r} \approx 77.5\text{ px}$）
   若錯誤地將 $20\text{ cm}$ 比例尺套用於 $31\text{ cm}$ 影像，量測長度將嚴重低估約 $36\%$，故每一工作距離（乃至於每一張手持／微調高度拍攝之影像）均須獨立執行硬幣校正。

3. **物體高度差視差效應（Out-of-Plane Thickness Parallax）與系統性正向高估**：上述公式隱含「共平面假設（Coplanarity Assumption）」：$Z_{\text{wrench}} = Z_{\text{coin}}$。然而在三維物理空間中，50 元硬幣厚度僅 $h_{\text{coin}} \approx 2.2\text{ mm}$，而大型梅開扳手（特別是開口端與梅花端頭部）厚度達 $h_{\text{wrench}} \approx 6\text{--}12\text{ mm}$。扳手上表面距離鏡頭光心更近，有效物距縮短為 $Z_{\text{eff}} = Z - \Delta h$（其中 $\Delta h = h_{\text{wrench}} - h_{\text{coin}} > 0$）。在非遠心鏡頭（Non-Telecentric Lens）發散光束下，實際量測長度 $\hat{L}_{\text{mm}}$ 為：
   $$\hat{L}_{\text{mm}} = L_{\text{px, wrench}} \cdot s(Z_{\text{coin}}) = \left(f_{\text{px}} \frac{L_{\text{true}}}{Z - \Delta h}\right) \cdot \frac{Z}{f_{\text{px}}} = L_{\text{true}} \cdot \frac{Z}{Z - \Delta h} \approx L_{\text{true}} \left(1 + \frac{\Delta h}{Z}\right)$$
   此外，扳手兩端位於畫面左右離軸區域（Off-Axis Region），視線以斜角掠過具厚度的立體端面外側稜線，進一步將端點投影向外推展。此幾何光學不等式 $\frac{Z}{Z - \Delta h} > 1$ 從第一性原理證明：只要待測扳手厚於硬幣，單目針孔系統必然產生**系統性正向高估（Positive Overestimation）**，且工作距離 $Z$ 越短，$\frac{\Delta h}{Z}$ 項越大，高估百分比越劇烈。

#### 專案對應參數意義
於 `detect_coin_and_calibrate` 中，`coin_diameter_mm=28.0` 鎖定新台幣 50 元硬幣規格；每張影像即時求取專屬 `(cx, cy_full, r)` 與 `mm_per_px`，完全杜絕跨距離或跨張次腳架微移帶來的尺度漂移。

#### 邊界失效條件
- 相機光軸未嚴格垂直於桌面（存在俯仰角 Pitch 或滾轉角 Roll）：畫面上下或左右深度 $Z(x, y)$ 呈線性梯度分佈，位於畫面下半部的硬幣與位於畫面中上部的扳手不再處於等距平面，產生透視梯形失真（Keystone Distortion）。
- 待測物厚度遠大於硬幣且工作距離極近（如 $Z < 15\text{ cm}$）：近距透視放大率非線性劇增，必須改用物方遠心鏡頭（Object-Space Telecentric Lens）或雙平面高度補償才能消除視差。

---

### 2.3 霍夫圓形轉換（Hough Circle Transform, `HOUGH_GRADIENT`）

#### 核心定義
利用圓周邊緣像素的局部灰階梯度向量必指向（或背離）圓心的幾何對稱性，將三維圓參數空間搜尋拆解為「二維圓心投票」與「一維半徑直方圖統計」的二階段特徵偵測演算法。

#### 數學公式與底層機制
1. **標準三維霍夫空間的維度災難**：平面圓方程式為 $(x - a)^2 + (y - b)^2 = r^2$，含三個未知參數 $(a, b, r)$。若對每個邊緣點在三維累加器陣列（3D Accumulator Array）掃描所有 $(a, b, r)$，空間與時間複雜度高達 $\mathcal{O}(W \cdot H \cdot (r_{\max} - r_{\min}))$，在 8MP 影像上運算量過於龐大。
2. **`HOUGH_GRADIENT` 二階段降維投票機制**：
   - **第一階段（2D 圓心累加投票）**：內部先以 `param1` 與 `param1 / 2` 執行 Canny 邊緣擷取，並以 Sobel 算子計算每個邊緣點 $(x_i, y_i)$ 的梯度向量 $\nabla I(x_i, y_i) = [G_x, G_y]^\top$。由於圓的法線與梯度共線，圓心必落在通過 $(x_i, y_i)$ 且方向為 $\pm \frac{\nabla I}{\|\nabla I\|}$ 的射線段上（長度限制於 $[r_{\min}, r_{\max}]$）：
     $$a = x_i \pm t \frac{G_x}{\sqrt{G_x^2 + G_y^2}}, \quad b = y_i \pm t \frac{G_y}{\sqrt{G_x^2 + G_y^2}}, \quad t \in [r_{\min}, r_{\max}]$$
     沿此線段對二維圓心累加器 $A(a, b)$ 投下票數。局部極大值且票數超過 `param2` 者即為候選圓心 $(\hat{a}, \hat{b})$。
   - **第二階段（1D 半徑峰值估計）**：針對每個候選圓心 $(\hat{a}, \hat{b})$，計算其與所有非零邊緣像素的歐氏距離 $d_j = \sqrt{(x_j - \hat{a})^2 + (y_j - \hat{b})^2}$，在 $[r_{\min}, r_{\max}]$ 區間建立一維距離直方圖，取支撐點數最高之峰值位置作為最終半徑 $\hat{r}$。

#### 專案對應參數意義
於 `core/preprocess.py` 的 `detect_coin_and_calibrate` 中：
- `roi_y_ratio=0.58`：僅裁切影像下半部 $y \in [\lfloor 0.58 H \rfloor, H)$（佔畫面下方 $42\%$ 高度）送入偵測，偵測完成後再以 `cy_full = float(cy) + roi_y` 還原全圖座標。**這是極關鍵的防誤檢設計**：梅開扳手的「梅花端（Box-End）」本身就是一個金屬同心圓環，其外徑與內孔像素半徑往往恰好落在 $[55, 160]\text{ px}$ 區間內，且圓度極高；若全圖搜尋，`HoughCircles` 極易將大型扳手梅花端誤判為 50 元硬幣。透過空間先驗裁切下半部 ROI，直接從定義域上排除位於畫面中上方的扳手本體。
- `dp=1.2`：累加器解析度反比係數。設為 `1.2` 代表圓心累加器寬高縮放為輸入影像的 $1 / 1.2 \approx 83.3\%$，允許微量法線交會發散（容忍硬幣邊緣齒紋或微橢圓透視變形）落入同一投票格，提升峰值穩定度並減少記憶體消耗。
- `min_dist=100.0`：候選圓心間的最小歐氏距離（px），防止同一枚硬幣的外緣與內圈浮雕產生雙重同心圓偵測。
- `param1=60.0`：傳遞給內部 Canny 偵測器的高閾值（低閾值自動設為 `param1 / 2 = 30.0`）。因黃銅色 50 元硬幣與背景對比有時低於銀亮鍍鉻扳手，採用較溫和的 `60.0` 確保硬幣圓弧完整不斷裂。
- `param2=35.0`：圓心累加器票數門檻。越低越容易檢出假圓，越高越容易漏檢反光硬幣；`35.0` 在 30 張樣本達成 $100\%$ 檢出率。
- `min_radius=55, max_radius=160`：鎖定物理尺度邊界。對應 `mm_per_px` 範圍為 $[\frac{28}{320}, \frac{28}{110}] = [0.0875, 0.2545]\text{ mm/px}$，完整涵蓋 $20\text{ cm}$（$r \approx 121\text{ px}$）、$25\text{ cm}$（$r \approx 98\text{ px}$）與 $31\text{ cm}$（$r \approx 77.5\text{ px}$）三個工作距離。

#### 邊界失效條件
- 硬幣擺放位置高於畫面 $58\%$ 分界線（$y - r < 0.58 H$）：圓周上半部被 ROI 截斷，導致累加票數跌破 `param2=35` 或半徑估計偏小。
- 強烈側向光源在硬幣旁投射出新月形濃重陰影：`HOUGH_GRADIENT` 第二階段可能將外擴陰影邊緣納入半徑直方圖峰值，使估計半徑 $\hat{r}$ 偏大 $1\text{--}2\text{ px}$（例如 `31_09.jpg` 測得 `mm_per_px=0.1754`，較同組均值 `0.1806` 低約 $2.9\%$，即源於 $\hat{r}$ 偏大近 $2.2\text{ px}$）。

---

### 2.4 Canny 邊緣偵測（Canny Edge Detection）

#### 核心定義
滿足「低誤檢率（Good Detection）」、「高精度單像素定位（Good Localization）」與「單一邊緣單次響應（Single Response）」三大最佳化準則的多階段梯度邊緣擷取演算法。

#### 數學公式與底層機制
在步驟 02 已完成高斯平滑的基礎上，`cv2.Canny` 依序執行三個核心運算：
1. **Sobel 梯度幅值與方向計算**：以 $3 \times 3$ Sobel 卷積核求取水平與垂直一階偏導數近似值：
   $$\mathbf{K}_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \quad \mathbf{K}_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix}$$
   $$G_x = \mathbf{K}_x * I_{\text{blur}}, \quad G_y = \mathbf{K}_y * I_{\text{blur}}$$
   OpenCV 預設 `L2gradient=False`，採用計算效率更高的 $L_1$ 範數計算梯度幅值 $M(x, y) = |G_x| + |G_y|$（理論歐氏範數為 $\sqrt{G_x^2 + G_y^2}$），並計算梯度方向角 $\theta(x, y) = \operatorname{atan2}(G_y, G_x)$。
2. **非極大值抑制（Non-Maximum Suppression, NMS）**：將連續梯度方向角 $\theta$ 量化至四個離散區間：$0^\circ$（水平）、$45^\circ$（主對角）、$90^\circ$（垂直）、$135^\circ$（副對角）。對每個像素比較其沿梯度正負方向相鄰兩個像素 $M_+, M_-$ 的幅值：
   $$M_{\text{NMS}}(x, y) = \begin{cases} M(x, y), & \text{if } M(x, y) \ge M_+ \text{ and } M(x, y) \ge M_- \\ 0, & \text{otherwise} \end{cases}$$
   此步驟將高斯模糊後寬達數個像素的緩坡梯度脊線（Gradient Ridge）削薄為嚴格的 **1 像素寬度（1-px Thin Edge）**骨架。
3. **雙閾值分類與滯後連接（Dual-Thresholding & Hysteresis）**：設定高低閾值 $T_{\text{high}} > T_{\text{low}}$：
   - **強邊緣（Strong Edge）**：$M_{\text{NMS}} \ge T_{\text{high}}$，無條件保留（賦值 `255`）。
   - **非邊緣（Suppressed）**：$M_{\text{NMS}} < T_{\text{low}}$，無條件剔除（賦值 `0`）。
   - **弱邊緣（Weak Edge）**：$T_{\text{low}} \le M_{\text{NMS}} < T_{\text{high}}$，僅當其在 8-連通鄰域（8-Connectivity Graph）中可透過路徑連通至任一強邊緣像素時才予以保留，否則剔除。

#### 專案對應參數意義
於 `detect_edges(blurred, low_threshold=30, high_threshold=100)` 中：
- `high_threshold=100`、`low_threshold=30`（高低比約 $3.33 : 1$，符合 Canny 原論文建議之 $2:1 \sim 3:1$ 區間）。扳手多數金屬外緣與背景具明顯明暗落差（$M > 100$）可作為強邊緣種子；而在扳手柄部曲面反光過渡區，局部對比度下降至 $30 \le M < 100$，滯後連接能順著強邊緣將這些弱過渡段拉回連續輪廓中，同時阻絕背景中孤立存在的弱雜訊（$M \approx 40$ 但不與強邊緣相連）。

#### 邊界失效條件
- **鏡面高光飽和（Specular Saturation）**：當頂部光源直射鍍鉻扳手平面，使扳手局部表面灰階值飆升至與白色背景相近的 `240–255` 時，內外對比梯度跌破 $T_{\text{low}} = 30$，滯後連接鏈斷裂，形成數十像素長的邊緣缺口。
- **雙重陰影邊緣（Double Shadow Edges）**：斜向照明使扳手本體外緣之外再產生一條平行投射陰影邊界，兩者均超過 $T_{\text{high}}$，使扳手外輪廓向外虛胖。

---

### 2.5 機率霍夫直線偵測（Probabilistic Hough Line Transform, `HoughLinesP`）

#### 核心定義
將笛卡兒平面上的二值邊緣點映射至極座標正弦曲線參數空間 $(\rho, \theta)$ 進行隨機子集共線投票，直接提取有限長度線段端點 $(x_1, y_1, x_2, y_2)$，並結合斜率極角篩選精準抹除背景中央垂直縫線。

#### 數學公式與底層機制
1. **赫塞法線式（Hesse Normal Form）避免垂直斜率奇異性**：斜截式 $y = mx + c$ 在直線接近垂直（$\alpha \to 90^\circ$）時斜率 $m \to \pm\infty$，無法離散化建表。霍夫直線轉換改採原點至直線之有向法線距離 $\rho$ 與法線夾角 $\theta$ 參數化：
   $$\rho = x \cos\theta + y \sin\theta, \quad \theta \in [0, \pi), \; \rho \in [-R_{\text{diag}}, R_{\text{diag}}]$$
   其中 $R_{\text{diag}} = \sqrt{W^2 + H^2}$。影像空間中一個邊緣點 $(x_0, y_0)$ 對應參數空間中一條正弦曲線；影像空間中共線的 $K$ 個點，其正弦曲線必交會於同一個 $(\rho^*, \theta^*)$ 網格並累積 $K$ 票。
2. **機率抽樣與有限線段回溯（Progressive Probabilistic Mechanism）**：相較於標準 `HoughLines` 遍歷全部邊緣點且僅回傳無限延伸直線 $(\rho, \theta)$，`HoughLinesP` 隨機抽取前景邊緣點投入累加器；一旦某網格 $(\rho^*, \theta^*)$ 票數跨越門檻 `threshold`，立即沿該直線方向在空間域掃描連通像素（容許小於 `maxLineGap` 的間斷），組合成具體線段 $(x_1, y_1, x_2, y_2)$ 並將已歸屬像素自待抽樣池移除，僅保留長度 $\ge$ `minLineLength` 的線段。
3. **極角方向濾波與抹線副作用**：對每條檢出線段計算其與水平軸之銳角夾角 $\phi \in [0^\circ, 90^\circ]$：
   $$\phi = \operatorname{atan2}\left(|y_2 - y_1|, \, |x_2 - x_1|\right) \cdot \frac{180^\circ}{\pi}$$
   保留滿足 $\phi \ge 90^\circ - \Delta\phi_{\text{tol}}$ 之近垂直線段，並以背景值 `0` 繪製粗線覆蓋。由於背景縫線由上至下貫穿畫面中央，而扳手橫跨中央放置，兩者呈正交十字相交；**抹除垂直黑線的同時，必然同步切斷扳手上下兩側水平邊緣**，在扳手柄部中央留下寬度至少為抹線筆刷寬度的「人為柄部斷口」。

#### 專案對應參數意義
於 `core/preprocess.py` 的 `remove_background_lines` 中：
- `rho=1.0`、`theta=np.pi / 180.0`：參數網格解析度為 $1\text{ px}$ 與 $1^\circ$。
- `threshold=80`、`min_line_length=150`、`max_line_gap=40`：背景中央拼接黑線長度貫穿全圖（數千像素），即使被扳手遮擋截斷為上下兩段，單段仍遠長於 `150 px`；設 `max_line_gap=40` 可容忍 Canny 邊緣在背景線上的微小斷續，而 `min_line_length=150` 則避免誤抓扳手開口端短小的垂直顎部邊緣（多短於 $150\text{ px}$）。
- `vertical_tol_deg=15.0`：篩選條件為 $\phi \ge 75.0^\circ$（即偏離鉛垂線 $\pm 15^\circ$ 內）。觀察 `outputs/results.csv` 全資料集 30 支扳手主軸傾角 `angle_deg` 分佈於 $[-2.68^\circ, +4.38^\circ]$，水平扳手柄部邊緣（$\phi < 5^\circ$）與垂直背景縫線（$\phi \approx 90^\circ$）在角度空間相距逾 $80^\circ$，具備極寬廣的安全決策邊界。
- `erase_thickness=15`：因背景黑線本身具一定物理寬度，Canny 會在黑線左右兩側各產生一條平行單像素邊緣（雙軌線），加上線段端點微幅斜率誤差，單像素寬度抹除無法清乾淨雙軌殘影，故必須以 `thickness=15` 的黑色帶狀遮罩徹底覆蓋，代價是在扳手柄部直接鑿出 $\ge 15\text{ px}$ 的確定性斷裂缺口。

#### 邊界失效條件
- **扳手大幅傾斜放置**：若扳手旋轉角度超過 $65^\circ\text{--}75^\circ$，扳手長直柄部自身的長邊將滿足 $\phi \ge 75^\circ$ 且長度 $> 150\text{ px}$，遭 `remove_background_lines` 當作背景垂直線直接抹除，導致主體輪廓毀滅。
- **超大型扳手垂直端面誤抹**：若 20 cm 特大號扳手（如 01 號，`339 mm`）頭部恰有近垂直切面且像素高度超過 `150 px`，該局部邊緣亦可能被短暫抹除（需依賴後續閉運算補回）。

---

### 2.6 數學形態學閉運算（Morphological Closing）

#### 核心定義
對二值邊緣影像先執行結構元素膨脹（Dilation）以向外擴張前景並融合鄰近斷裂端點，再以相同結構元素執行等次數腐蝕（Erosion）將外擴邊界等量縮回原位的非線性集合幾何算子。

#### 數學公式與底層機制
1. **膨脹與腐蝕的集合論定義**：設 $A \subseteq \mathbb{Z}^2$ 為二值前景點集（像素值 `255`），$B \subseteq \mathbb{Z}^2$ 為對稱結構元素（即反射集 $\hat{B} = \{-b \mid b \in B\} = B$），$(B)_z = \{b + z \mid b \in B\}$ 表示將 $B$ 平移至中心 $z$：
   - **膨脹（Dilation）**：只要結構元素平移至 $z$ 時與原集合 $A$ 有交集，$z$ 即納入前景：
     $$A \oplus B = \{z \in \mathbb{Z}^2 \mid (\hat{B})_z \cap A \neq \emptyset\} = \bigcup_{a \in A} (B)_a$$
   - **腐蝕（Erosion）**：唯有結構元素平移至 $z$ 時完全包含於 $A$ 內部，$z$ 才得以保留：
     $$A \ominus B = \{z \in \mathbb{Z}^2 \mid (B)_z \subseteq A\} = \bigcap_{b \in B} (A)_{-b}$$

2. **閉運算橋接斷口且保持外尺寸的幾何機制**：閉運算定義為先膨脹後腐蝕：
   $$A \bullet B = (A \oplus B) \ominus B$$
   考慮一條在兩端斷開、缺口距離為 $d$ 的水平邊緣線段，以及扳手最左／最右兩端的外凸端點（Convex Extremities）：
   - 在**膨脹階段**，結構元素半徑為 $R_B$：缺口左右兩端各自向中央延伸 $R_B$，只要缺口寬度 $d \le 2 R_B$，左右膨脹區即重疊連通為單一實心橋樑；與此同時，扳手最左端與最右端的外緣也向外虛胖了 $R_B$。
   - 在**腐蝕階段**，所有與背景相鄰的自由外邊界均向內收縮 $R_B$：扳手最左端與最右端向外虛胖的 $R_B$ 被**精準削回原始邊緣座標**（淨位移 $R_B - R_B = 0$）；然而，先前已在內部交會融合的缺口橋樑，因內部已無背景像素（不再是自由外邊界），腐蝕無法從橋樑內部由內向外侵蝕，從而永久保留拓撲連通性！

3. **多迭代等效橋接距離公式**：在 OpenCV 中，`cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=n)` 的底層實作為**連續執行 $n$ 次膨脹，再連續執行 $n$ 次腐蝕**（注意並非單次閉運算重複 $n$ 次，因為單次閉運算具冪等性 $(A \bullet B) \bullet B = A \bullet B$，重複無效；而 $\underbrace{(\cdots(A \oplus B)\cdots \oplus B)}_{n} \ominus \cdots \ominus B$ 等效於使用 $n$ 重閔可夫斯基和結構元素 $B^{\oplus n}$ 進行一次大尺度閉運算）。
   對於奇數尺寸 $k \times k$ 的橢圓結構元素（`cv2.MORPH_ELLIPSE`），單次半徑為 $r_k = \frac{k - 1}{2}$，執行 $n$ 次迭代的單側外擴半徑為 $R_{\text{eff}} = n \cdot r_k = \frac{n(k - 1)}{2}$，因此**最大可橋接兩端點間距 $d_{\max}$** 為：
   $$d_{\max}(k, n) = 2 R_{\text{eff}} = n (k - 1)$$

#### 專案對應參數意義與 `21 → 31 → 45` 斷裂失效演進實例
於 `core/measure.py` 的 `close_edges(cleaned_edges, ksize=45, iterations=2)` 中：
- 採用 `cv2.MORPH_ELLIPSE` 而非 `MORPH_RECT`：正方形核在 $45^\circ$ 對角方向半徑為 $\sqrt{2} r_k \approx 1.414 r_k$，具強烈方向偏差；橢圓（圓盤）核各向同性（Isotropic），對任意斜率邊緣及圓弧頭部的橋接與回縮一致。
- **`ksize` 由 `21 → 31 → 45`（搭配 `iterations=2`）之除錯演進解析**：
  - **第一階段 `ksize=21, iterations=2`**：單側半徑 $r_{21}=10\text{ px}$，$R_{\text{eff}}=20\text{ px}$，理論最大橋接跨度 $d_{\max} = 2 \times 20 = 40\text{ px}$。若僅有步驟 05 `erase_thickness=15` 造成的純人工垂直切口（約 $15\text{--}18\text{ px}$），$40\text{ px}$ 原可縫合；但實際影像中，鍍鉻扳手柄部中央常同時發生**鏡面高光飽和漏檢**，高光斷裂區與人工抹線區疊加形成**複合型長斷口（Compound Gap）**，在 20 cm 高解析度（`0.1157 mm/px`）下，物理上僅 $6\text{ mm}$ 的反光帶即長達 $52\text{ px} > 40\text{ px}$，導致扳手左半段與右半段完全分離，量測總長直接腰斬。
  - **第二階段 `ksize=31, iterations=2`**：單側半徑 $r_{31}=15\text{ px}$，$R_{\text{eff}}=30\text{ px}$，$d_{\max} = 60\text{ px}$。雖修復了中小型扳手的一般複合斷口，但在 20 cm 大型高反光樣本或柄部上下雙邊同時弱邊緣處，斷口跨度達 $65\text{--}85\text{ px}$，且若柄部寬度大於 $60\text{ px}$ 時上下單像素邊緣在內部未能交會形成封閉外環，任何一側殘留缺口仍會令外輪廓斷裂或內縮。
  - **最終定案 `ksize=45, iterations=2`**：單側半徑 $r_{45}=22\text{ px}$，$R_{\text{eff}}=44\text{ px}$，等效橋接跨度達 **$d_{\max} = 88\text{ px}$**（在 20 cm 下相當於可跨越約 $10.2\text{ mm}$ 的表面反光盲區，同時使寬度 $\le 88\text{ px}$ 的整個扳手柄部上下邊緣直接向內融合為實心高面積連通域），使全部 30 張影像（包含最短 03 號 `128 mm` 與最長 01 號 `339 mm`）達到 $100\%$ 輪廓完整封閉。

#### 邊界失效條件
- **鄰近物體沾黏（Object Merging）**：若 50 元硬幣擺放位置距離扳手邊緣小於 $d_{\max} = 88\text{ px}$，閉運算膨脹階段會將硬幣與扳手焊接為單一巨型連通輪廓，直接破壞後續輪廓分離與 PCA 長度計算。
- **凹槽填平效應（Concavity Filling）**：對於扳手開口端（Open-End）的 U 型凹槽，若兩顎尖端開口寬度小於 $88\text{ px}$，閉運算會將開口凹槽填滿成平直或微凸封口（詳見第 4.3 節檢核第 6 題對主軸投影長度的影響分析）。

---

### 2.7 輪廓拓撲與編碼（Contour Topology & Encoding, `findContours`）

#### 核心定義
透過 Suzuki-Abe 邊界追蹤演算法自二值閉運算影像提取前景連通元之拓撲外邊界有序點序列，並結合面積門檻與一階影像矩質心距離排斥機制鎖定唯一扳手點集。

#### 數學公式與底層機制
1. **檢索模式 `RETR_EXTERNAL`**：二值影像中常呈巢狀孔洞結構（如梅花端內孔、閉運算後柄部內部未完全填滿之空腔）。`cv2.RETR_EXTERNAL` 僅回傳拓撲階層樹最外層的父輪廓（Outer Parent Borders），徹底忽略所有內部孔洞子輪廓，確保扳手只對應單一外包絡點集。
2. **鏈碼近似模式：`CHAIN_APPROX_NONE` vs `CHAIN_APPROX_SIMPLE`**：
   - `CHAIN_APPROX_NONE`：完整保留沿 8-連通邊界行走時的**每一個邊界像素座標**，相鄰點弧長步距恆為 $1\text{ px}$（正交）或 $\sqrt{2}\text{ px}$（對角），空間取樣密度沿周長均勻分佈。
   - `CHAIN_APPROX_SIMPLE`：將水平、垂直及 $45^\circ$ 對角線方向上所有共線連續像素壓縮剔除，**僅保留線段首尾兩個轉折端點**。
   - **為何 PCA 嚴格禁止使用 `CHAIN_APPROX_SIMPLE`**：扳手由「長直平行柄部」與「兩端複雜彎曲顎部」組成。若開啟 `CHAIN_APPROX_SIMPLE`，長達上千像素的筆直柄部上下邊緣會被壓縮成寥寥數個端點，而兩端圓弧狀且非對稱（一端較大開口、一端較小梅花）的頭部卻因曲率連續變化而保留數百個密集頂點！此時點雲質心會嚴重偏向頂點較密集的一端，且共變異數矩陣失去了柄部長軸點群的慣性力矩支撐，導致 PCA 主軸方向受頭部不對稱幾何拉扯而發生顯著角度偏轉。唯有 `CHAIN_APPROX_NONE` 能維持等弧長權重，忠實反映整體幾何長軸。
3. **格林面積與影像矩質心排斥**：
   - 輪廓面積 `cv2.contourArea(cnt)` 基於離散格林定理（鞋帶公式 Shoelace Formula）計算有向多邊形面積：
     $$A = \frac{1}{2} \left| \sum_{i=0}^{N-1} (x_i y_{i+1} - x_{i+1} y_i) \right|$$
   - 空間 $(p+q)$ 階矩定義為 $m_{pq} = \sum (x^p y^q)$（`cv2.moments` 對多邊形內部積分），輪廓幾何質心（Centroid）為：
     $$(\bar{x}, \bar{y}) = \left(\frac{m_{10}}{m_{00}}, \, \frac{m_{01}}{m_{00}}\right)$$
   - 若某候選輪廓質心與步驟 03 檢出硬幣圓心 $(c_x, c_y)$ 滿足歐氏距離 $\sqrt{(\bar{x} - c_x)^2 + (\bar{y} - c_y)^2} < 1.3 r$，則判定該輪廓屬於硬幣（或其閉運算外擴陰影環）並予以剔除。

#### 專案對應參數意義
於 `core/measure.py` 的 `extract_wrench_pca` 中：
- `min_area=2000.0`：濾除背景殘留灰塵與孤立碎邊。即使在最遠 31 cm 拍攝最短的 03 號扳手（`128 mm`，像素長約 $722\text{ px}$、平均寬約 $50\text{ px}$），封閉後面積仍逾 $30,000\text{ px}^2 \gg 2000\text{ px}^2$。
- 硬幣排斥係數 `r * 1.3`：在 20 cm 下 50 元硬幣半徑 $r \approx 121\text{ px}$，圓面積 $\pi r^2 \approx 46,000\text{ px}^2$，甚至可能大於某些細柄短扳手若內部留有未填滿空腔時的輪廓面積！因此不能單靠 `max(candidates, key=cv2.contourArea)` 盲選最大面積，必須先以 `1.3 * r` 排斥硬幣質心鄰域，再於剩餘候選者中取最大面積者作為 `wrench_cnt`。

#### 邊界失效條件
- 若扳手外緣仍殘留一處微小破洞未封死，使內部空腔與外部背景連通，則「外輪廓」會沿破洞鑽入內部形成薄壁雙層折返線，導致圍繞面積 `contourArea` 暴跌；極端情況下若跌破 `min_area=2000.0` 將回傳 `None` 宣告失敗。

---

### 2.8 主成分分析（PCA）與奇異值分解（SVD）主軸量測

#### 核心定義
將扳手外輪廓像素視為二維歐氏空間點雲，藉由奇異值分解（Singular Value Decomposition, SVD）求解最大化投影變異數之正交主軸單位向量（第一主成分），再將全體輪廓點正交投影至該主軸取極值差，獲得具平面旋轉不變性的像素總長度。

#### 數學公式與底層機制
1. **點雲中心化與共變異數最大化**：設扳手外輪廓含 $N$ 個點，構成矩陣 $\mathbf{P} \in \mathbb{R}^{N \times 2}$，第 $i$ 列為 $\mathbf{p}_i = [x_i, y_i]$。計算樣本均值向量 $\boldsymbol{\mu}$ 與中心化資料矩陣 $\mathbf{X} \in \mathbb{R}^{N \times 2}$：
   $$\boldsymbol{\mu} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{p}_i, \qquad \mathbf{X} = \mathbf{P} - \mathbf{1}_N \boldsymbol{\mu}^\top$$
   我們尋找單位方向向量 $\mathbf{u}_1 \in \mathbb{R}^2$（$\|\mathbf{u}_1\|_2 = 1$），使點雲沿 $\mathbf{u}_1$ 方向投影的樣本變異數最大化：
   $$\mathbf{u}_1 = \arg\max_{\|\mathbf{u}\|_2 = 1} \frac{1}{N-1} \|\mathbf{X}\mathbf{u}\|_2^2 = \arg\max_{\|\mathbf{u}\|_2 = 1} \mathbf{u}^\top \mathbf{C} \mathbf{u}, \qquad \mathbf{C} = \frac{1}{N-1} \mathbf{X}^\top \mathbf{X} \in \mathbb{R}^{2 \times 2}$$
   根據對稱矩陣瑞利商定理，$\mathbf{u}_1$ 即為樣本共變異數矩陣 $\mathbf{C}$ 最大特徵值 $\lambda_1$ 對應之單位特徵向量。

2. **薄奇異值分解（Thin SVD）之數值穩定推導**：程式不顯式計算 $\mathbf{X}^\top \mathbf{X}$，而是直接對 $\mathbf{X}$ 執行薄 SVD（`np.linalg.svd(centered, full_matrices=False)`）：
   $$\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$$
   其中 $\mathbf{U} \in \mathbb{R}^{N \times 2}$ 列正交，$\boldsymbol{\Sigma} = \operatorname{diag}(\sigma_1, \sigma_2)$ 滿足奇異值降序排列 $\sigma_1 \ge \sigma_2 \ge 0$，$\mathbf{V}^\top \in \mathbb{R}^{2 \times 2}$（即程式碼中的 `vt`）為正交矩陣。將其代入 $\mathbf{C}$：
   $$\mathbf{C} = \frac{1}{N-1} (\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top)^\top (\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top) = \mathbf{V} \left(\frac{\boldsymbol{\Sigma}^2}{N-1}\right) \mathbf{V}^\top$$
   由此證得：
   - **主軸單位向量（Major Axis）**：即 $\mathbf{V}^\top$ 的第一列 $\mathbf{u}_1 = \text{vt}[0] = [u_{1x}, u_{1y}]^\top$（對應最大特徵值 $\lambda_1 = \frac{\sigma_1^2}{N-1}$）。由於單位特徵向量具正負號對稱性（$\pm\mathbf{u}_1$ 張成同一直線），程式透過 `if major_axis[0] < 0: major_axis = -major_axis` 強制規定主軸指向 $+x$ 右半平面，消除 $180^\circ$ 跳變歧義，再由 $\theta_{\text{deg}} = \operatorname{atan2}(u_{1y}, u_{1x}) \cdot \frac{180^\circ}{\pi}$ 求得主軸傾角。
   - **副軸單位向量（Minor Axis）**：二維平面上將 $\mathbf{u}_1$ 逆時針旋轉 $90^\circ$ 即得嚴格正交之單位副軸 $\mathbf{u}_2 = [-u_{1y}, u_{1x}]^\top$（滿足 $\mathbf{u}_1 \cdot \mathbf{u}_2 = 0$ 且 $\det([\mathbf{u}_1, \mathbf{u}_2]) = +1$）。
   - **數值優勢**：顯式計算 $\mathbf{X}^\top \mathbf{X}$ 會使矩陣條件數平方（$\kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$），在浮點數運算中損失一半有效位數；直接對 `float64` 型別之 $\mathbf{X}$ 做 Householder/Golub-Kahan SVD 可保持最高機器精度。

3. **正交投影極值差與定向外接框重建**：將所有中心化輪廓點投影至主軸與副軸一維座標系：
   $$\mathbf{t}_{\text{maj}} = \mathbf{X} \mathbf{u}_1 \in \mathbb{R}^N, \qquad \mathbf{t}_{\text{min}} = \mathbf{X} \mathbf{u}_2 \in \mathbb{R}^N$$
   取主軸投影極小值 $t_{\text{maj},\min} = \min_i (\mathbf{t}_{\text{maj}})_i$ 與極大值 $t_{\text{maj},\max} = \max_i (\mathbf{t}_{\text{maj}})_i$（副軸同理得 $t_{\text{min},\min}, t_{\text{min},\max}$），扳手沿主軸方向之真實像素總長度即為：
   $$L_{\text{px}} = t_{\text{maj},\max} - t_{\text{maj},\min}$$
   主軸線段兩端點與定向外接框（PCA-OBB）四頂點由正交基底線性組合逆映射回影像座標系：
   $$\mathbf{p}_{\text{axis},1} = \boldsymbol{\mu} + t_{\text{maj},\min}\mathbf{u}_1, \qquad \mathbf{p}_{\text{axis},2} = \boldsymbol{\mu} + t_{\text{maj},\max}\mathbf{u}_1$$
   $$\mathbf{b}_{rs} = \boldsymbol{\mu} + r \cdot \mathbf{u}_1 + s \cdot \mathbf{u}_2, \quad r \in \{t_{\text{maj},\min}, t_{\text{maj},\max}\}, \; s \in \{t_{\text{min},\min}, t_{\text{min},\max}\}$$

4. **為何優於 `boundingRect` 與未驗證之 `minAreaRect`**：
   - **軸對齊外接矩形（`cv2.boundingRect`）**：強制邊界平行影像 $x, y$ 軸。當長 $L$、寬 $W$ 的扳手存在微小傾角 $\theta$ 時，水平跨度變為 $L|\cos\theta| + W|\sin\theta|$。例如 `25_03.jpg` 傾角 $\theta = 4.38^\circ$，若寬度 $W = 180\text{ px}$，$W\sin(4.38^\circ) \approx +13.7\text{ px}$ 的橫向膨脹會直接混入長度！
   - **最小面積外接矩形（`cv2.minAreaRect`）**：採用旋轉卡尺法（Rotating Calipers）搜尋使外接矩形面積 $A_{\text{rect}}(\phi) = L(\phi) W(\phi)$ 最小的角度 $\phi^*$。然而梅開扳手兩端大小不對稱（開口端寬大、梅花端窄小），整體凸包（Convex Hull）呈**楔形／梯形（Tapered Wedge）**而非矩形！旋轉卡尺為最小化矩形面積，必然讓矩形長邊貼齊連接大頭外緣與小頭外緣的**斜向切線**，導致矩形長軸相對於扳手柄部真實中心軸偏轉 $\Delta\phi = \arctan\left(\frac{W_{\text{open}} - W_{\text{box}}}{2L}\right)$（通常偏轉 $2^\circ\text{--}5^\circ$），所量得的並非沿扳手施力主軸的總長度。PCA 則由整支扳手全周長數千個邊界點的二階慣性張量決定主軸，天然對齊柄部延伸方向。

#### 專案對應參數意義
於 `extract_wrench_pca` 中，同時記錄主軸線上投影端點 `axis_endpoints`（藍色大圓點，繪製黃色主軸量測線）與輪廓上觸發極值的真實物理接觸點 `extreme_points`（`pts[min_idx]`, `pts[max_idx]`，於步驟 07 圖中以洋紅色圓點標出），可直觀驗證量測端點是否精確落在開口顎尖與梅花外緣最遠處。

#### 邊界失效條件
- **長寬比趨近於 1 之短胖或嚴重彎折物體**：當 $\sigma_1 \approx \sigma_2$（退化為圓盤或正方形）時，主軸方向對微小輪廓凸起高度敏感（特徵向量病態）。但標準梅開扳手長寬比約 $5:1 \sim 8:1$（$\sigma_1^2 / \sigma_2^2 > 25$），主軸極為穩健。
- **彎柄／偏置扳手（S-Shaped or Deep-Offset Wrench）**：若扳手柄部非直線對稱，或單側開口顎部呈 $15^\circ$ 大幅不對稱歪頭設計，頭部不對稱質量仍會對 $\mathbf{C}$ 產生微量力矩，使 PCA 主軸較柄部幾何中心線微偏 $0.5^\circ\text{--}1.5^\circ$（餘弦誤差 $1 - \cos(1.5^\circ) \approx 0.034\%$，對總長影響微乎其微）。

---

### 2.9 量測誤差模型與系統偏差分析（Metrology Error Model & Systematic Bias Analysis）

#### 核心定義
建立由像素量測值與校正比例尺推算物理長度之誤差傳播方程式，量化比較絕對誤差與相對誤差，並結合 30 筆實測數據解析「近距透視／厚度視差」與「遠距像素量化離散度」之間的物理權衡。

#### 數學公式與底層機制
1. **量測與評估指標公式**：設扳手基準真實長度為 $L_{\text{gt}}$（`ground_truth_mm`），換算長度 $\hat{L}_{\text{mm}}$（`length_mm`）、絕對誤差 $E_{\text{abs}}$（`abs_error_mm`）與相對誤差 $E_{\text{rel}}$（`rel_error_pct`）定義為：
   $$\hat{L}_{\text{mm}} = L_{\text{px}} \cdot \text{mm\_per\_px} = L_{\text{px}} \cdot \frac{D_{\text{coin}}}{2r}$$
   $$E_{\text{abs}} = \left| \hat{L}_{\text{mm}} - L_{\text{gt}} \right|, \qquad E_{\text{rel}} = \frac{E_{\text{abs}}}{L_{\text{gt}}} \times 100\%$$
2. **一階全微分誤差傳播模型**：對 $\hat{L}_{\text{mm}}(L_{\text{px}}, r) = \frac{D_{\text{coin}} L_{\text{px}}}{2r}$ 取自然對數後求一階全微分，可得帶號相對誤差分解式：
   $$\frac{\delta \hat{L}_{\text{mm}}}{L_{\text{gt}}} \approx \underbrace{\left(\frac{Z_{\text{coin}}}{Z_{\text{coin}} - \Delta h} - 1\right)}_{\text{(I) 厚度視差正偏差}} + \underbrace{\delta_{\text{lens}}(Z, \rho_{\text{img}})}_{\text{(II) 廣角透視與鏡頭畸變}} + \underbrace{\frac{\delta L_{\text{px}}}{L_{\text{px}}}}_{\text{(III) 扳手端點邊緣偏移}} - \underbrace{\frac{\delta r}{r}}_{\text{(IV) 硬幣半徑估計誤差}}$$
   此四項精確支配了全系統的誤差行為：
   - 第 **(I)** 項恆為正值（$\approx +\frac{\Delta h}{Z}$），隨工作距離 $Z$ 增大而衰減。
   - 第 **(II)** 項在近距離 $Z = 20\text{ cm}$ 時最顯著：扳手（特別是長 $339\text{ mm}$ 的 01 號，像素長達 $3200.4\text{ px}$）兩端逼近畫面左右邊緣，廣角視場邊緣斜射視線將具有立體厚度的顎部側面投影進外輪廓中，並疊加手機／工業鏡頭邊緣徑向畸變（Radial Pincushion/Barrel Distortion），造成額外正向拉伸。
   - 第 **(III)** 項來自高斯模糊（$\sigma = 1.4$）使 Canny 梯度極大值略微外移約 $1\text{--}2\text{ px}$、扳手兩端立體倒角投射陰影，以及閉運算對開口端 U 型顎尖微幅外拱效應，多呈現小幅正偏差。
   - 第 **(IV)** 項 $-\frac{\delta r}{r}$ 為比例尺敏感度：當距離拉遠至 $Z = 31\text{ cm}$ 時，硬幣半徑縮小至 $r \approx 77.5\text{ px}$，此時 `HoughCircles` 半徑只要因反光或累加器步階（`dp=1.2`）低估區區 $\delta r = -1.5\text{ px}$，就會直接造成 $+\frac{1.5}{77.5} \approx +1.94\%$ 的全域比例膨脹！例如 `31_02.jpg` 的 `mm_per_px` 跳升至 `0.1881`（對應 $r \approx 74.4\text{ px}$，較同組均值 $77.5\text{ px}$ 偏小約 $3.1\text{ px}$），單此一項即貢獻約 $+4.1\%$ 的額外正誤差，使其相對誤差達該組最高的 `6.89%`。

#### 實測數據對照與系統性正向高估驗證
彙整 `outputs/results.csv` 全部 30 張影像（成功檢出率 $30/30 = 100\%$）之分組統計數據：

| 工作距離 `distance_cm` | 樣本數 | 平均比例尺 `mm_per_px` | 平均硬幣半徑 $\bar{r}$ (px) | 平均絕對誤差 `abs_error_mm` | 最大絕對誤差 `abs_error_mm` | 平均相對誤差 `rel_error_pct` | 最大相對誤差 `rel_error_pct` | 正向高估筆數 ($\hat{L} > L_{\text{gt}}$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **20 cm** | 10 | `0.1157` | ~121.0 | `10.30 mm` | `23.4 mm` (`20_01`) | **`4.99%`** | `7.59%` (`20_02`) | 10 / 10 |
| **25 cm** | 10 | `0.1428` | ~98.0 | `6.50 mm` | `14.3 mm` (`25_06`) | **`3.33%`** | `6.22%` (`25_06`) | 9 / 10 |
| **31 cm** | 10 | `0.1806` | ~77.5 | `6.34 mm` | `15.5 mm` (`31_02`) | **`3.04%`** | `6.89%` (`31_02`) | 9 / 10 |

檢視逐筆帶號誤差（$\hat{L}_{\text{mm}} - L_{\text{gt}}$）：
- 全資料集 30 筆中，高達 **28 筆呈現嚴格正向高估**，僅 2 筆為極微小負向偏差：`25_03.jpg`（$127.0\text{ mm}$ vs $128.0\text{ mm}$，$-1.0\text{ mm}$）與 `31_09.jpg`（$147.6\text{ mm}$ vs $149.0\text{ mm}$，$-1.4\text{ mm}$）。其中 `31_09.jpg` 之所以微幅低估，純粹是因為其硬幣比例尺測得異常偏低的 `0.1754 mm/px`（硬幣半徑多估約 $2.2\text{ px}$）；若以 31 cm 同組平均比例尺 `0.1806` 代入其像素長度 `841.9 px`，換算值為 $152.0\text{ mm} > 149.0\text{ mm}$，即實際上有 **29/30 筆幾何像素跨度均受正視差支配**。
- 當工作距離由 $20\text{ cm} \to 25\text{ cm} \to 31\text{ cm}$ 拉遠時，平均相對誤差由 **`4.99%` $\to$ `3.33%` $\to$ `3.04%`** 單調遞減，完美印證在 8MP 充足像素解析度下，**近距三維厚度視差 $\frac{\Delta h}{Z}$ 與離軸透視延展**遠大於離散像素量化誤差，是主導系統誤差的首要物理瓶頸。

---

## 3. 端對端演算法工作流解析（8-Step Workflow & Data Flow）

### 3.1 完整資料流架構圖

於 `core/pipeline.py` 的 `run_pipeline` 中，8 步流程並非單純線性串列，而是在步驟 02 後分岔為**「比例尺與空間排斥校正流（步驟 03）」**與**「二值拓撲邊緣提取流（步驟 04–06）」**兩條平行支線，再於步驟 07 與 08 匯流融合：

```text
  [輸入影像路徑: str | Path]
               │
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ core/preprocess.py（前處理與幾何校正模組）                                │
│                                                                         │
│  [步驟 01] load_image                                                   │
│   ├─ np.fromfile + cv2.imdecode                                         │
│   └─ 輸出 img: (H, W, 3) uint8 [0..255] ─────────────────────────────┐  │
│               │                                                      │  │
│               ▼                                                      │  │
│  [步驟 02] to_gray_and_blur                                          │  │
│   ├─ cvtColor(BGR2GRAY) + GaussianBlur(7×7, σ=1.4)                   │  │
│   └─ 輸出 gray, blurred: (H, W) uint8 [0..255]                       │  │
│         │                                │                           │  │
│         │ (blurred)                      │ (blurred)                 │  │
│         ▼                                ▼                           │  │
│  [步驟 03] detect_coin_and_calibrate    [步驟 04] detect_edges       │  │
│   ├─ 下半部 ROI (y ≥ 0.58H)              ├─ Canny(low=30, high=100) │  │
│   ├─ HoughCircles (HOUGH_GRADIENT)       └─ 輸出 edges {0, 255}      │  │
│   └─ 輸出 coin_circle=(cx,cy,r),                │                    │  │
│          mm_per_px: float                       ▼                    │  │
│         │                               [步驟 05] remove_bg_lines    │  │
│         │                                ├─ HoughLinesP + 極角 ≥75°  │  │
│         │                                ├─ 以寬度 15 px 塗黑抹除     │  │
│         │                                └─ 輸出 cleaned_edges       │  │
└─────────┼───────────────────────────────────────┼────────────────────┼──┘
          │                                       │                    │
          │                                       ▼                    │
┌─────────┼────────────────────────────────────────────────────────────┼──┐
│ core/measure.py（形態學與 PCA 主軸量測模組）     │                    │  │
│         │                               [步驟 06] close_edges        │  │
│         │                                ├─ MORPH_CLOSE (ELLIPSE)    │  │
│         │                                ├─ 45×45, iter=2 (跨度88px) │  │
│         │                                └─ 輸出 closed_edges        │  │
│         │                                       │                    │  │
│         ├──── (coin_circle 排斥硬幣輪廓) ────────┤                    │  │
│         │                                       ▼                    │  │
│         │                               [步驟 07] extract_wrench_pca │  │
│         │                                ├─ findContours (EXTERNAL)  │  │
│         │                                ├─ 面積/質心(<1.3r)排斥     │  │
│         │                                ├─ 薄 SVD 求主軸與投影極值   │  │
│         │                                └─ 輸出 pca_result (dict)   │  │
│         │                                       │                    │  │
│         └──── (coin_circle, mm_per_px) ─────────┼──► (img 原始彩圖) ◄┘  │
│                                                 ▼                       │
│                                         [步驟 08] calculate_and_vis     │
│                                          ├─ length_mm = px × mm_per_px  │
│                                          ├─ 繪製硬幣/OBB/主軸/端點/文字  │
│                                          └─ 輸出 vis, metrics (dict)    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### 3.2 八步張量維度、型別與數值域演變明細

設原始輸入高解析度彩色影像高度為 $H$、寬度為 $W$（以 8MP 相機為例，$H \times W \approx 2448 \times 3264$ 或同級尺寸），各步驟之記憶體張量形態轉換如下表所示：

| 步驟 | 對應函式 | 輸入張量 Shape / Dtype | 輸出張量／結構 Shape / Dtype | 數值域（Value Domain） | 核心幾何／代數轉換意義 |
|:---:|---|---|---|---|---|
| **01** | `load_image` | 檔案位元組流 `(B,)` `uint8` | `img`: `(H, W, 3)` `uint8` | $\mathbb{Z} \cap [0, 255]$（BGR 三通道） | 解碼 JPEG 壓縮區塊為連續三維像素陣列 |
| **02** | `to_gray_and_blur` | `img`: `(H, W, 3)` `uint8` | `gray`: `(H, W)` `uint8`<br>`blurred`: `(H, W)` `uint8` | $\mathbb{Z} \cap [0, 255]$（單通道亮度） | 色彩空間正交投影降維 + $7\times 7$ 高斯核低通平滑 |
| **03** | `detect_coin_and_calibrate` | `blurred`: `(H, W)` `uint8`<br>內部切片 `(H - roi_y, W)` | `coin_circle`: `(float, float, float) \| None`<br>`mm_per_px`: `float \| None` | $c_x \in [0, W), c_y \in [0.58H, H)$<br>$r \in [55, 160]$, $s \in \mathbb{R}^+$ | 霍夫梯度圓投票定標，建立單張專屬物理比例尺 |
| **04** | `detect_edges` | `blurred`: `(H, W)` `uint8` | `edges`: `(H, W)` `uint8` | 二元集合 $\{0, 255\}$ | Sobel 梯度 + NMS 單像素骨架化 + 雙閾值滯後連通 |
| **05** | `remove_background_lines` | `edges`: `(H, W)` `uint8` | `cleaned_edges`: `(H, W)` `uint8`<br>`removed_lines`: `list[tuple[int,...]]` | 二元集合 $\{0, 255\}$ | 極座標共線偵測，將 $\phi \ge 75^\circ$ 線段周圍 $15\text{ px}$ 歸零 |
| **06** | `close_edges` | `cleaned_edges`: `(H, W)` `uint8` | `closed_edges`: `(H, W)` `uint8` | 二元集合 $\{0, 255\}$ | $45\times 45$ 橢圓核二回膨脹後二回腐蝕，縫合 $\le 88\text{ px}$ 缺口 |
| **07** | `extract_wrench_pca` | `closed_edges`: `(H, W)` `uint8`<br>`coin_circle`: `tuple \| None` | `pca_result`: `dict`（含 `pts`: `(N, 2)` `float64`、`box_corners`: `(4, 2)` `float64`） | 座標與投影量 $\in \mathbb{R}$（雙精度浮點） | 外輪廓追蹤 $\to$ 質心排斥硬幣 $\to$ 薄 SVD 求主軸與極值跨度 |
| **08** | `calculate_and_visualize` | `img`: `(H, W, 3)` `uint8` + 步驟 03, 07 輸出 | `vis`: `(H, W, 3)` `uint8`（`box` 轉 `int32`）<br>`metrics`: `dict` | 影像 `[0, 255]`；指標 $\in \mathbb{R}^+$ | 物理尺度相乘、誤差評估與硬幣／OBB／主軸端點疊圖渲染 |

---

### 3.3 關鍵管線順序決策（Why This Exact Order?）

視覺管線中算子並不具備交換律（Non-Commutative），任意調換順序皆會引發災難性的拓撲崩潰：

1. **為何先做步驟 03（`HoughCircles`）或與步驟 04（`Canny`）平行分岔，而不直接把步驟 04 的 `edges` 餵給圓偵測？**
   - **演算法輸入約束**：OpenCV 的 `cv2.HOUGH_GRADIENT` 必須接收**單通道連續灰階影像**（`blurred`），因為其第一階段需要透過 Sobel 算子計算每個邊緣點的連續梯度方向向量 $(G_x, G_y)$ 以決定圓心投票射線方向；若餵入已二值化的 `{0, 255}` 邊緣圖，階躍邊緣兩側將產生正負雙重偽梯度且方向嚴重失真。
   - **閾值解耦**：硬幣（黃銅材質，對比稍弱）最適合 `param1=60` 的局部 Canny 高閾值，而全圖銀亮扳手搭配背景濾噪最適合 `high_threshold=100`；兩者自 `blurred` 分岔各自處理，互不掣肘。

2. **為何必須先執行步驟 05（去垂直背景中線），才能執行步驟 06（形態學閉運算）？**
   - 背景中央垂直黑線與水平扳手呈「十」字正交貫穿。若先執行 `ksize=45, iterations=2` 的強閉運算，膨脹半徑 $44\text{ px}$ 會在十字交會處產生嚴重的**形態學圓角焊接（Morphological Filleting）**，將垂直黑線與扳手柄部熔接為一體成巨大的十字實心塊！
   - 一旦熔接完成，後續 `HoughLinesP` 將面對寬厚塊狀邊界而非單像素線條；即使強行抹除中線，十字交角處外擴的巨大三角形殘翼仍會留在扳手柄部上下兩側，不僅改變輪廓面積，更會使 PCA 共變異數矩陣在垂直方向變異數暴增，拉歪主軸方向。因此**必須趁邊緣仍為 1 像素寬時先行切斷並抹除垂直線，再用閉運算縫合水平方向的切口**。

3. **為何步驟 06（閉運算）必須在步驟 07（輪廓篩選與 PCA）之前？**
   - 步驟 04 的 Canny 輸出為 1 像素寬線條，再經步驟 05 `erase_thickness=15` 橫切後，扳手已碎裂為左、右兩個互不相連的開放弧線段（Open Curves）。
   - 對未封閉的 1 像素開放曲線執行 `cv2.findContours` 與 `cv2.contourArea`，其包圍面積趨近於 $0\text{ px}^2$（直接被 `min_area=2000.0` 全數過濾歸零，回傳 `None`）；即便局部碰巧封閉，也只會選出左半截或右半截扳手，令量測長度瞬間出現 $>40\%$ 的災難性低估。

4. **步驟 07 如何精準排除硬幣輪廓，避免干擾扳手篩選？**
   - 步驟 04–06 是對**全圖**執行的（並未裁切掉下半部硬幣區域），因此硬幣在 `closed_edges` 中也會形成一個直徑約 $155\text{--}242\text{ px}$ 的完整實心圓盤輪廓，面積高達 $18,800 \sim 46,000\text{ px}^2$，遠超過 `min_area=2000.0`，甚至可能超越內部尚存中空區域的短號扳手輪廓面積！
   - 系統將步驟 03 取得的 `coin_circle = (cx, cy_full, r)` 跨支線注入步驟 07，計算每個面積達標輪廓的一階矩質心 $(\bar{x}, \bar{y})$，凡落入圓心半徑 $1.3 r$ 排斥圈內者一律剔除，從根本上消除了硬幣篡奪 `max(candidates, key=cv2.contourArea)` 寶座的風險。

---

### 3.4 陣列維度相容、高解析度快取與無頭架構機制

1. **OpenCV C++ 綁定之冗餘中間維度重塑（Tensor Reshaping）**：
   - OpenCV Python 綁定為相容 C++ `std::vector<cv::Vec4i>` 與 `std::vector<std::vector<cv::Point>>` 的多通道矩陣表達，`cv2.HoughLinesP` 回傳維度為 `(N, 1, 4)`（1 個列向量含 4 通道），`cv2.findContours` 單一輪廓維度為 `(M, 1, 2)`（1 個列向量含 2 通道）。
   - 程式統一以 `lines.reshape(-1, 4)` 與 `wrench_cnt.reshape(-1, 2)` 剝離長度為 1 的冗餘軸（Squeeze Singleton Dimension），不僅讓結構拆包迴圈與矩陣乘法 `centered @ major_axis` 語意乾淨，且 `reshape` 在連續記憶體（Contiguous Memory）上僅建立零拷貝視圖（Zero-Copy View），時間複雜度為 $\mathcal{O}(1)$。
   - 此外，Windows 環境下傳統 `cv2.imread`／`cv2.imwrite` 底層呼叫 ANSI C `fopen`，遇含非 ASCII 字元之本地路徑會直接回傳 `None` 失敗；`load_image` 與 `save_image` 改採 Python 原生 Unicode 路徑搭配 `np.fromfile(..., dtype=np.uint8)` 與 `cv2.imdecode`／`cv2.imencode` 於記憶體位元組緩衝區完成 JPEG 編解碼，實現跨語系路徑相容。

2. **8MP 影像記憶體壓力與 `max_entries=3` 邊界快取（Bounded Memoization）**：
   - 當 `app.py` 呼叫 `run_pipeline(..., return_intermediates=True)` 時，單次執行回傳包含 3 張三通道全彩圖（`01_original`, `07_pca`, `08_final`）與 5 張單通道灰階／二值圖（`02_gray`, `02_blurred`, `04_edges`, `05_cleaned_edges`, `06_closed_edges`）。以 800 萬畫素計算，單張三通道 `uint8` 佔用 $8\times 10^6 \times 3 \approx 24\text{ MB}$，單張單通道佔用 $\approx 8\text{ MB}$，扣除 `final_image` 與 `08_final` 共用指標參照，**單筆快取項目即消耗約 $3 \times 24 + 5 \times 8 = 112\text{ MB}$ 實體記憶體（RAM）**！
   - Streamlit 的互動模型會在每次滑桿微調時從頭重新執行整個腳本。`@st.cache_data(show_spinner=False, max_entries=3)` 對輸入參數組合計算雜湊鍵（Hash Key）：當使用者在同一組樣本與參數間切換分頁時可 $\mathcal{O}(1)$ 命中快取免重跑 SVD 與形態學；而當連續拖曳滑桿探索數十組參數時，佇列上限 `max_entries=3` 會立即驅逐舊快取（將常駐快取嚴格封頂於 $\approx 336\text{ MB}$ 內），防止無上限快取引發數 GB 的記憶體溢位（Out-Of-Memory, OOM）。
   - 渲染端 `_to_display(step_img, max_w=800)` 先以 `cv2.INTER_AREA`（像素區域面積積分重取樣，縮小高解析度二值單像素線條時不會如最近鄰插值 `INTER_NEAREST` 般讓細線隨機消失斷裂）降採樣至寬度 $800\text{ px}$，並將 OpenCV 的 BGR 通道翻轉為瀏覽器標準 RGB，大幅壓低伺服器至瀏覽器間的 WebSocket 序列化頻寬。

3. **無頭編譯（Headless Execution）原理**：
   - 網頁服務與批次評估腳本均透過瀏覽器 DOM 或磁碟檔案輸出影像，完全不需要本地作業系統視窗管理員（如 `cv2.imshow`、`cv2.waitKey`）。採用無頭架構（`opencv-python-headless`）在編譯期移除了 Qt、GTK+、Win32 HighGUI 與 OpenGL 動態連結庫依賴，不僅大幅縮減套件體積與冷啟動載入時間，更徹底避免多執行緒伺服器環境（如 Streamlit Tornado Worker Threads）觸發主執行緒 GUI 事件迴圈衝突崩潰。

---

## 4. 觀念綜整與深層檢核（Synthesis）

### 4.1 因果補償矩陣表（Causal Compensation Matrix）

整個 8 步量測管線本質上是一連串「引入受控副作用以換取訊噪比，再由下游算子精準補償副作用」的工程閉環：

| 管線步驟與算子 | 解決的核心問題 | 可能引入的副作用（Side Effects） | 由哪一後續步驟與機制補償 | 無法根治的物理／數學極限 |
|---|---|---|---|---|
| **02 高斯模糊**<br>`GaussianBlur(7×7)` | 抑制 8MP 感測器熱雜訊、紙張微紋理與金屬拉絲高頻偽梯度 | 1. 梯度脊線變寬為數像素模糊帶<br>2. 真實物體階躍邊緣向外微移約 $1\text{ px}$ | **步驟 04 Canny 之 NMS** 將模糊梯度脊線重新削薄回嚴格 1 像素寬骨架 | 強平滑造成的亞像素級邊緣外擴與尖銳轉角微幅圓化無法逆轉 |
| **03 下半部硬幣偵測**<br>`HoughCircles` + ROI | 獨立校正每張影像專屬 `mm/px`，並隔絕中上方扳手梅花端圓環誤檢 | 1. 硬幣仍存在於全圖中，會在二值邊緣流產生大型封閉圓輪廓<br>2. 累加器離散步階帶來 $\pm 1\text{--}2\text{ px}$ 半徑抖動 | **步驟 07 質心距離排斥**（$< 1.3r$）利用步驟 03 輸出的 `(cx, cy, r)` 精準剔除硬幣輪廓 | 1. 硬幣與扳手厚度差 $\Delta h$ 引起的近距透視視差高估<br>2. 31 cm 遠距下 $r$ 較小，半徑微抖動會放大比例尺相對波動 |
| **04 Canny 邊緣偵測**<br>`Canny(30, 100)` | 從連續灰階場提取單像素高精度扳手輪廓，透過滯後連接保留弱過渡邊 | 1. 一併檢出貫穿全圖的背景中央垂直黑線<br>2. 鍍鉻強反光飽和區（梯度 $<30$）仍會發生邊緣斷裂 | 1. 背景垂直黑線由 **步驟 05 `HoughLinesP`** 偵測剝離<br>2. 反光斷裂缺口由 **步驟 06 `MORPH_CLOSE`** 橋接 | 若扳手最外端尖端本身與白背景完全反光同色（對比為零），端點真實邊界將永久內縮 |
| **05 機率霍夫抹線**<br>`HoughLinesP` + `line(0, 15)` | 徹底鏟除與扳手正交相交的背景中央垂直縫線雙軌邊緣 | 以寬度 `15 px` 塗黑時，同步將橫跨中央的扳手柄部上下邊緣硬生生切斷為左右兩截 | **步驟 06 形態學閉運算**（橋接跨度 $88\text{ px} \gg 15\text{ px}$）無縫重連柄部切口 | 若待測扳手旋轉至近垂直（$\phi \ge 75^\circ$），扳手長柄會被當作背景線誤抹 |
| **06 形態學閉運算**<br>`MORPH_CLOSE(45×45, iter=2)` | 縫合抹線切口與金屬反光長斷口，使碎裂單像素邊緣封閉為高面積連通域 | 1. 膨脹半徑高達 $44\text{ px}$，暫時令外輪廓巨幅虛胖<br>2. 填平寬度 $< 88\text{ px}$ 的開口端內凹 U 型槽 | 1. **閉運算內建等次數腐蝕** 自動將外凸端點縮回原尺寸<br>2. **步驟 07 PCA 正交投影** 僅取最外凸顎尖極值，凹槽內部填平不影響最遠端點投影 | 若硬幣與扳手實體間距 $< 88\text{ px}$，兩者膨脹沾黏後腐蝕無法拆開 |
| **07 輪廓篩選與 PCA**<br>`CHAIN_APPROX_NONE` + SVD | 消除平面擺放傾角影響與楔形頭部面積最小化偏斜，提取沿主軸真實像素長 | 僅計算二維投影平面像素跨度，不包含三維深度資訊 | **步驟 08 乘上當張獨立比例尺** 映射為物理毫米尺度 | 單目 2D 點雲無法感知離軸透視延展與相機光軸傾角 |

---

### 4.2 跨距離誤差權衡總結（Cross-Distance Error Trade-off Synthesis）

單目非遠心 AOI 量測的最終精度，取決於三股隨工作距離 $Z$ 反向變化的物理力量博弈：

1. **軸向高度視差（Axial Relief Parallax，$\propto +\frac{\Delta h}{Z}$）**：扳手厚度高於 50 元硬幣厚度（$\Delta h > 0$），在發散投影光束下造成必然的正向放大偏差。在 $Z = 20\text{ cm}$ 時殺傷力最大，推升全組平均相對誤差至 **`4.99%`**（長扳手 `20_01.jpg` 絕對誤差達 `+23.4 mm`）；當拉遠至 $Z = 31\text{ cm}$ 時，光束張角收斂（更趨近平行正交投影），視差顯著壓低。
2. **離軸立體端面與鏡頭徑向畸變（Off-Axis 3D Jaw Relief & Lens Distortion）**：同一支扳手在 $20\text{ cm}$ 佔據視場角（Field of View, FOV）比例最大（如 `20_01` 橫跨 $3200.4\text{ px}$），兩端深入鏡頭邊緣大視角區，不僅鏡頭畸變劇烈，視線更從斜內側看見扳手端面側壁厚度並計入輪廓長度；拉遠至 $31\text{ cm}$ 時（`31_01` 僅佔 $1959.1\text{ px}$），扳手集中於光軸中央低畸變甜蜜區（Sweet Spot），幾何線性度大幅改善。
3. **離散像素量化與比例尺敏感度（Pixel Quantization & Scale Sensitivity，$\propto \pm\frac{\delta r}{Z^{-1}} \propto \pm Z \cdot \delta r$）**：隨工作距離拉遠，單像素代表的物理長度變粗（`0.1157` $\to$ `0.1428` $\to$ `0.1806 mm/px`），且硬幣像素半徑縮小（$121\text{ px} \to 98\text{ px} \to 77.5\text{ px}$）。雖然扳手本體端點 $\pm 1\text{ px}$ 誤差僅佔 $0.18\text{ mm}$ 微不足道，但硬幣半徑 $\pm 1\text{--}3\text{ px}$ 的偵測離散跳動會在遠距離被槓桿放大（如 $31\text{ cm}$ 組個別樣本 `31_02.jpg` 因比例尺跳至 `0.1881` 而出現 `6.89%` 局部尖峰）。

**綜合結論**：在 $20 \sim 31\text{ cm}$ 區間內，由於 8MP 相機空間解析度極為充裕，**前兩項光學透視幾何誤差完全主導了平均表現**，使 $31\text{ cm}$ 獲得最佳平均相對誤差（**`3.04%`**）與最低平均絕對誤差（**`6.34 mm`**）；若繼續無限制拉遠至 $Z > 60\text{ cm}$ 使硬幣半徑跌破 $40\text{ px}$，第 3 項量化誤差才會反超並使精度重新惡化。

---

### 4.3 高階原理自我檢核（8 題深度問答）

#### Q1：為何不能直接呼叫 OpenCV 內建的 `cv2.minAreaRect(wrench_cnt)` 取長邊作為扳手總長度？
> **機制解析**：`cv2.minAreaRect` 的最佳化目標是「外接矩形面積 $L \times W$ 最小化」，依據旋轉卡尺定理，最小面積外接矩形必有一條邊與點雲凸包（Convex Hull）的某條邊完全共線。然而梅開扳手並非對稱長方形——其開口端外徑顯著大於梅花端外徑，整體凸包呈「一頭寬、一頭窄」的楔形梯形。當矩形長邊貼齊連接大頭上緣與小頭上緣的斜邊時，外接矩形面積雖然最小，但該矩形長軸實際上與扳手柄部中心軸線夾了一個偏斜角 $\Delta\phi = \arctan\left(\frac{W_{\text{open}} - W_{\text{box}}}{2L}\right)$，導致所量測的是斜向包絡跨度而非沿扳手幾何主軸的真實總長。反觀 SVD-PCA 透過全輪廓密集像素點對質心的二階慣性矩（共變異數特徵分解）定軸，能穩定鎖定細長柄部延伸主軸，並明確回傳真實接觸極值點供視覺驗證。

#### Q2：步驟 06 採用 `ksize=45, iterations=2`（單側向外膨脹高達 $44\text{ px}$），為何不會讓扳手兩端各長胖 $44\text{ px}$，導致 20 cm 量測值憑空暴增 $88 \times 0.1157 \approx 10.2\text{ mm}$？
> **機制解析**：這正是「單純膨脹（Dilation）」與「形態學閉運算（Closing = Dilation $\to$ Erosion）」的本質差異。在 `morphologyEx(MORPH_CLOSE, kernel_45, iterations=2)` 中，前兩次膨脹確實使扳手左右最外凸端點向外推移了 $+44\text{ px}$；但緊接著執行的後兩次等尺度橢圓腐蝕，會針對所有與外部背景接觸的自由外邊界向內精確削除 $-44\text{ px}$。對於外凸圓弧端點（曲率半徑大於或平滑過渡之凸集邊界），$(A \oplus B^{\oplus 2}) \ominus B^{\oplus 2}$ 在外法線方向滿足淨位移 $+44 - 44 = 0\text{ px}$；唯獨在內部已經交會連通的斷口橋樑處，因不再接觸外部背景而免於被腐蝕切開。因此大核閉運算能在「縫合 $88\text{ px}$ 內部斷口」的同時「維持外端點原始座標不變」。

#### Q3：20 cm 的空間取樣解析度最細緻（`0.1157 mm/px`），為何實測平均相對誤差（`4.99%`）反而比解析度較粗的 31 cm（`3.04%`）高出近三分之二？
> **機制解析**：高像素解析度只能壓低「隨機像素量化誤差」，卻無法消除「系統性三維透視幾何偏差」。扳手厚度（約 $6\text{--}12\text{ mm}$）顯著大於桌面上的 50 元硬幣（約 $2.2\text{ mm}$），使扳手上表面比硬幣更靠近針孔鏡頭光心（物距縮短 $\Delta h$），產生放大率 $\frac{Z}{Z - \Delta h} \approx 1 + \frac{\Delta h}{Z}$。在 $Z = 200\text{ mm}$ 近距離下，$\Delta h = 8\text{ mm}$ 單項即帶來約 $+4.2\%$ 的系統性高估，再加上近距下扳手橫跨大視場角，鏡頭視線斜向掠過兩端立體顎部外側壁與邊緣鏡頭畸變疊加，使 10 支扳手全數偏大；當拉遠至 $Z = 310\text{ mm}$ 時，光線趨近正交平行投影，$\frac{\Delta h}{Z}$ 縮減逾三分之一且扳手退回視野中央低畸變區，整體精度遂大幅提升。

#### Q4：若待測扳手在拍攝平台上順時針或逆時針旋轉 $45^\circ$ 斜放，現行管線中哪幾個環節會失效或出現風險？其數學觸發條件為何？
> **機制解析**：雖然步驟 07 的 SVD-PCA 本身具備完美的 $360^\circ$ 平面旋轉不變性，但上游兩個包含「空間／角度先驗假設」的環節可能先一步受影響：
> 1. **步驟 03 硬幣 ROI 空間假設（`roi_y_ratio=0.58`）**：若長扳手（如 $339\text{ mm}$ 的 01 號）斜放 $45^\circ$，其一端（特別是圓環狀的梅花端）會向下延伸跨越 $y = 0.58 H$ 進入下半部硬幣偵測區！一旦梅花端圓環闖入 ROI，`HoughCircles` 極可能誤抓梅花端作為 50 元硬幣，導致比例尺完全算錯。
> 2. **步驟 05 角度濾波安全邊界收窄（若進一步旋轉至 $\ge 75^\circ$）**：在 $45^\circ$ 時，$\phi = 45^\circ < 75^\circ$ 尚不會被 `remove_background_lines` 誤抹；但只要旋轉角進一步超過 $75^\circ$（進入鉛垂 $\pm 15^\circ$ 容許帶），整支扳手的長直柄部邊緣就會滿足 $\phi \ge 75^\circ$ 且長度 $> 150\text{ px}$，遭當作背景垂直黑線直接抹除。

#### Q5：為何步驟 07 的 `cv2.findContours` 若將 `cv2.CHAIN_APPROX_NONE` 改為預設常見的 `cv2.CHAIN_APPROX_SIMPLE`，即使閉運算二值圖一模一樣，PCA 算出的總長度仍會產生偏差？
> **機制解析**：PCA 求解的是「輪廓點集」而非「連續面積區域」的共變異數矩陣 $\mathbf{C} = \frac{1}{N-1}\sum (\mathbf{p}_i - \boldsymbol{\mu})(\mathbf{p}_i - \boldsymbol{\mu})^\top$，隱含假設每個離散點代表相等的邊界弧長權重。`CHAIN_APPROX_SIMPLE` 會把所有水平、垂直與 $45^\circ$ 共線像素全部刪去，只留首尾端點——這使得扳手最關鍵、最能定義主軸方向的「筆直長柄上下邊緣」瞬間從數千個點萎縮成幾個轉折點；反之，兩端彎曲且造型不對稱的開口顎部與梅花頭部因斜率處處改變，保留了高密度點群。點密度失衡會扭曲點雲質心 $\boldsymbol{\mu}$ 與二階矩張量，使特徵向量 $\mathbf{u}_1$ 偏離柄部中心軸，進而改變正交投影跨度 $t_{\max} - t_{\min}$。

#### Q6：形態學閉運算對「外凸端點」具尺寸不變性，那它對扳手「開口端（Open-End）的 U 型內凹顎槽」會產生什麼幾何改變？這是否會扭曲總長度量測？
> **機制解析**：對於開口端兩尖爪之間的 U 型內凹缺口，只要兩爪間距小於閉運算橋接直徑 $88\text{ px}$，膨脹階段兩爪向內合攏後，腐蝕階段僅能在外側封口形成向內微凹一圈半徑為 $44\text{ px}$ 的滾球包絡弧線（Rolling-Ball Envelope），**U 型深槽內部會被永久填平而無法恢復原狀**。
> - **對總長度極值的影響極小**：因為總長度定義為兩端「最外緣」沿主軸的投影距離，開口端沿主軸投影的最大值落在**兩爪最外凸尖端**，而非凹槽底部；由於滾球包絡線在兩爪尖端之間呈內凹或平齊弦線，不會超越兩爪尖端本身的主軸投影極值（除非兩爪尖端本身因 Canny 雙重陰影外擴）。
> - **潛在次要影響**：U 型凹槽被填成實心後，開口端單側外輪廓弧長減少（少了繞進凹槽內壁的折返點），對 PCA 點雲重心產生極輕微位移，但因主軸方向由長柄主導，對最終投影差 $t_{\max} - t_{\min}$ 影響低於千分之一。

#### Q7：為何在 31 cm 組中，`HoughCircles` 對硬幣半徑僅產生約 $3\text{ px}$ 的估計偏差（如 `31_02.jpg`），就會造成高達 `+15.5 mm`（`6.89%`）的扳手長度誤差？
> **機制解析**：由誤差槓桿公式 $\Delta \hat{L}_{\text{mm}} \approx -L_{\text{gt}} \frac{\Delta r}{r}$ 可知，硬幣半徑誤差是以**乘法比例（Multiplicative Gain）**放大至整支扳手全長上。在 31 cm 處，硬幣直徑 $28\text{ mm}$ 僅佔約 $155\text{ px}$（半徑 $r \approx 77.5\text{ px}$），而 02 號扳手長達 $225\text{ mm}$（約為硬幣直徑的 $8.04$ 倍、硬幣半徑的 **$16.07$ 倍**）！當硬幣邊緣受局部反光或陰影影響使檢出半徑偏小 $\Delta r = -3.1\text{ px}$（由 $77.5\text{ px}$ 縮至 $74.4\text{ px}$，使 `mm_per_px` 由 `0.1806` 跳升至 `0.1881`）時，這區區 $3.1\text{ px}$ 的半徑誤差在扳手身上會被直接放大 $16.07$ 倍，等效於扳手像素長度平白多出近 $50\text{ px}$（約 $+9.4\text{ mm}$），疊加原有約 $+6\text{ mm}$ 的視差基底後，即形成 `+15.5 mm` 的顯著誤差。這揭示了「以小尺寸參照物校正大尺寸待測物（Extrapolation from Small Fiducial）」固有的槓桿放大風險。

#### Q8：在 20 cm 拍攝最寬大扳手（如 01 號）時，柄部或頭部寬度可能超過 $88\text{ px}$，導致步驟 06 閉運算後扳手內部仍留有中空黑洞（呈現「封閉厚邊空心環」而非「完全實心白塊」）。這是否會破壞步驟 07 的面積篩選與 PCA 主軸計算？
> **機制解析**：**完全不會破壞，且這正是 `cv2.RETR_EXTERNAL` 的精妙之處**。只要扳手上下外緣各自的斷口已被 $88\text{ px}$ 閉運算完全縫合（形成一條無缺口的連續封閉外圈），即使扳手肚子中央還有黑色未填滿空洞：
> 1. `findContours(..., cv2.RETR_EXTERNAL, ...)` 只擷取**最外圈包絡邊界**，完全無視內部黑洞的內壁輪廓。
> 2. `cv2.contourArea` 與 `cv2.moments` 是對該外包絡多邊形頂點做格林線積分，計算的是**外邊界所包圍的總面積與總質心**（與內部黑洞是否為 `0` 毫無關係），因此面積依然是完整的數十萬平方像素。
> 3. SVD-PCA 僅輸入最外層輪廓點座標 `wrench_cnt`，完全不依賴內部像素填充狀態。唯有當外圈邊界本身沒縫合好（出現貫穿內外的破口，讓外部背景與內部黑洞連通）時，外輪廓才會塌陷為薄壁線條而失效。
