from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.pipeline import GROUND_TRUTH_MM, run_pipeline

st.set_page_config(page_title="扳手總長度視覺量測系統", layout="wide")


def _to_display(img: np.ndarray, max_w: int = 1200) -> np.ndarray:
    """轉為 RGB（若為彩圖）並縮放以加速網頁渲染。"""
    h, w = img.shape[:2]
    if w > max_w:
        scale = max_w / w
        img = cv2.resize(img, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _draw_coin_step(
    blurred: np.ndarray,
    coin_circle: tuple[float, float, float] | None,
    mm_per_px: float | None,
    roi_y_ratio: float = 0.58,
) -> np.ndarray:
    """步驟 03 視覺化：標示下半部 ROI 邊界、硬幣圓、直徑線與比例尺（純顯示用）。"""
    vis = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
    h, w = vis.shape[:2]
    roi_y = int(h * roi_y_ratio)
    cv2.line(vis, (0, roi_y), (w - 1, roi_y), (255, 200, 0), 6)

    if coin_circle is None:
        cv2.putText(vis, "Coin Detection: FAIL", (30, min(roi_y + 80, h - 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
        return vis

    cx, cy, r = coin_circle
    icx, icy, ir = int(round(cx)), int(round(cy)), int(round(r))
    cv2.circle(vis, (icx, icy), ir, (0, 255, 0), 8)
    cv2.circle(vis, (icx, icy), 10, (0, 255, 0), -1)
    cv2.line(vis, (icx - ir, icy), (icx + ir, icy), (0, 255, 255), 5)
    label = f"2r = {2.0 * r:.1f} px | {mm_per_px:.4f} mm/px" if mm_per_px is not None else f"2r = {2.0 * r:.1f} px"
    tx, ty = max(min(icx - 420, w - 900), 20), min(icy + ir + 75, h - 25)
    cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
    cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
    return vis


@st.cache_data(show_spinner=False, max_entries=3)
def _cached_run(
    image_path: str,
    gt_mm: float,
    blur_ksize: int,
    canny_low: int,
    canny_high: int,
    close_ksize: int,
    close_iterations: int,
) -> dict:
    return run_pipeline(
        image_path=image_path,
        ground_truth_mm=gt_mm,
        return_intermediates=True,
        blur_ksize=blur_ksize,
        canny_low=canny_low,
        canny_high=canny_high,
        close_ksize=close_ksize,
        close_iterations=close_iterations,
    )


st.title("主題三：扳手總長度自動量測（AOI 視覺量測）")

# 側邊欄：樣本與參數控制
with st.sidebar:
    st.header("樣本選擇")
    dist = st.selectbox("工作距離 (cm)", ["20", "25", "31"], index=2)
    wrench_id = st.selectbox("扳手編號", list(range(1, 11)), index=6, format_func=lambda x: f"{x:02d} ({GROUND_TRUTH_MM[x]:.0f} mm)")

    st.divider()
    st.header("演算法參數（即時調參）")
    blur_ksize = st.slider("高斯模糊核 (blur_ksize)", 3, 15, 7, step=2)
    canny_low = st.slider("Canny 低閾值", 10, 100, 30, step=5)
    canny_high = st.slider("Canny 高閾值", 50, 250, 100, step=10)
    close_ksize = st.slider("形態學閉運算核 (close_ksize)", 11, 61, 45, step=2)
    close_iterations = st.slider("閉運算迭代次數", 1, 4, 2, step=1)

tab1, tab2 = st.tabs(["單張量測與 8 步流程拆解", "全資料集批次結果（30 張）"])

with tab1:
    img_path = Path("Datasets") / dist / f"{dist}_{wrench_id:02d}.jpg"
    gt_mm = GROUND_TRUTH_MM[wrench_id]

    if not img_path.is_file():
        st.error(f"找不到影像：{img_path}")
    else:
        res = _cached_run(
            str(img_path),
            gt_mm,
            blur_ksize,
            canny_low,
            canny_high,
            close_ksize,
            close_iterations,
        )
        m = res["metrics"]

        # 量化指標卡（上方橫幅區）
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("基準長度", f"{gt_mm:.1f} mm")
            c2.metric("換算長度", f"{m['length_mm']:.1f} mm" if m["length_mm"] else "失敗")
            c3.metric("換算比例", f"{m['mm_per_px']:.4f} mm/px" if m["mm_per_px"] else "失敗")
            c4.metric("絕對誤差", f"{m['abs_error_mm']:.1f} mm" if m["abs_error_mm"] is not None else "-")
            c5.metric("相對誤差", f"{m['rel_error_pct']:.2f}%" if m["rel_error_pct"] is not None else "-")

            st.caption(
                f"檔案：`{img_path.name}` ｜ 像素總長度：`{m['length_px']:.1f} px` ｜ "
                f"主軸傾角：`{m['angle_deg']:.2f}°` ｜ 抹除背景垂直線段：`{res['removed_lines_count']} 條`"
                if m["length_px"] is not None
                else f"檔案：`{img_path.name}` ｜ 偵測失敗"
            )

        # 8 步流程圖（2 列 × 4 欄）
        inter = res["intermediates"]
        step_items = [
            ("01｜原始輸入影像", inter["01_original"]),
            ("02｜灰階與高斯模糊", inter["02_blurred"]),
            ("03｜圓形霍夫硬幣偵測", _draw_coin_step(inter["02_blurred"], res["coin_circle"], m["mm_per_px"])),
            ("04｜Canny 邊緣偵測", inter["04_edges"]),
            ("05｜HoughLinesP 去背景黑線", inter["05_cleaned_edges"]),
            ("06｜形態學閉運算重連", inter["06_closed_edges"]),
            ("07｜輪廓篩選與 PCA 主軸", inter["07_pca"]),
            ("08｜最終量測結果", inter["08_final"]),
        ]
        for row_start in range(0, len(step_items), 4):
            cols = st.columns(4)
            for col, (title, step_img) in zip(cols, step_items[row_start : row_start + 4]):
                with col:
                    with st.container(border=True):
                        st.image(_to_display(step_img, max_w=800), caption=title, width="stretch")

with tab2:
    csv_path = Path("outputs/results.csv")
    if not csv_path.is_file():
        st.warning("尚未產生批次結果，請先於終端機執行：`uv run python batch_eval.py`")
    else:
        df = pd.read_csv(csv_path)
        st.subheader("各工作距離誤差彙整")
        summary = (
            df[df["success"]]
            .groupby("distance_cm", as_index=False)
            .agg(
                筆數=("success", "count"),
                平均比例_mm_per_px=("mm_per_px", "mean"),
                平均絕對誤差_mm=("abs_error_mm", "mean"),
                最大絕對誤差_mm=("abs_error_mm", "max"),
                平均相對誤差_pct=("rel_error_pct", "mean"),
                最大相對誤差_pct=("rel_error_pct", "max"),
            )
            .round(4)
        )
        st.dataframe(summary, hide_index=True)

        st.subheader("30 支扳手逐筆量測明細")
        dist_filter = st.multiselect("篩選工作距離 (cm)", [20, 25, 31], default=[20, 25, 31])
        st.dataframe(df[df["distance_cm"].isin(dist_filter)], hide_index=True)
