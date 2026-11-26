import cv2
import numpy as np


def close_edges(
    cleaned_edges: np.ndarray,
    ksize: int = 45,
    iterations: int = 2,
) -> np.ndarray:
    """步驟 06：執行形態學閉運算（膨脹後腐蝕），重連斷裂的扳手輪廓。"""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"結構元素尺寸須為 >= 3 的奇數，目前為：{ksize}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx(
        cleaned_edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=iterations,
    )
    return closed

def extract_wrench_pca(
    closed_edges: np.ndarray,
    coin_circle: tuple[float, float, float] | None = None,
    min_area: float = 2000.0,
) -> dict | None:
    """步驟 07：篩選扳手輪廓並以 PCA 計算主軸總長度、角度、端點與外接框。"""
    contours, _ = cv2.findContours(
        closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    candidates: list[np.ndarray] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        if coin_circle is not None:
            cx, cy, r = coin_circle
            m = cv2.moments(cnt)
            if m["m00"] > 0:
                px, py = m["m10"] / m["m00"], m["m01"] / m["m00"]
                if np.hypot(px - cx, py - cy) < r * 1.3:
                    continue
        candidates.append(cnt)

    if not candidates:
        return None

    wrench_cnt = max(candidates, key=cv2.contourArea)
    pts = wrench_cnt.reshape(-1, 2).astype(np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean

    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    major_axis = vt[0]
    if major_axis[0] < 0:
        major_axis = -major_axis
    minor_axis = np.array([-major_axis[1], major_axis[0]])

    proj_major = centered @ major_axis
    proj_minor = centered @ minor_axis
    min_idx, max_idx = int(np.argmin(proj_major)), int(np.argmax(proj_major))
    min_maj, max_maj = float(proj_major[min_idx]), float(proj_major[max_idx])
    min_min, max_min = float(proj_minor.min()), float(proj_minor.max())

    axis_p1 = mean + min_maj * major_axis
    axis_p2 = mean + max_maj * major_axis
    box_corners = np.array(
        [
            mean + min_maj * major_axis + min_min * minor_axis,
            mean + max_maj * major_axis + min_min * minor_axis,
            mean + max_maj * major_axis + max_min * minor_axis,
            mean + min_maj * major_axis + max_min * minor_axis,
        ],
        dtype=np.float64,
    )

    return {
        "contour": wrench_cnt,
        "length_px": max_maj - min_maj,
        "width_px": max_min - min_min,
        "angle_deg": float(np.degrees(np.arctan2(major_axis[1], major_axis[0]))),
        "center": (float(mean[0]), float(mean[1])),
        "axis_endpoints": (
            (float(axis_p1[0]), float(axis_p1[1])),
            (float(axis_p2[0]), float(axis_p2[1])),
        ),
        "extreme_points": (
            (float(pts[min_idx, 0]), float(pts[min_idx, 1])),
            (float(pts[max_idx, 0]), float(pts[max_idx, 1])),
        ),
        "box_corners": box_corners,
    }

def calculate_and_visualize(
    image: np.ndarray,
    coin_circle: tuple[float, float, float] | None,
    mm_per_px: float | None,
    pca_result: dict | None,
    ground_truth_mm: float | None = None,
) -> tuple[np.ndarray, dict]:
    """步驟 08：換算實際長度、計算誤差並繪製最終量測結果圖。"""
    vis = image.copy()
    metrics: dict[str, float | bool | None] = {
        "success": False,
        "length_px": None,
        "mm_per_px": mm_per_px,
        "length_mm": None,
        "angle_deg": None,
        "ground_truth_mm": ground_truth_mm,
        "abs_error_mm": None,
        "rel_error_pct": None,
    }

    if coin_circle is not None:
        cx, cy, r = (int(round(v)) for v in coin_circle)
        cv2.circle(vis, (cx, cy), r, (0, 255, 0), 6)
        cv2.circle(vis, (cx, cy), 8, (0, 255, 0), -1)
        if mm_per_px is not None:
            cv2.putText(
                vis,
                f"Coin: 28mm ({mm_per_px:.4f} mm/px)",
                (max(cx - 220, 10), min(cy + r + 55, vis.shape[0] - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 200, 0),
                3,
            )

    if pca_result is not None:
        length_px = float(pca_result["length_px"])
        angle_deg = float(pca_result["angle_deg"])
        metrics["length_px"] = length_px
        metrics["angle_deg"] = angle_deg

        box = np.round(pca_result["box_corners"]).astype(np.int32)
        cv2.polylines(vis, [box], isClosed=True, color=(0, 0, 255), thickness=6)

        p1, p2 = pca_result["axis_endpoints"]
        pt1 = (int(round(p1[0])), int(round(p1[1])))
        pt2 = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(vis, pt1, pt2, (0, 255, 255), 5)
        cv2.circle(vis, pt1, 14, (255, 0, 0), -1)
        cv2.circle(vis, pt2, 14, (255, 0, 0), -1)

        if mm_per_px is not None:
            length_mm = length_px * mm_per_px
            metrics["length_mm"] = length_mm
            metrics["success"] = True
            if ground_truth_mm is not None and ground_truth_mm > 0:
                abs_err = abs(length_mm - ground_truth_mm)
                metrics["abs_error_mm"] = abs_err
                metrics["rel_error_pct"] = (abs_err / ground_truth_mm) * 100.0

            label = f"Wrench: {length_mm:.1f} mm (Angle: {angle_deg:.1f} deg)"
            tx = int(box[:, 0].min())
            ty = max(int(box[:, 1].min()) - 25, 50)
            cv2.putText(
                vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3
            )

    return vis, metrics

def draw_pca_step(
    closed_edges: np.ndarray,
    pca_result: dict | None,
) -> np.ndarray:
    """步驟 07 視覺化：於閉運算底圖標示篩選後之扳手輪廓、PCA 外接框、主軸與極值端點。"""
    vis = cv2.cvtColor(closed_edges, cv2.COLOR_GRAY2BGR)
    if pca_result is None:
        return vis

    cv2.drawContours(vis, [pca_result["contour"]], -1, (0, 255, 0), 4)
    box = np.round(pca_result["box_corners"]).astype(np.int32)
    cv2.polylines(vis, [box], isClosed=True, color=(0, 0, 255), thickness=6)

    p1, p2 = pca_result["axis_endpoints"]
    pt1 = (int(round(p1[0])), int(round(p1[1])))
    pt2 = (int(round(p2[0])), int(round(p2[1])))
    cv2.line(vis, pt1, pt2, (0, 255, 255), 5)
    cv2.circle(vis, pt1, 14, (255, 0, 0), -1)
    cv2.circle(vis, pt2, 14, (255, 0, 0), -1)

    for ex, ey in pca_result["extreme_points"]:
        cv2.circle(vis, (int(round(ex)), int(round(ey))), 10, (255, 0, 255), -1)

    return vis
