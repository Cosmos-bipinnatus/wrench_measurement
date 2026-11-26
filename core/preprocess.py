from pathlib import Path
import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """步驟 01：讀取原始 BGR 影像（相容 Windows 路徑）。"""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到影像檔案：{path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"影像解碼失敗：{path}")

    return image

def to_gray_and_blur(
    image: np.ndarray,
    ksize: int = 7,
    sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """步驟 02：灰階轉換與高斯模糊，回傳 (gray, blurred)。"""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"高斯核大小須為 >= 3 的奇數，目前為：{ksize}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    return gray, blurred

def detect_coin_and_calibrate(
    blurred: np.ndarray,
    coin_diameter_mm: float = 28.0,
    roi_y_ratio: float = 0.58,
    dp: float = 1.2,
    min_dist: float = 100.0,
    param1: float = 60.0,
    param2: float = 35.0,
    min_radius: int = 55,
    max_radius: int = 160,
) -> tuple[tuple[float, float, float] | None, float | None]:
    """步驟 03：於畫面下半部 ROI 偵測 50 元硬幣，回傳 ((cx, cy, r), mm_per_px)。"""
    h = blurred.shape[0]
    roi_y = int(h * roi_y_ratio)
    roi = blurred[roi_y:, :]

    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None or len(circles[0]) == 0:
        return None, None

    cx, cy, r = circles[0][0]
    cy_full = float(cy) + roi_y
    mm_per_px = coin_diameter_mm / (2.0 * float(r))
    return (float(cx), cy_full, float(r)), mm_per_px

def detect_edges(
    blurred: np.ndarray,
    low_threshold: int = 30,
    high_threshold: int = 100,
) -> np.ndarray:
    """步驟 04：執行 Canny 邊緣偵測，回傳二值化邊緣圖（0 或 255）。"""
    if low_threshold < 0 or high_threshold <= low_threshold:
        raise ValueError(f"閾值設定無效：low={low_threshold}, high={high_threshold}")

    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    return edges

def remove_background_lines(
    edges: np.ndarray,
    rho: float = 1.0,
    theta: float = np.pi / 180.0,
    threshold: int = 80,
    min_line_length: int = 150,
    max_line_gap: int = 40,
    vertical_tol_deg: float = 15.0,
    erase_thickness: int = 15,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """步驟 05：以 HoughLinesP 偵測並抹除近垂直背景線，回傳 (cleaned_edges, removed_lines)。"""
    cleaned = edges.copy()
    lines = cv2.HoughLinesP(
        edges,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    removed_lines: list[tuple[int, int, int, int]] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            angle_deg = float(np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1))))
            if angle_deg >= 90.0 - vertical_tol_deg:
                cv2.line(cleaned, (x1, y1), (x2, y2), 0, thickness=erase_thickness)
                removed_lines.append((x1, y1, x2, y2))

    return cleaned, removed_lines


