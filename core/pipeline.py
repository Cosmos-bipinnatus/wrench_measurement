from pathlib import Path
import numpy as np

from core.preprocess import (
    load_image,
    to_gray_and_blur,
    detect_coin_and_calibrate,
    detect_edges,
    remove_background_lines,
)
from core.measure import (
    close_edges,
    extract_wrench_pca,
    calculate_and_visualize,
    draw_pca_step,
)

GROUND_TRUTH_MM: dict[int, float] = {
    1: 339.0,
    2: 225.0,
    3: 128.0,
    4: 188.0,
    5: 177.0,
    6: 229.0,
    7: 165.0,
    8: 178.0,
    9: 149.0,
    10: 146.0,
}


def run_pipeline(
    image_path: str | Path,
    ground_truth_mm: float | None = None,
    return_intermediates: bool = False,
    blur_ksize: int = 7,
    canny_low: int = 30,
    canny_high: int = 100,
    close_ksize: int = 45,
    close_iterations: int = 2,
) -> dict:
    """串接流程 01–08，回傳量測指標、最終標註圖與可選的中間步驟影像。"""
    img = load_image(image_path)
    gray, blurred = to_gray_and_blur(img, ksize=blur_ksize)
    coin_circle, mm_per_px = detect_coin_and_calibrate(blurred)
    edges = detect_edges(blurred, low_threshold=canny_low, high_threshold=canny_high)
    cleaned_edges, removed_lines = remove_background_lines(edges)
    closed_edges = close_edges(
        cleaned_edges, ksize=close_ksize, iterations=close_iterations
    )
    pca_result = extract_wrench_pca(closed_edges, coin_circle=coin_circle)
    vis, metrics = calculate_and_visualize(
        img, coin_circle, mm_per_px, pca_result, ground_truth_mm=ground_truth_mm
    )

    output: dict = {
        "metrics": metrics,
        "final_image": vis,
        "coin_circle": coin_circle,
        "removed_lines_count": len(removed_lines),
    }
    if return_intermediates:
        output["intermediates"] = {
            "01_original": img,
            "02_gray": gray,
            "02_blurred": blurred,
            "04_edges": edges,
            "05_cleaned_edges": cleaned_edges,
            "06_closed_edges": closed_edges,
            "07_pca": draw_pca_step(closed_edges, pca_result),
            "08_final": vis,
        }
    return output


