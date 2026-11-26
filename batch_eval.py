from pathlib import Path
import cv2
import pandas as pd

from core.pipeline import GROUND_TRUTH_MM, run_pipeline


def save_image(image, output_path: Path) -> None:
    """相容 Windows 路徑寫入影像。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(output_path.suffix, image)
    if not ok:
        raise ValueError(f"影像編碼失敗：{output_path}")
    buf.tofile(str(output_path))


def evaluate_dataset(
    datasets_dir: str | Path = "Datasets",
    output_dir: str | Path = "outputs",
    distances: tuple[str, ...] = ("20", "25", "31"),
) -> pd.DataFrame:
    """批次處理 20/25/31 cm 共 30 張影像，匯出 CSV 與標註結果圖。"""
    datasets_path = Path(datasets_dir)
    out_path = Path(output_dir)
    records: list[dict] = []

    for dist in distances:
        dist_dir = datasets_path / dist
        for img_file in sorted(dist_dir.glob("*.jpg")):
            wrench_id = int(img_file.stem.split("_")[-1])
            gt_mm = GROUND_TRUTH_MM.get(wrench_id)

            res = run_pipeline(img_file, ground_truth_mm=gt_mm)
            m = res["metrics"]
            save_image(res["final_image"], out_path / "images" / dist / img_file.name)

            records.append(
                {
                    "distance_cm": int(dist),
                    "wrench_id": wrench_id,
                    "filename": img_file.name,
                    "success": m["success"],
                    "ground_truth_mm": m["ground_truth_mm"],
                    "length_px": round(m["length_px"], 1) if m["length_px"] is not None else None,
                    "mm_per_px": round(m["mm_per_px"], 4) if m["mm_per_px"] is not None else None,
                    "length_mm": round(m["length_mm"], 1) if m["length_mm"] is not None else None,
                    "abs_error_mm": round(m["abs_error_mm"], 1) if m["abs_error_mm"] is not None else None,
                    "rel_error_pct": round(m["rel_error_pct"], 2) if m["rel_error_pct"] is not None else None,
                    "angle_deg": round(m["angle_deg"], 2) if m["angle_deg"] is not None else None,
                }
            )

    df = pd.DataFrame(records)
    out_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path / "results.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    df = evaluate_dataset()
    print(f"總計處理：{len(df)} 張，成功：{int(df['success'].sum())} 張\n")

    summary = (
        df[df["success"]]
        .groupby("distance_cm")
        .agg(
            count=("success", "count"),
            mean_abs_mm=("abs_error_mm", "mean"),
            max_abs_mm=("abs_error_mm", "max"),
            mean_rel_pct=("rel_error_pct", "mean"),
            max_rel_pct=("rel_error_pct", "max"),
        )
        .round(2)
    )
    print("=== 各工作距離誤差彙整 ===")
    print(summary.to_string())

    anomalies = df[(~df["success"]) | (df["rel_error_pct"] > 10.0)]
    print(f"\n=== 異常／高誤差案例 (>10% 或失敗)：{len(anomalies)} 筆 ===")
    if not anomalies.empty:
        cols = ["filename", "success", "ground_truth_mm", "length_mm", "rel_error_pct", "mm_per_px"]
        print(anomalies[cols].to_string(index=False))
