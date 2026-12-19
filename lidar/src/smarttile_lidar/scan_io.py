"""스캔 CSV 저장 · 읽기."""

import csv
import json
from pathlib import Path

CSV_COLUMNS = [
    "scan_id", "timestamp", "stamp_ns", "n_raw", "n_valid", "scan_freq_hz",
    "angle_rad", "angle_deg", "range_m", "x_m", "y_m",
]


class ScanCsvWriter:
    """한 스캔 세션(=한 측정 지점)을 하나의 CSV 로 저장한다.

    같은 이름의 .meta.json 에 수집 조건(포트, 설정, 지점 라벨, 통계)을 함께 남긴다.
    """

    def __init__(self, csv_path, meta):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.path.with_suffix(".meta.json")
        self.meta = dict(meta)
        self._file = self.path.open("w", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)
        self.scan_count = 0
        self.point_counts = []
        self.raw_counts = []

    def write_scan(self, scan_id, timestamp, stamp_ns, n_raw, scan_freq, points):
        """points: (angle_rad, range_m, x_m, y_m) 튜플 리스트."""
        n_valid = len(points)
        for a, r, x, y in points:
            self._writer.writerow([
                scan_id, timestamp, stamp_ns, n_raw, n_valid, f"{scan_freq:.2f}",
                f"{a:.6f}", f"{a * 57.29577951308232:.3f}", f"{r:.4f}",
                f"{x:.4f}", f"{y:.4f}",
            ])
        self._file.flush()
        self.scan_count += 1
        self.point_counts.append(n_valid)
        self.raw_counts.append(n_raw)

    def close(self, extra_meta=None):
        if self._file.closed:
            return
        self._file.close()
        pc = self.point_counts
        self.meta["stats"] = {
            "scans": self.scan_count,
            "points_total": sum(pc),
            "valid_points_per_scan_mean": round(sum(pc) / len(pc), 1) if pc else 0,
            "valid_points_per_scan_min": min(pc) if pc else 0,
            "valid_points_per_scan_max": max(pc) if pc else 0,
            "raw_points_per_scan_mean": (
                round(sum(self.raw_counts) / len(self.raw_counts), 1)
                if self.raw_counts else 0
            ),
        }
        if extra_meta:
            self.meta.update(extra_meta)
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)


def read_scan_csv(csv_path):
    """CSV 를 pandas DataFrame 으로 읽는다 (generate_map.py 에서 사용 예정)."""
    import pandas as pd

    return pd.read_csv(csv_path, encoding="utf-8-sig")
