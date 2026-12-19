"""측정값 필터링: 거리 제한 + 각도 bin 별 다중 프레임 중앙값."""

import numpy as np
import pandas as pd


def polar_to_xy(angle_rad, range_m, mirror_y):
    x = range_m * np.cos(angle_rad)
    y = range_m * np.sin(angle_rad)
    return x, (-y if mirror_y else y)


def range_filter(df, min_range_m, max_range_m):
    m = (df["range_m"] >= min_range_m) & (df["range_m"] <= max_range_m)
    return df.loc[m]


def median_by_angle(df, mirror_y, bin_deg=0.5, min_count_ratio=0.2,
                    max_iqr_m=0.02, max_iqr_ratio=0.05):
    """한 지점에서 찍은 여러 스캔을 각도 bin 으로 묶어 거리 중앙값 1개씩 남긴다.

    - 표본이 너무 적은 bin(가끔만 잡히는 잡음)은 버린다.
    - bin 안 거리 분산(IQR)이 큰 bin(모서리 경계의 혼합 픽셀)은 버린다.
    반환: angle_rad 오름차순 DataFrame [angle_rad, range_m, count, iqr_m, x_m, y_m]
    """
    a = df["angle_rad"].to_numpy(dtype=float)
    r = df["range_m"].to_numpy(dtype=float)
    nb = int(round(360.0 / bin_deg))
    idx = np.floor((a + np.pi) / (2 * np.pi) * nb).astype(int) % nb

    order = np.argsort(idx, kind="stable")
    idx_s, a_s, r_s = idx[order], a[order], r[order]
    _, start, counts = np.unique(idx_s, return_index=True, return_counts=True)

    rows = []
    for s, c in zip(start, counts):
        rr = r_s[s:s + c]
        q25, med, q75 = np.percentile(rr, [25, 50, 75])
        rows.append((float(np.median(a_s[s:s + c])), med, c, q75 - q25))
    out = pd.DataFrame(rows, columns=["angle_rad", "range_m", "count", "iqr_m"])

    min_count = max(1, int(np.ceil(min_count_ratio * np.median(out["count"]))))
    iqr_lim = np.maximum(max_iqr_m, max_iqr_ratio * out["range_m"])
    out = out[(out["count"] >= min_count) & (out["iqr_m"] <= iqr_lim)]
    out = out.sort_values("angle_rad").reset_index(drop=True)

    x, y = polar_to_xy(out["angle_rad"].to_numpy(), out["range_m"].to_numpy(), mirror_y)
    out["x_m"], out["y_m"] = x, y
    return out


def angular_resolution(angle_rad):
    """정렬된 각도 배열의 대표 간격 [rad]."""
    d = np.diff(np.sort(np.asarray(angle_rad)))
    d = d[d > 1e-6]
    return float(np.median(d)) if len(d) else np.deg2rad(1.0)
