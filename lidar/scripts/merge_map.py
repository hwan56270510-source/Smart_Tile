"""한 세션의 여러 지점 스캔 → 하나로 합친 2D 도면 (mm).

  python scripts/merge_map.py --session room1                          # room1 의 가장 최근 측정
  python scripts/merge_map.py --session room1_20261220_143005 --points S1,S3

지점별 최신 CSV 를 쓴다. 센서는 모든 지점에서 대략 같은 방향을 향해야 한다.
출력: rooms/<측정 폴더>/map/map.png | .dxf | .geojson, summary.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from shapely import affinity  # noqa: E402
from shapely.geometry import Point  # noqa: E402

from generate_map import load_mirror_y  # noqa: E402
from smarttile_lidar.config import load_config  # noqa: E402
from smarttile_lidar.filters import (  # noqa: E402
    angular_resolution, median_by_angle, range_filter,
)
from smarttile_lidar.freespace import build_map, parts  # noqa: E402
from smarttile_lidar.map_export import save_dxf, save_geojson, save_json  # noqa: E402
from smarttile_lidar.registration import apply_pose, register_scans  # noqa: E402
from smarttile_lidar.scan_io import read_scan_csv  # noqa: E402
from smarttile_lidar.sessions import find_session, scan_files  # noqa: E402
from smarttile_lidar.wall_detection import detect_segments, dominant_angle  # noqa: E402

TYPE_KO = {"attached": "벽에 붙은 물체", "pipe": "배관(원형)", "standing": "독립 물체"}


def latest_per_point(folder, points):
    latest = scan_files(folder)
    if points:
        missing = [p for p in points if p not in latest]
        if missing:
            raise SystemExit(f"{folder} 에 없는 지점: {', '.join(missing)}")
        latest = {p: latest[p] for p in points}
    if not latest:
        raise SystemExit(f"CSV 를 찾지 못함: {folder}")
    return dict(sorted(latest.items()))


def plot(path, scans, res, title):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(17, 8.2))
    ax = axes[0]
    for i, s in enumerate(scans):
        ax.scatter(*(s["XY"] * 1000).T, s=5, c=f"C{i}", label=s["name"])
        ax.plot(*(np.array(s["origin"]) * 1000), "^", c=f"C{i}", ms=11, mec="k")
    ax.legend(loc="center")
    ax.set_title("1. Registered scans (triangle = sensor)")
    ax = axes[1]
    for g, fc, ec in ((res["room"], "#eef2f7", "k"), (res["tileable"], "#d9f0d3", "none")):
        for p in parts(g):
            ax.fill(*(np.array(p.exterior.coords) * 1000).T, fc=fc, ec=ec, lw=2)
    for o in res["obstacles"]:
        ax.fill(*(np.array(o["polygon"].exterior.coords) * 1000).T, fc="#f4b6b6",
                ec="#c0392b", hatch="///")
        x0, y0, x1, y1 = np.array(o["polygon"].bounds) * 1000
        text = f"pipe D{2000 * o['radius']:.0f}" if o["type"] == "pipe" \
            else f"{x1 - x0:.0f} x {y1 - y0:.0f}"
        ax.annotate(text, ((x0 + x1) / 2, y1), xytext=(0, 6), textcoords="offset points",
                    ha="center", weight="bold", color="#922b21")
    ax.plot(*(np.array(res["rect"].exterior.coords) * 1000).T, "--", c="#1f77b4", lw=1)
    x0, y0, x1, y1 = np.array(res["rect"].bounds) * 1000
    ax.text((x0 + x1) / 2, y0 - 60, f"{x1 - x0:.0f} mm", ha="center", va="top", fontsize=12)
    ax.text(x0 - 60, (y0 + y1) / 2, f"{y1 - y0:.0f} mm", ha="right", va="center",
            rotation=90, fontsize=12)
    ax.set_title("2. Floor plan (dashed = average wall lines)")
    for ax in axes:
        ax.set_aspect("equal")
        ax.margins(0.1)
        ax.grid(alpha=0.3)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="multi-point scans -> merged floor plan")
    ap.add_argument("--session", required=True)
    ap.add_argument("--points", help="쉼표로 구분한 지점 (기본: 세션의 모든 지점)")
    ap.add_argument("--config", default=str(ROOT / "config" / "map.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc, wc, mc = cfg["filter"], cfg["walls"], cfg["merge"]

    # 1. 지점별 필터
    folder = find_session(args.session)
    print(f"측정 폴더: {folder}")
    files = latest_per_point(folder, args.points.split(",") if args.points else None)
    names, A, P, segs = [], [], [], []
    for name, f in files.items():
        df = range_filter(read_scan_csv(f), fc["min_range_m"], fc["max_range_m"])
        F = median_by_angle(df, load_mirror_y(f), fc["bin_deg"], fc["min_count_ratio"],
                            fc["max_iqr_m"], fc["max_iqr_ratio"])
        names.append(name)
        # y 부호 반전과 무관하게 실제 좌표에서 각도를 다시 구한다
        A.append(np.arctan2(F["y_m"], F["x_m"]).to_numpy())
        P.append(F[["x_m", "y_m"]].to_numpy())
        segs.append(detect_segments(
            P[-1], wc["ransac_threshold_m"], wc["min_points"], wc["min_length_m"],
            wc["max_gap_m"], wc["gap_factor"], angular_resolution(F["angle_rad"]),
            wc["ransac_iterations"], wc["seed"])[0])
        print(f"[1] {name}: {f.name}  {df.scan_id.nunique()}스캔 → {len(F)}점")

    # 2. 정합
    poses, stats = register_scans(P, mc["max_rot_deg"])
    for n, p, s in zip(names, poses, stats):
        bad = s["residual_median_mm"] > mc["max_residual_mm"] or s["overlap_ratio"] < 0.5
        print(f"[2] {n}: 회전 {np.degrees(p[2]):+.1f}°, 벽 어긋남 중앙값 {s['residual_median_mm']} mm, "
              f"겹침 {s['overlap_ratio']:.0%}" + ("  ← 주의: 정합이 불안정합니다" if bad else ""))

    # 3. 벽 방향을 축에 맞춤
    for p, ss in zip(poses, segs):
        for s in ss:
            s.p0, s.p1 = apply_pose(p, np.vstack([s.p0, s.p1]))
    theta0 = dominant_angle([s for ss in segs for s in ss])
    scans = [{"name": n, "angle": a, "XY": apply_pose((0, 0, -theta0), apply_pose(p, q)),
              "origin": tuple(apply_pose((0, 0, -theta0), np.array([p[:2]]))[0])}
             for n, a, p, q in zip(names, A, poses, P)]
    res = build_map(scans, mc)

    # 4. 방 좌표계: 평균 벽 사각형의 왼쪽 아래 = (0, 0)
    dx, dy = -res["rect"].bounds[0], -res["rect"].bounds[1]
    for k in ("room", "rect", "tileable"):
        res[k] = affinity.translate(res[k], dx, dy)
    for o in res["obstacles"]:
        o["polygon"] = affinity.translate(o["polygon"], dx, dy)
    for s in scans:
        s["XY"] = s["XY"] + (dx, dy)
        s["origin"] = (s["origin"][0] + dx, s["origin"][1] + dy)

    W, H = (round(v * 1000) for v in res["rect"].bounds[2:])
    mm = lambda g: affinity.scale(g, 1000, 1000, origin=(0, 0))  # noqa: E731
    obs = []
    for o in res["obstacles"]:
        x0, y0, x1, y1 = (round(v * 1000) for v in o["polygon"].bounds)
        d = {"type": o["type"], "bbox_mm": [x0, y0, x1, y1], "size_mm": [x1 - x0, y1 - y0],
             "center_mm": [round(v * 1000) for v in o["polygon"].centroid.coords[0]]}
        if o["type"] == "pipe":
            d.update(diameter_mm=round(2000 * o["radius"], 1), fit_rms_mm=round(1000 * o["rms"], 1),
                     views=o["views"], cover_deg=round(o["cover_deg"]))
        obs.append(d)
    summary = {
        "session": folder.name, "inputs": {n: str(f) for n, f in files.items()},
        "registration": {n: s for n, s in zip(names, stats)},
        "sensor_positions_mm": {s["name"]: [round(v * 1000) for v in s["origin"]] for s in scans},
        "room_average_mm": [W, H],
        "room_outline_bbox_mm": [round(v * 1000) for v in res["room"].bounds],
        "room_area_m2": round(res["room"].area, 4),
        "tileable_area_m2": round(res["tileable"].area, 4),
        "obstacles": obs,
        "rejected_clusters": [{"n_points": r["n_points"], "views": r["views"]}
                              for r in res["rejected"]],
    }

    out = folder / "map"
    out.mkdir(parents=True, exist_ok=True)
    obs_mm = [mm(o["polygon"]) for o in res["obstacles"]]
    sensor = Point(*(v * 1000 for v in scans[0]["origin"]))
    save_geojson(out / "map.geojson", mm(res["room"]), obs_mm, mm(res["tileable"]), sensor)
    save_dxf(out / "map.dxf", mm(res["room"]), obs_mm, sensor,
             np.vstack([s["XY"] for s in scans]) * 1000)
    save_json(out / "summary.json", summary)
    plot(out / "map.png", scans, res,
         f"{folder.name}: {len(scans)} scans merged, {W} x {H} mm")

    print(f"[3] 방 평균 치수 {W} x {H} mm, 면적 {summary['room_area_m2']} m², "
          f"시공 가능 {summary['tileable_area_m2']} m²")
    for d in obs:
        extra = f", 지름 {d['diameter_mm']} mm" if d["type"] == "pipe" else ""
        print(f"    {TYPE_KO[d['type']]}: 크기 {d['size_mm']} mm, 중심 {d['center_mm']} mm{extra}")
    print(f"저장: {out / 'map.png'} (+ map.dxf, map.geojson, summary.json)")


if __name__ == "__main__":
    main()
