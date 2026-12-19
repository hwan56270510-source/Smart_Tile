"""스캔 CSV → 2D 평면도 (mm).

파이프라인:
  1. 거리 필터 + 각도 bin 별 다중 프레임 중앙값
  2. 순차 RANSAC 벽 선분 검출
  3. 주 방향(Manhattan) 스냅 → 외곽/내부 분류 → 동일 직선 병합
  4. 외곽 벽 연장 · 교차 → polygonize → 센서를 포함하는 면 = 방
  5. 방 안쪽 잔여 점 + 내부 선분 → DBSCAN → 장애물 폴리곤
  6. 시공 가능 영역 = 방 − 장애물, 방 좌표계(주 방향 = X축, 최소 꼭짓점 = 원점)로 변환
  7. PNG / GeoJSON / DXF / 요약 JSON / 처리 점군 CSV 저장

예)
  python scripts/generate_map.py --session room1 --point S1     # 해당 지점 최신 CSV
  python scripts/generate_map.py rooms/room1_20261220_143005/raw/S1_20261220_143010.csv --show
출력: 그 측정 폴더의 map/single_<파일명>_map.png 등
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shapely.geometry import Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from smarttile_lidar import PROJECT_ROOT  # noqa: E402
from smarttile_lidar.clustering import (  # noqa: E402
    adaptive_eps, cluster_points, obstacle_candidates,
)
from smarttile_lidar.config import load_config  # noqa: E402
from smarttile_lidar.filters import (  # noqa: E402
    angular_resolution, median_by_angle, range_filter,
)
from smarttile_lidar.map_export import save_dxf, save_geojson, save_json  # noqa: E402
from smarttile_lidar.polygonize import (  # noqa: E402
    edge_lengths, obstacle_polygons, room_frame_transform, room_polygon, scale_to_mm,
)
from smarttile_lidar.scan_io import read_scan_csv  # noqa: E402
from smarttile_lidar.sessions import ROOMS_DIR, find_session, scan_files  # noqa: E402
from smarttile_lidar.visualize import plot_pipeline  # noqa: E402
from smarttile_lidar.wall_detection import (  # noqa: E402
    classify_boundary, detect_segments, dominant_angle, merge_collinear, snap_to_axes,
)


def parse_args():
    ap = argparse.ArgumentParser(description="scan CSV -> 2D floor plan")
    ap.add_argument("csv", nargs="?", help="입력 CSV (생략 시 --session/--point 의 최신 파일)")
    ap.add_argument("--session")
    ap.add_argument("--point", default="")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config" / "map.yaml"))
    ap.add_argument("--show", action="store_true", help="결과 그래프 창 띄우기")
    return ap.parse_args()


def find_csv(args):
    if args.csv:
        return Path(args.csv).resolve()
    if not args.session:
        raise SystemExit("CSV 경로 또는 --session 을 지정하세요.")
    folder = find_session(args.session)
    files = scan_files(folder)
    if args.point:
        files = {k: f for k, f in files.items() if k == args.point}
    if not files:
        raise SystemExit(f"CSV 를 찾지 못함: {folder / 'raw'} {args.point}")
    return max(files.values(), key=lambda f: f.stem[-15:])


def load_mirror_y(csv_path):
    meta = csv_path.with_suffix(".meta.json")
    if meta.exists():
        cfg = json.loads(meta.read_text(encoding="utf-8")).get("config", {})
        if "coordinates" in cfg:
            return bool(cfg["coordinates"]["mirror_y"])
    return bool(load_config()["coordinates"]["mirror_y"])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    fc, wc, oc = cfg["filter"], cfg["walls"], cfg["obstacles"]

    csv_path = find_csv(args)
    # 측정 폴더 밖의 CSV 는 rooms/<상위 폴더 이름>/ 에 저장
    folder = csv_path.parent.parent if csv_path.parent.name == "raw" \
        else ROOMS_DIR / csv_path.parent.name
    name = f"single_{csv_path.stem}"
    mirror_y = load_mirror_y(csv_path)
    print(f"입력: {csv_path}  (mirror_y={mirror_y})")

    # 1. 필터
    df = read_scan_csv(csv_path)
    dfr = range_filter(df, fc["min_range_m"], fc["max_range_m"])
    F = median_by_angle(dfr, mirror_y, fc["bin_deg"], fc["min_count_ratio"],
                        fc["max_iqr_m"], fc["max_iqr_ratio"])
    P = F[["x_m", "y_m"]].to_numpy()
    res = angular_resolution(F["angle_rad"])
    print(f"[1] 원본 {len(df)}점 / {df.scan_id.nunique()}스캔 → 중앙값 {len(P)}점 "
          f"(각도 간격 {np.degrees(res):.2f}°)")

    # 2-3. 벽
    segs, unassigned = detect_segments(
        P, wc["ransac_threshold_m"], wc["min_points"], wc["min_length_m"],
        wc["max_gap_m"], wc["gap_factor"], res, wc["ransac_iterations"], wc["seed"])
    if not segs:
        raise SystemExit("벽 선분을 찾지 못했습니다. 파라미터(walls.*)를 확인하세요.")
    theta0 = dominant_angle(segs)
    if wc["manhattan"]:
        segs = snap_to_axes(P, segs, theta0, wc["snap_tol_deg"])
    hull, btol = classify_boundary(P, segs, wc["boundary_tol_m"], wc["boundary_tol_ratio"])
    segs = merge_collinear(P, segs, wc["merge_angle_tol_deg"], wc["merge_offset_tol_m"])
    walls = [s for s in segs if s.kind == "wall"]
    interior = [s for s in segs if s.kind == "interior"]
    print(f"[2] RANSAC 선분 → 병합 후 외곽 벽 {len(walls)}개, 내부 선분 {len(interior)}개, "
          f"주 방향 {np.degrees(theta0):.1f}°")

    # 4. 방 폴리곤
    room, method = room_polygon(walls)
    if room is None:
        raise SystemExit("외곽 벽이 3개 미만이라 방 폴리곤을 만들 수 없습니다.")
    print(f"[3] 방 폴리곤 ({method}): 면적 {room.area:.4f} m², 꼭짓점 {len(room.exterior.coords) - 1}개")

    # 5. 장애물
    cand_idx = np.concatenate([unassigned] + [s.idx for s in interior]).astype(int)
    cand = obstacle_candidates(P, cand_idx, room, oc["wall_margin_m"])
    Pc = P[cand] if len(cand) else np.empty((0, 2))
    eps = adaptive_eps(Pc, oc["eps_m"], oc["eps_factor"], res)
    labels = cluster_points(Pc, eps, oc["min_samples"])
    obstacles = obstacle_polygons(Pc, labels, room, oc["buffer_m"], oc["min_area_m2"])
    tileable = room.difference(unary_union([o["polygon"] for o in obstacles])) \
        if obstacles else room
    print(f"[4] 장애물 후보 {len(Pc)}점 → DBSCAN(eps={eps * 1000:.0f}mm) 장애물 {len(obstacles)}개")

    # 6. 방 좌표계 (mm)
    tf, tfp = room_frame_transform(room, theta0)
    room_mm = scale_to_mm(tf(room))
    obstacles_mm = [scale_to_mm(tf(o["polygon"])) for o in obstacles]
    tileable_mm = scale_to_mm(tf(tileable))
    sensor_mm = scale_to_mm(tf(Point(0, 0)))
    from shapely.geometry import MultiPoint
    pts_mm = np.asarray([(g.x, g.y) for g in scale_to_mm(tf(MultiPoint([tuple(p) for p in P]))).geoms])

    minx, miny, maxx, maxy = room_mm.bounds
    edges = [round(e) for e in edge_lengths(room_mm)]
    summary = {
        "input_csv": str(csv_path),
        "mirror_y": mirror_y,
        "scans": int(df.scan_id.nunique()),
        "points_raw": int(len(df)),
        "points_filtered": int(len(P)),
        "angular_resolution_deg": round(float(np.degrees(res)), 3),
        "dominant_angle_deg": round(float(np.degrees(theta0)), 2),
        "room_method": method,
        "room_area_m2": round(room.area, 4),
        "room_bbox_mm": [round(maxx - minx), round(maxy - miny)],
        "room_edges_mm": edges,
        "tileable_area_m2": round(tileable.area, 4),
        "sensor_position_mm": [round(sensor_mm.x), round(sensor_mm.y)],
        "room_frame_transform": tfp,
        "segments": [s.to_dict() for s in segs],
        "obstacles": [{
            "n_points": o["n_points"],
            "area_m2": round(o["polygon"].area, 5),
            "bbox_mm": [round(v) for v in om.bounds],
            "centroid_mm": [round(om.centroid.x), round(om.centroid.y)],
        } for o, om in zip(obstacles, obstacles_mm)],
    }

    # 7. 저장
    out_dir = folder / "map"
    out_dir.mkdir(parents=True, exist_ok=True)

    kind = np.full(len(P), "unassigned", dtype=object)
    for s in segs:
        kind[s.idx] = s.kind
    Fo = F.copy()
    Fo["kind"] = kind
    Fo["x_room_mm"], Fo["y_room_mm"] = pts_mm[:, 0].round(1), pts_mm[:, 1].round(1)
    Fo.to_csv(out_dir / f"{name}_filtered.csv", index=False, encoding="utf-8-sig")

    png = out_dir / f"{name}_map.png"
    plot_pipeline(png, df[["x_m", "y_m"]].to_numpy(), P, segs, hull, room, obstacles,
                  Pc, labels, room_mm, obstacles_mm, tileable_mm, sensor_mm,
                  f"{folder.name} {csv_path.stem} | room {summary['room_bbox_mm'][0]} x {summary['room_bbox_mm'][1]} mm, "
                  f"area {room.area:.3f} m2, obstacles {len(obstacles)}", show=args.show)
    save_geojson(out_dir / f"{name}_map.geojson", room_mm, obstacles_mm, tileable_mm, sensor_mm,
                 {"source": str(csv_path)})
    save_dxf(out_dir / f"{name}_map.dxf", room_mm, obstacles_mm, sensor_mm, pts_mm)
    save_json(out_dir / f"{name}_summary.json", summary)

    print(f"[5] 방 크기(bbox) {summary['room_bbox_mm'][0]} x {summary['room_bbox_mm'][1]} mm, "
          f"변 길이 {edges} mm")
    print(f"    시공 가능 면적 {tileable.area:.4f} m², 센서 위치 {summary['sensor_position_mm']} mm")
    print(f"저장: {out_dir / (name + '_map.png')}")
    print(f"      {name}_map.dxf / _map.geojson / _summary.json / _filtered.csv")


if __name__ == "__main__":
    main()
