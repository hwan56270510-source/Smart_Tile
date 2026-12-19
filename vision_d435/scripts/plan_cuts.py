"""mm 도면 → 유가 주변 조각 분할과 타일별 재단선.

  python scripts/plan_cuts.py                          # 가장 최근 촬영 (make_topview.py 먼저)
  python scripts/plan_cuts.py --drain 100 100 --drop 5     # 유가 크기, 높이 차 실측값
  python scripts/plan_cuts.py captures/drain_... --grout 3

출력: <촬영 폴더>/cut/  cut_plan.png(배치), tiles.png(타일별 재단선), cut_plan.json,
      paths/T1.json ... (XY 플로터용, approved=false)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from make_topview import latest  # noqa: E402
from smarttile_vision.autocapture import _write  # noqa: E402
from smarttile_vision.camera import imread  # noqa: E402
from smarttile_vision.cutplan import FACES, CutPlan  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = ((170, 220, 170), (170, 200, 250), (230, 200, 160), (200, 180, 235))     # 앞, 오른쪽, 뒤, 왼쪽 (BGR)
FACE_KO = dict(zip(FACES, ("앞", "오른쪽", "뒤", "왼쪽")))


def measure_drop(tv_dir, r, drain, width=10):
    """유가 프레임 바로 바깥 띠의 높이 중앙값 (외곽 기준면 = 0)."""
    h = np.load(tv_dir / "height_mm.npy")
    s, (x0, y0) = r["mm_per_px"], r["image_origin_mm"]
    Y, X = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    X, Y = X * s + x0, y0 - Y * s
    a, b = drain.min(0), drain.max(0)
    d = np.maximum(np.maximum(a[0] - X, X - b[0]), np.maximum(a[1] - Y, Y - b[1]))
    v = h[(d > 2) & (d < 2 + width)]
    v = v[np.isfinite(v)]
    if len(v) < 100:
        raise SystemExit("유가 주변 깊이가 부족합니다. --drop 으로 높이 차를 직접 넣으세요.")
    return max(0.0, -float(np.median(v)))


def label(im, t, p, scale=0.6, col=(0, 0, 0)):
    (w, h), _ = cv2.getTextSize(t, FONT, scale, 2)
    p = (int(p[0] - w / 2), int(p[1] + h / 2))
    cv2.putText(im, t, p, FONT, scale, (255, 255, 255), 5)
    cv2.putText(im, t, p, FONT, scale, col, 2)


def draw_plan(cp, r, raw):
    s, (x0, y0) = r["mm_per_px"], r["image_origin_mm"]
    px = lambda c: np.round((np.asarray(c) - (x0, y0)) * (1 / s, -1 / s)).astype(np.int32)  # noqa: E731
    im = raw.copy()
    for p in cp.pieces:
        cv2.fillPoly(im, [px(p["flat"].exterior.coords)], COLORS[p["face"]])
    im = cv2.addWeighted(im, 0.65, raw, 0.35, 0)
    for p in cp.pieces:
        cv2.polylines(im, [px(p["flat"].exterior.coords)], True, (60, 60, 60), 2)
    cv2.polylines(im, [px(cp.outline)], True, (0, 160, 0), 2)
    cv2.polylines(im, [px(cp.drain)], True, (0, 0, 220), 2)
    for p in cp.pieces:
        c = p["flat"].representative_point()
        label(im, f"{p['id']}/{p['tile']}", px((c.x, c.y)))
    return im


def draw_tiles(cp):
    (W, H), k, m = cp.cfg["tile"], 1.6, 45
    sheets = []
    for t in cp.tiles:
        im = np.full((int(H * k) + 2 * m, int(W * k) + 2 * m, 3), 255, np.uint8)
        px = lambda c: np.round(np.asarray(c) * (k, -k) + (m, m + H * k)).astype(np.int32)  # noqa: E731
        cv2.fillPoly(im, [px([(0, 0), (W, 0), (W, H), (0, H)])], (235, 235, 235))
        for p in cp.pieces:
            if p["tile"] == t["id"]:
                cv2.fillPoly(im, [px(p["placed"].exterior.coords)], COLORS[p["face"]])
        cv2.polylines(im, [px([(0, 0), (W, 0), (W, H), (0, H)])], True, (90, 90, 90), 2)
        for path in t["paths"]:
            cv2.polylines(im, [px(path)], False, (0, 0, 220), 2)
            for q in path:
                cv2.circle(im, px(q).tolist(), 4, (0, 0, 220), -1)
        for p in cp.pieces:
            if p["tile"] == t["id"]:
                c = p["placed"].representative_point()
                label(im, f"{p['id']} {FACES[p['face']]}", px((c.x, c.y)))
        cv2.putText(im, f"{t['id']}  {W}x{H} mm   red = cut", (m, 30), FONT, 0.7, (0, 0, 0), 2)
        cv2.circle(im, px((0, 0)).tolist(), 7, (200, 0, 0), -1)
        cv2.putText(im, "(0,0)", (m - 10, im.shape[0] - 14), FONT, 0.6, (200, 0, 0), 2)
        sheets.append(im)
    if len(sheets) % 2:
        sheets.append(np.full_like(sheets[0], 255))
    rows = [cv2.hconcat(sheets[i:i + 2]) for i in range(0, len(sheets), 2)]
    return cv2.vconcat(rows[::-1])            # 뒤쪽 타일이 위로


def main():
    ap = argparse.ArgumentParser(description="top view -> drain pieces and cut lines")
    ap.add_argument("source", nargs="?", help="촬영 폴더 (기본: 가장 최근 촬영)")
    ap.add_argument("--drain", nargs=2, type=float, metavar=("가로", "세로"), help="유가 프레임 크기 [mm]")
    ap.add_argument("--drop", type=float, help="외곽보다 유가가 낮은 높이 실측값 [mm]")
    ap.add_argument("--grout", type=float, help="줄눈 폭 [mm]")
    args = ap.parse_args()
    src = Path(args.source) if args.source else latest()
    tvd = src / "topview"
    if not (tvd / "topview.json").exists():
        raise SystemExit(f"도면이 없습니다: {tvd}\n먼저 python scripts/make_topview.py {args.source or ''}")
    cfg = yaml.safe_load((ROOT / "config" / "cutplan.yaml").read_text(encoding="utf-8"))
    if args.drain:
        cfg["drain"]["size"] = args.drain
    if args.grout is not None:
        cfg["grout"] = args.grout
    r = json.loads((tvd / "topview.json").read_text(encoding="utf-8"))
    if not r["pipe"]:
        raise SystemExit("도면에 배관이 없어 유가 위치를 정할 수 없습니다.")

    drop = args.drop if args.drop is not None else cfg["drain"]["drop"]
    src_drop = "manual"
    if drop == "auto":
        half = np.array(cfg["drain"]["size"]) / 2
        c = np.array(r["pipe"]["center_mm"]) + cfg["drain"]["offset"]
        drop, src_drop = measure_drop(tvd, r, np.array([c - half, c + half])), "depth"
    try:
        cp = CutPlan(r["outline_mm"], r["pipe"]["center_mm"], drop, cfg)
    except ValueError as e:
        raise SystemExit(f"오류: {e}")
    chk = cp.check()

    out = src / "cut"
    (out / "paths").mkdir(parents=True, exist_ok=True)
    for old in (out / "paths").glob("T*.json"):
        old.unlink()                          # 이전 계산의 타일 경로가 섞이지 않게
    _write(out / "cut_plan.png", draw_plan(cp, r, imread(tvd / "topview_raw.png")))
    _write(out / "tiles.png", draw_tiles(cp))
    for t in cp.tiles:
        (out / "paths" / f"{t['id']}.json").write_text(json.dumps(
            {"job": src.name, "rev": 1, "tile": t["id"], "unit": "mm", "size": cfg["tile"],
             "origin": "lower_left", "drawing_xy": t["origin_mm"], "rotation_deg": 0, "tool": "pen",
             "approved": False, "paths": t["paths"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    ring = lambda g: np.round(g.exterior.coords[:-1], 1).tolist()  # noqa: E731
    (out / "cut_plan.json").write_text(json.dumps(
        {"source": src.name, "config": cfg, "drop_mm": round(drop, 1), "drop_source": src_drop,
         "drain_mm": cp.drain.round(1).tolist(), "faces": cp.face_info(), "check": chk, "warnings": cp.warnings,
         "pieces": [{"id": p["id"], "tile": p["tile"], "face": FACES[p["face"]], "width_mm": round(p["width"], 1),
                     "plan_mm": ring(p["flat"]), "tile_mm": ring(p["placed"])} for p in cp.pieces]},
        ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"촬영: {src.name},  유가 {cfg['drain']['size'][0]:g}x{cfg['drain']['size'][1]:g}, 줄눈 {cfg['grout']:g} mm, "
          f"유가 높이 -{drop:.1f} mm ({'실측 입력' if src_drop == 'manual' else '깊이로 측정'})")
    for k, v in cp.face_info().items():
        print(f"  {FACE_KO[k]} 면: 위에서 본 길이 {v['run_mm']} → 실제 {v['true_length_mm']} mm (경사 {v['slope_pct']}%)")
    print(f"조각 {chk['pieces']}개, 타일 {chk['tiles']}장")
    print(f"검산: 겹침 {chk['overlap_mm2']} mm², 꺾이는 선 길이 차이 {chk['hip_length_mismatch_mm']} mm, "
          f"타일 안에 모두 들어감 {'예' if chk['all_inside_tiles'] else '아니요'}")
    for w in cp.warnings:
        print("주의:", w)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
