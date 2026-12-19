"""촬영 폴더 → 위에서 똑바로 본 mm 도면, 높이 지도, 치수.

  python scripts/make_topview.py                       # 가장 최근 촬영
  python scripts/make_topview.py captures/drain_...    # 특정 촬영
  python scripts/make_topview.py --click               # 외곽 모서리 4개를 직접 찍기
  python scripts/make_topview.py virtual_DATA/mortar --out 폴더      # 가상 데이터

출력: <촬영 폴더>/topview/  topview.png(치수 표시), topview_raw.png(표시 없음),
      height.png, height_mm.npy, topview.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smarttile_vision.autocapture import _write  # noqa: E402
from smarttile_vision.camera import Replay  # noqa: E402
from smarttile_vision.topview import TopView  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX


def latest():
    d = [p for p in (ROOT / "captures").glob("*") if (p / "meta.json").exists()]
    if not d:
        raise SystemExit("촬영한 폴더가 없습니다. 먼저 python scripts/capture_d435.py")
    return max(d, key=lambda p: p.name[-15:])


def click_corners(color):
    s = min(1.0, 1280 / color.shape[1])
    pts, win = [], "click 4 corners  [Backspace] undo  [Enter] ok  [Esc] cancel"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda e, x, y, *_: pts.append((x / s, y / s))
                         if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    while True:
        im = cv2.resize(color, None, fx=s, fy=s)
        for p in pts:
            cv2.drawMarker(im, (int(p[0] * s), int(p[1] * s)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.imshow(win, im)
        k = cv2.waitKey(20) & 0xFF
        if k == 8 and pts:
            pts.pop()
        elif k == 13 and len(pts) == 4:
            break
        elif k == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("취소했습니다.")
    cv2.destroyAllWindows()
    return pts


def annotate(img, tv, r):
    im, s = img.copy(), tv.cfg["mm_per_px"]
    px = lambda p: (int(round((p[0] - tv.x[0]) / s)), int(round((tv.y[0] - p[1]) / s)))  # noqa: E731

    def text(t, p, col=(0, 0, 200)):
        (w, h), _ = cv2.getTextSize(t, FONT, 0.6, 2)
        p = (int(np.clip(p[0] - w / 2, 2, im.shape[1] - w - 2)), int(np.clip(p[1] + h / 2, h + 2, im.shape[0] - 4)))
        cv2.putText(im, t, p, FONT, 0.6, (255, 255, 255), 5)
        cv2.putText(im, t, p, FONT, 0.6, col, 2)
    c = tv.corners
    cv2.polylines(im, [np.array([px(p) for p in c], np.int32)], True, (0, 160, 0), 2)
    for i, (k, v) in enumerate(r["sides_mm"].items()):
        m = (c[i] + c[(i + 1) % 4]) / 2
        out = m - c.mean(0)
        text(f"{v:.1f}", px(m + out / np.linalg.norm(out) * 18))
    cv2.drawMarker(im, px(c[0]), (200, 0, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
    if r["pipe"]:
        q = r["pipe"]["center_mm"]
        cv2.circle(im, px(q), int(r["pipe"]["diameter_mm"] / 2 / s), (0, 0, 255), 2)
        cv2.drawMarker(im, px(q), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        text(f"({q[0]:.1f}, {q[1]:.1f})  D{r['pipe']['diameter_mm']:.1f}", (px(q)[0], px(q)[1] + 50))
    return im


def height_image(tv):
    h = tv.height
    lo, hi = np.nanpercentile(h[cv2.erode(inside(tv), np.ones((25, 25), np.uint8)) > 0], (1, 99))
    lo, hi = min(lo, hi - 5), max(hi, lo + 5)
    v = cv2.applyColorMap(np.uint8(np.clip((np.nan_to_num(h, nan=lo) - lo) / (hi - lo), 0, 1) * 255), cv2.COLORMAP_TURBO)
    v[np.isnan(h)] = 0
    bar = cv2.applyColorMap(np.linspace(255, 0, v.shape[0]).astype(np.uint8)[:, None].repeat(30, 1), cv2.COLORMAP_TURBO)
    side = np.full((v.shape[0], 90, 3), 255, np.uint8)
    for f in (0, .25, .5, .75, 1):
        cv2.putText(side, f"{hi - f * (hi - lo):+.1f}", (6, int(np.clip(f * v.shape[0] + 6, 18, v.shape[0] - 6))),
                    FONT, 0.6, (0, 0, 0), 2)
    return cv2.hconcat([v, bar, side])


def inside(tv):
    s = tv.cfg["mm_per_px"]
    m = np.zeros(tv.height.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(np.c_[(tv.corners[:, 0] - tv.x[0]) / s, (tv.y[0] - tv.corners[:, 1]) / s]).astype(np.int32), 1)
    return m


def main():
    ap = argparse.ArgumentParser(description="capture -> metric top view")
    ap.add_argument("source", nargs="?", help="촬영 폴더 또는 가상 데이터 (기본: 가장 최근 촬영)")
    ap.add_argument("--click", action="store_true", help="외곽 모서리를 직접 찍기")
    ap.add_argument("--out", help="출력 폴더 (기본: <촬영 폴더>/topview)")
    args = ap.parse_args()
    src = Path(args.source) if args.source else latest()
    if not src.is_dir() and not src.with_suffix(".json").exists():
        raise SystemExit(f"촬영 폴더를 찾지 못했습니다: {src}")
    if not src.is_dir() and not args.out:
        raise SystemExit("가상 데이터는 --out 으로 출력 폴더를 지정하세요.")
    cfg = yaml.safe_load((ROOT / "config" / "topview.yaml").read_text(encoding="utf-8"))
    det = yaml.safe_load((ROOT / "config" / "capture.yaml").read_text(encoding="utf-8"))["detect"]

    f = Replay(src).read()
    depth, pipe = f.depth_mm, None
    if src.is_dir():
        depth = np.load(src / "depth_median_mm.npy")       # 여러 프레임 중앙값이 노이즈가 적다
        pipe = json.loads((src / "meta.json").read_text(encoding="utf-8"))["measure"]["pipe"]
    try:
        tv = TopView(f.color, depth, f.K, cfg, det, click_corners(f.color) if args.click else None, pipe)
    except RuntimeError as e:
        raise SystemExit(f"오류: {e}")
    img, h = tv.build()
    r = {"source": src.name, **tv.result()}

    out = Path(args.out) if args.out else src / "topview"
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "topview_raw.png", img)
    _write(out / "topview.png", annotate(img, tv, r))
    _write(out / "height.png", height_image(tv))
    np.save(out / "height_mm.npy", h.astype(np.float32))
    (out / "topview.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")

    s = r["sides_mm"]
    print(f"촬영: {src}")
    print(f"외곽: 앞 {s['front']}  뒤 {s['back']}  왼쪽 {s['left']}  오른쪽 {s['right']} mm, 모서리 각도 {r['corner_deg']}")
    if r["pipe"]:
        print(f"배관: 중심 {r['pipe']['center_mm']} mm (앞왼쪽 모서리 기준), 안지름 {r['pipe']['diameter_mm']} mm, "
              f"높이 {r['pipe']['rim_height_mm']} mm")
    else:
        print("배관: 찾지 못함")
    for k, ko in (("left", "왼쪽"), ("right", "오른쪽"), ("front", "앞"), ("back", "뒤")):
        if k in r["slopes"]:
            q = r["slopes"][k]
            print(f"경사 {ko}: 배관 쪽 {q['pipe_side_mm']} → 가장자리 {q['edge_side_mm']} mm ({q['slope_pct']}%)")
    print(f"카메라 기울기 {r['camera_tilt_deg']}° (보정함), 외곽의 높이 차 {r['step_at_outline_mm']} mm")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
