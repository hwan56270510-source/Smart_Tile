"""D435 로 배수구(배관) 위에서 자동 촬영.

  python scripts/capture_d435.py                    # 조건이 맞으면 자동 촬영
  python scripts/capture_d435.py --manual           # Space 로만 촬영
  python scripts/capture_d435.py --replay virtual_DATA/bare     # 카메라 없이 파일로 시험

키: Space = 바로 촬영,  R = 다시 촬영,  Esc = 종료
저장: captures/<이름>_<날짜>_<시각>/  color.png, depth.png(컬러에 정렬), depth_median_mm.npy,
      depth_raw_stack.npz(정렬 전 원본), meta.json
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smarttile_vision.autocapture import AutoCapture  # noqa: E402
from smarttile_vision.camera import D435, Replay  # noqa: E402

GREEN, RED, YELLOW, WHITE = (80, 200, 60), (60, 60, 230), (0, 200, 255), (255, 255, 255)
WIN = "Smart Tile - drain capture"


def draw(frame, st, cfg, width=1280):
    s = width / frame.color.shape[1]
    img = cv2.resize(frame.color, None, fx=s, fy=s)
    m, ck = st["measure"], st["checks"]
    pc = (int(frame.K[0, 2] * s), int(frame.K[1, 2] * s))
    ok = st["state"] in ("HOLD", "BURST", "DONE")
    col = GREEN if ok else YELLOW
    cv2.drawMarker(img, pc, col, cv2.MARKER_CROSS, 40, 2)
    if "distance_mm" in m:
        tol = cfg["auto"]["center_tol_mm"] * frame.K[0, 0] / m["distance_mm"] * s
        cv2.circle(img, pc, max(3, int(tol)), col, 2)
    p = m["pipe"]
    if p:
        c = tuple(int(v * s) for v in p["center"])
        cv2.ellipse(img, (c, tuple(v * s for v in p["axes"]), p["angle"]), GREEN, 2)
        cv2.circle(img, c, 3, GREEN, -1)
        if not ck.get("center"):
            cv2.arrowedLine(img, pc, c, RED, 3, tipLength=0.2)

    def val(k, fmt, unit=1.0):
        return fmt.format(m[k] * unit) if k in m else "-"
    pl = m["plane"]
    off = m.get("offset_mm", (0, 0))
    rows = [("pipe", f"D {val('diameter_mm', '{:.0f}')} mm"),
            ("center", f"x {off[0]:+.1f}  y {off[1]:+.1f} mm"),
            ("tilt", f"{pl['tilt_deg']:.1f} deg" if pl else "-"),
            ("distance", val("distance_mm", "{:.0f} mm")),
            ("depth", f"{pl['valid_ratio']:.0%}" if pl else "-"),
            ("still", ""), ("sharp", val("sharpness", "{:.0f}")),
            ("exposure", val("saturated", "{:.0f}% white", 100))]
    cv2.rectangle(img, (0, 0), (330, 30 + 26 * len(rows)), (30, 30, 30), -1)
    for i, (k, t) in enumerate(rows):
        v = ck.get(k)
        cv2.putText(img, f"{'OK' if v else '--'} {k:9s}{t}", (10, 28 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN if v else RED, 2)
    msg = {"SEARCH": "Move camera so the pipe is on the cross", "BURST": f"CAPTURING {st['burst']}/{cfg['auto']['burst_frames']} - hold still",
           "HOLD": f"HOLD  {st['held_s']:.1f} / {cfg['auto']['stable_s']} s",
           "DONE": f"SAVED: {st['saved'].name if st['saved'] else ''}   [R] again  [Esc] quit"}[st["state"]]
    y = img.shape[0]
    cv2.rectangle(img, (0, y - 44), (img.shape[1], y), GREEN if ok else (60, 60, 60), -1)
    cv2.putText(img, msg, (12, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    return img


def main():
    ap = argparse.ArgumentParser(description="D435 drain auto capture")
    ap.add_argument("--config", default=str(ROOT / "config" / "capture.yaml"))
    ap.add_argument("--name", default="drain", help="저장 폴더 이름 앞부분")
    ap.add_argument("--manual", action="store_true", help="자동 촬영 끄기 (Space 로만)")
    ap.add_argument("--diameter", type=float, help="배관 입구 안지름 실측값 [mm] (±20%% 만 인정)")
    ap.add_argument("--replay", help="카메라 대신 쓸 가상 데이터(경로/이름) 또는 저장한 촬영 폴더")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.diameter:
        cfg["detect"]["diameter_mm"] = [args.diameter * 0.8, args.diameter * 1.2]
    try:
        cam = Replay(args.replay) if args.replay else D435(cfg["camera"])
    except RuntimeError as e:
        raise SystemExit(f"오류: {e}")
    ac = AutoCapture(cfg, ROOT / cfg["output_dir"], args.name, auto=not args.manual)
    f = cam.read()
    print(f"카메라: {f.info['source']}  컬러 {f.color.shape[1]}x{f.color.shape[0]}  USB {f.info.get('usb', '-')}")
    if f.info.get("usb", "3").startswith("2"):
        print("주의: USB 2 로 연결되어 해상도와 속도가 낮습니다. USB 3 포트와 케이블을 쓰세요.")
    reported = None
    try:
        while True:
            f = cam.read()
            st = ac.process(f)
            if st["saved"] and st["saved"] != reported:
                reported = st["saved"]
                print(f"저장({ac.trigger}): {reported}\a")
            cv2.imshow(WIN, draw(f, st, cfg))
            k = cv2.waitKey(1) & 0xFF
            if k == 27 or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord(" "):
                ac.shoot()
            elif k in (ord("r"), ord("R")):
                ac.rearm()
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
