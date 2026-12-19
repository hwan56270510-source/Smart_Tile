"""자동 촬영 판단과 저장. 화면과 분리되어 있어 나중에 UI 에서 그대로 쓴다.

  ac = AutoCapture(cfg, out_dir)
  status = ac.process(frame)        # 프레임마다 호출
  status["state"]: SEARCH → HOLD → BURST → DONE,  status["saved"]: 저장 폴더
"""

import json
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detect import find_pipe, floor_plane


def _write(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise RuntimeError(f"저장 실패: {path}")
    buf.tofile(str(path))


class AutoCapture:
    def __init__(self, cfg, out_dir, name="drain", auto=True):
        self.cfg, self.out_dir, self.name, self.auto = cfg, Path(out_dir), name, auto
        self.sharp_hist = deque(maxlen=30)
        self.rearm()

    def rearm(self):
        self.state, self.t_good, self.burst = "SEARCH", None, []
        self.prev_center, self.prev_stamp, self.t_last = None, 0.0, 0.0
        self.trigger, self.saved = None, None

    def shoot(self):
        """수동 촬영: 조건과 상관없이 다음 프레임부터 모은다."""
        if self.state in ("SEARCH", "HOLD"):
            self.state, self.trigger, self.burst = "BURST", "manual", []

    def measure(self, f):
        a = self.cfg["auto"]
        m = {"pipe": find_pipe(f.color, f.depth_mm, f.K, self.cfg["detect"]), "plane": None}
        checks = {"pipe": m["pipe"] is not None}
        if not checks["pipe"]:
            self.prev_center = None
            return m, checks
        p = m["pipe"]
        m["plane"] = pl = floor_plane(f.depth_mm, f.K, p["center"], p["diameter_px"] / 2,
                                      a["floor_radius_mm"])
        checks["depth"] = pl is not None and pl["valid_ratio"] >= a["min_depth_valid"]
        if pl is None:
            self.prev_center = None
            return m, checks
        z, fx = pl["distance_mm"], f.K[0, 0]
        off = (np.array(p["center"]) - f.K[:2, 2]) * z / fx
        m.update(offset_mm=off.tolist(), offset_dist_mm=float(np.hypot(*off)),
                 distance_mm=z, diameter_mm=p["diameter_px"] * z / fx)
        c = np.array(p["center"])
        dt = (f.stamp_ms - self.prev_stamp) / 1000
        speed = np.inf if self.prev_center is None or dt <= 0 \
            else float(np.hypot(*(c - self.prev_center)) * z / fx / dt)
        self.prev_center, self.prev_stamp = c, f.stamp_ms

        R = int(a["floor_radius_mm"] * fx / z)
        x, y = (int(v) for v in p["center"])
        g = cv2.cvtColor(f.color[max(0, y - R):y + R, max(0, x - R):x + R], cv2.COLOR_BGR2GRAY)
        r2 = int(p["diameter_px"])                  # 선명도는 배관 테두리 주변에서 잰다
        gp = cv2.cvtColor(f.color[max(0, y - r2):y + r2, max(0, x - r2):x + r2], cv2.COLOR_BGR2GRAY)
        gp = cv2.GaussianBlur(gp, (3, 3), 0)        # 센서 노이즈를 선명함으로 세지 않도록
        m["sharpness"] = float(cv2.Laplacian(gp, cv2.CV_64F).var())
        m["saturated"] = float((g >= 250).mean())
        self.sharp_hist.append(m["sharpness"])
        checks.update(
            distance=a["distance_mm"][0] <= z <= a["distance_mm"][1],
            tilt=pl["tilt_deg"] <= a["tilt_tol_deg"],
            center=m["offset_dist_mm"] <= a["center_tol_mm"],
            still=speed <= a["motion_tol_mm_s"],
            sharp=m["sharpness"] >= a["min_sharpness"] * np.percentile(self.sharp_hist, 75),
            exposure=m["saturated"] <= a["max_saturated"])
        return m, checks

    def process(self, frame):
        a = self.cfg["auto"]
        m, checks = self.measure(frame)
        good = len(checks) > 2 and all(checks.values())
        if good:
            self.t_last = frame.stamp_ms
        lost = not good and (frame.stamp_ms - self.t_last) / 1000 > a["grace_s"]
        if self.state in ("SEARCH", "HOLD"):
            if lost:
                self.t_good = None
            elif good and self.t_good is None:
                self.t_good = frame.stamp_ms
            self.state = "SEARCH" if self.t_good is None else "HOLD"
            if self.auto and good and self._held(frame) >= a["stable_s"]:
                self.state, self.trigger, self.burst = "BURST", "auto", []
        elif self.state == "BURST":
            if self.trigger == "auto" and lost:
                self.state, self.t_good, self.burst = "SEARCH", None, []     # 오래 벗어나면 다시
            elif self.trigger == "manual" or good:
                self.burst.append((frame, m, checks))
                if len(self.burst) >= a["burst_frames"]:
                    self.saved = self._save()
                    self.state, self.burst = "DONE", []
        return {"state": self.state, "checks": checks, "measure": m, "held_s": self._held(frame),
                "burst": len(self.burst), "saved": self.saved}

    def _held(self, frame):
        return 0.0 if self.t_good is None else (frame.stamp_ms - self.t_good) / 1000

    def _save(self):
        frame, m, checks = max(self.burst, key=lambda b: b[1].get("sharpness", 0))
        now = datetime.now()
        out = self.out_dir / f"{self.name}_{now:%Y%m%d_%H%M%S}"
        out.mkdir(parents=True)
        unit = frame.info.get("depth_unit_mm", 1.0)
        stack = np.stack([b[0].depth_mm for b in self.burst])
        stack[stack <= 0] = np.nan
        valid = np.isfinite(stack).sum(0)
        # 절반 넘는 프레임에서 잡힌 픽셀만 중앙값을 쓴다
        med = np.zeros(stack.shape[1:], np.float32)
        use = valid * 2 > len(stack)
        med[use] = np.nanmedian(stack[:, use], axis=0)
        _write(out / "color.png", frame.color)
        _write(out / "depth.png", np.round(frame.depth_mm / unit).astype(np.uint16))
        np.save(out / "depth_median_mm.npy", med)
        if frame.raw_depth is not None:
            np.savez_compressed(out / "depth_raw_stack.npz",
                                depth=np.stack([b[0].raw_depth for b in self.burst]))
        cen = np.array([b[1]["pipe"]["center"] for b in self.burst if b[1]["pipe"]])
        meta = {"created": now.isoformat(timespec="seconds"), "trigger": self.trigger,
                "K": frame.K.tolist(), "depth_unit_mm": unit, "camera": frame.info,
                "frames": len(self.burst), "checks": {k: bool(v) for k, v in checks.items()},
                "measure": m, "config": self.cfg,
                "center_spread_px": np.ptp(cen, axis=0).tolist() if len(cen) else None}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return out
