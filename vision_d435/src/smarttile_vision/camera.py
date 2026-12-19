"""프레임 입력: 실제 D435 또는 저장된 파일. 둘 다 같은 Frame 을 돌려준다."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    color: np.ndarray            # BGR
    depth_mm: np.ndarray         # 컬러에 정렬된 깊이 (float32, 0 = 없음)
    K: np.ndarray                # 컬러 내부값 3×3
    raw_depth: np.ndarray = None  # 정렬 전 깊이 (uint16, 장치 단위)
    stamp_ms: float = 0.0
    info: dict = field(default_factory=dict)   # 카메라 정보 (프레임마다 같은 객체)


def imread(path, flags=cv2.IMREAD_UNCHANGED):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)   # 한글 경로 지원
    if img is None:
        raise RuntimeError(f"이미지를 읽지 못했습니다: {path}")
    return img


def _intrinsics(p):
    i = p.as_video_stream_profile().get_intrinsics()
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "model": str(i.model).split(".")[-1], "coeffs": list(i.coeffs)}


class D435:
    def __init__(self, cfg):
        import pyrealsense2 as rs

        if len(rs.context().query_devices()) == 0:
            raise RuntimeError("RealSense 카메라를 찾지 못했습니다. USB 3 포트에 연결했는지, "
                               "RealSense Viewer 같은 프로그램이 켜져 있지 않은지 확인하세요.")
        self.pipe = rs.pipeline()
        errors = []
        for (w, h, fps), (dw, dh, df) in cfg["modes"]:
            c = rs.config()
            c.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, df)
            c.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            try:
                prof = self.pipe.start(c)
                break
            except RuntimeError as e:
                errors.append(f"컬러 {w}x{h}@{fps}, 깊이 {dw}x{dh}@{df}: {e}")
        else:
            raise RuntimeError("카메라 스트림을 시작하지 못했습니다.\n" + "\n".join(errors))
        dev = prof.get_device()
        ds = dev.first_depth_sensor()
        self.scale_mm = ds.get_depth_scale() * 1000
        if ds.supports(rs.option.emitter_enabled):
            ds.set_option(rs.option.emitter_enabled, 1)
        cp, dp = prof.get_stream(rs.stream.color), prof.get_stream(rs.stream.depth)
        ex = dp.get_extrinsics_to(cp)
        get = lambda k: dev.get_info(k) if dev.supports(k) else ""  # noqa: E731
        ci = _intrinsics(cp)
        self.info = {"source": get(rs.camera_info.name), "usb": get(rs.camera_info.usb_type_descriptor),
                     "firmware": get(rs.camera_info.firmware_version),
                     "color_intrinsics": ci, "depth_intrinsics": _intrinsics(dp),
                     "depth_to_color": {"rotation_col_major": list(ex.rotation),
                                        "translation_m": list(ex.translation)},
                     "fps": fps, "depth_unit_mm": self.scale_mm}
        self.K = np.array([[ci["fx"], 0, ci["cx"]], [0, ci["fy"], ci["cy"]], [0, 0, 1.0]])
        self.align = rs.align(rs.stream.color)
        try:
            t_end = time.monotonic() + cfg["warmup_s"]
            while time.monotonic() < t_end:
                self.pipe.wait_for_frames(5000)
        except RuntimeError:
            self.close()
            raise

    def read(self):
        fs = self.pipe.wait_for_frames(5000)
        raw = np.array(fs.get_depth_frame().get_data())
        al = self.align.process(fs)
        c, d = al.get_color_frame(), al.get_depth_frame()
        return Frame(np.array(c.get_data()), np.asarray(d.get_data()).astype(np.float32) * self.scale_mm,
                     self.K, raw, c.get_timestamp(), self.info)

    def close(self):
        self.pipe.stop()


class Replay:
    """파일 재생. 가상 데이터(<이름>.json, _rgb.png, _depth.png) 또는 저장한 촬영 폴더."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            self.K = np.array(meta["K"])
            self.color = imread(path / "color.png", cv2.IMREAD_COLOR)
            self.depth = imread(path / "depth.png").astype(np.float32) * meta["depth_unit_mm"]
        else:
            base = path.with_suffix("")
            self.K = np.array(json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))["K"])
            self.color = imread(f"{base}_rgb.png", cv2.IMREAD_COLOR)
            self.depth = imread(f"{base}_depth.png").astype(np.float32)
        self.info = {"source": f"replay:{path.name}", "depth_unit_mm": 1.0}

    def read(self):
        time.sleep(0.03)
        return Frame(self.color.copy(), self.depth.copy(), self.K,
                     np.round(self.depth).astype(np.uint16), time.time() * 1000, self.info)

    def close(self):
        pass
