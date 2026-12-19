"""촬영 한 장 → 위에서 똑바로 본 mm 도면.

좌표: 외곽의 앞왼쪽(사진의 아래 왼쪽) 모서리 = (0, 0), 오른쪽 +X, 뒤쪽(사진의 위) +Y, 위로 +Z.
기준면(Z = 0)은 외곽 안쪽 띠와 바깥쪽 띠 중 더 높은 쪽(판의 윗면, 또는 빈칸 주변 타일 윗면).
"""

import cv2
import numpy as np

from .detect import find_pipe


def points_3d(depth, K):
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    return np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)


def fit_plane(P):
    """벗어난 점을 빼며 평면 맞춤. 반환: 법선(카메라 쪽), 평면 위 점, 잡음(mm)."""
    k = np.ones(len(P), bool)
    for _ in range(6):
        o = P[k].mean(0)
        n = np.linalg.svd(P[k] - o, full_matrices=False)[2][2]
        n = -n if n[2] > 0 else n
        r = (P - o) @ n
        s = 1.4826 * np.median(np.abs(r[k]))
        k = np.abs(r) < max(2.5 * s, 1.5)
    return n, o, float(s)


def _order(quad):
    """앞왼쪽, 앞오른쪽, 뒤오른쪽, 뒤왼쪽 (사진에서 아래 = 앞)."""
    q = np.asarray(quad, float)
    c = q.mean(0)
    a = np.arctan2(-(q[:, 1] - c[1]), q[:, 0] - c[0])      # 위쪽이 +
    q = q[np.argsort(a)]                                   # 반시계 방향
    i = np.argmin(q[:, 0] - q[:, 1])
    return np.roll(q, -i, axis=0)


def find_outline(color, seed, min_side_px):
    """seed(배관 중심)를 둘러싼 네모 외곽의 모서리 4개 [px]. 못 찾으면 None."""
    g = cv2.GaussianBlur(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    th, bright = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    h, w = g.shape
    best = None
    for bw in (bright, 255 - bright):
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))      # 줄눈 같은 가는 선 제거
        size = max(15, int(min_side_px * 0.45)) | 1
        bw = cv2.morphologyEx(cv2.copyMakeBorder(bw, size, size, size, size, cv2.BORDER_CONSTANT),
                              cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))[size:-size, size:-size]
        for c in cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(c)
            if area < min_side_px ** 2 or cv2.pointPolygonTest(c, tuple(map(float, seed)), False) < 0:
                continue
            x, y, cw, ch = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1:
                continue                                                     # 화면 밖으로 잘린 외곽
            q = cv2.approxPolyDP(cv2.convexHull(c), 0.03 * cv2.arcLength(c, True), True)[:, 0]
            if len(q) != 4:
                continue
            fill = area / cv2.contourArea(q)
            if fill > 0.93 and (best is None or fill > best[0]):
                best = (fill, c[:, 0].astype(float), q.astype(float))
    if best is None:
        return None
    _, Q, quad = best
    quad = _order(quad)
    lines = []
    for i in range(4):                       # 변마다 윤곽점으로 직선을 맞추고 교점을 모서리로
        a, b = quad[i], quad[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        e = (b - a) / L
        nrm = np.array([-e[1], e[0]])        # 사진 좌표에서 반시계 순서 → 안쪽/바깥쪽은 중심으로 판단
        if (quad.mean(0) - a) @ nrm > 0:
            nrm = -nrm
        t, d = (Q - a) @ e, np.abs((Q - a) @ nrm)
        s = (t > 0.08 * L) & (t < 0.92 * L) & (d < max(6, 0.02 * L))
        if s.sum() < 20:
            return quad
        vx, vy, x, y = cv2.fitLine(Q[s].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        p = np.array([x, y]) + 0.5 * nrm     # 윤곽은 안쪽 픽셀 중심을 지나므로 반 픽셀 밖으로
        lines.append(np.cross([*p, 1], [p[0] + vx, p[1] + vy, 1]))
    out = []
    for i in range(4):
        x = np.cross(lines[i - 1], lines[i])
        out.append(x[:2] / x[2])
    return np.array(out)


class TopView:
    def __init__(self, color, depth, K, cfg, detect_cfg, corners=None, pipe=None):
        self.color, self.depth, self.K, self.cfg = color, depth, K, cfg
        self.pipe = pipe or find_pipe(color, depth, K, detect_cfg)
        seed = self.pipe["center"] if self.pipe else (K[0, 2], K[1, 2])
        z = np.median(depth[depth > 0])
        self.auto_outline = corners is None
        quad = find_outline(color, seed, cfg["min_side_mm"] * K[0, 0] / z) if corners is None \
            else _order(corners)
        if quad is None:
            raise RuntimeError("배관을 둘러싼 네모 외곽을 찾지 못했습니다. --click 으로 모서리를 직접 찍으세요.")
        self.quad = quad
        self._fit_frame(z)

    def _fit_frame(self, z):
        cfg, K = self.cfg, self.K
        P = points_3d(self.depth, K)
        m = np.zeros(self.depth.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(self.quad).astype(np.int32), 1)
        s = K[0, 0] / z
        a, b = cfg["edge_skip_mm"] * s, (cfg["edge_skip_mm"] + cfg["edge_band_mm"]) * s
        pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        din = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        dout = cv2.distanceTransform(1 - pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        planes = {}
        for name, dist in (("inside", din), ("outside", dout)):
            sel = (dist > a) & (dist < b) & (self.depth > 0)
            if sel.sum() > 300:
                planes[name] = fit_plane(P[sel])
        if not planes:
            raise RuntimeError("외곽 주변에 깊이 값이 부족합니다. 다시 촬영하세요.")
        c = (self.quad.mean(0) - K[:2, 2]) / K[0, 0]
        ray = np.array([*c, 1.0])
        dist = {k: (o @ n) / (ray @ n) for k, (n, o, _) in planes.items()}     # 외곽 중심까지 깊이
        self.ref = min(dist, key=dist.get)
        if len(dist) == 2 and abs(dist["inside"] - dist["outside"]) < 5:
            self.ref = min(planes, key=lambda k: planes[k][2])                # 높이가 같으면 더 평평한 쪽
        self.step_mm = abs(dist["inside"] - dist["outside"]) if len(dist) == 2 else None
        self.n, self.o, self.noise = planes[self.ref]
        W = self.on_plane(self.quad)
        ex = (W[1] - W[0]) / np.linalg.norm(W[1] - W[0])
        self.R = np.stack([ex, np.cross(self.n, ex), self.n])                  # 카메라 → 도면
        self.t0 = W[0]
        self.corners = ((W - self.t0) @ self.R.T)[:, :2]

    def on_plane(self, uv, height=0.0):
        """사진의 점을 기준면(+height) 위의 3D 점으로."""
        uv = np.atleast_2d(uv)
        ray = np.c_[(uv - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]], np.ones(len(uv))]
        return ray * (((self.o + height * self.n) @ self.n) / (ray @ self.n))[:, None]

    def to_mm(self, uv, height=0.0):
        return ((self.on_plane(uv, height) - self.t0) @ self.R.T)[:, :2]

    def project(self, xyz):
        c = np.asarray(xyz) @ self.R + self.t0
        return c[..., :2] / c[..., 2:] * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2], c[..., 2]

    def grid(self):
        s, mg = self.cfg["mm_per_px"], self.cfg["margin_mm"]
        lo, hi = self.corners.min(0) - mg, self.corners.max(0) + mg
        x, y = np.arange(lo[0], hi[0], s), np.arange(hi[1], lo[1], -s)
        return x, y

    def build(self):
        """도면 격자의 컬러(기준면 기준)와 높이 [mm, 없으면 NaN]."""
        x, y = self.grid()
        X, Y = np.meshgrid(x, y)
        uv, _ = self.project(np.stack([X, Y, np.zeros_like(X)], -1))
        uv = uv.astype(np.float32)
        img = cv2.remap(self.color, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        h = np.zeros_like(X)
        for _ in range(4):                    # 낮은 곳은 사진에서 밀려 보이므로 높이를 바꿔 가며 다시 찾는다
            uv, _ = self.project(np.stack([X, Y, np.nan_to_num(h)], -1))
            uv = uv.astype(np.float32)
            d = cv2.remap(self.depth.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST)
            ray = np.stack([(uv[..., 0] - self.K[0, 2]) / self.K[0, 0],
                            (uv[..., 1] - self.K[1, 2]) / self.K[1, 1], np.ones_like(d)], -1)
            h = np.where(d > 0, (ray * d[..., None] - self.o) @ self.n, np.nan)
        self.x, self.y, self.img, self.height = x, y, img, h
        return img, h

    def pipe_mm(self):
        """배관 입구 중심, 안지름, 주변 높이. 입구가 낮으면 그 높이에서 좌표를 구한다."""
        if not self.pipe:
            return None
        u, v = self.pipe["center"]
        r = self.pipe["diameter_px"] / 2
        yy, xx = np.mgrid[0:self.depth.shape[0], 0:self.depth.shape[1]]
        q = np.hypot(xx - u, yy - v)
        sel = (q > 1.15 * r) & (q < 1.8 * r) & (self.depth > 0)
        h = float(np.median((points_3d(self.depth, self.K)[sel] - self.o) @ self.n)) if sel.sum() > 20 else 0.0
        c = self.to_mm([[u, v]], h)[0]
        z = self.on_plane([[u, v]], h)[0, 2]
        return {"center_mm": c.round(1).tolist(), "diameter_mm": round(2 * r * z / self.K[0, 0], 1),
                "rim_height_mm": round(h, 1)}

    def slopes(self, center, r_pipe, width_mm=30):
        """배관에서 네 변 쪽으로 높이 변화 (낮으면 음수)."""
        X, Y = np.meshgrid(self.x, self.y)
        skip = self.cfg["edge_skip_mm"]
        out = {}
        (x1, y1), (cx, cy) = self.corners.mean(0) * 2, center
        for name, t, s, L in (("right", X - cx, Y - cy, x1 - cx), ("left", cx - X, Y - cy, cx),
                              ("back", Y - cy, X - cx, y1 - cy), ("front", cy - Y, X - cx, cy)):
            a, b = r_pipe + 15, L - skip
            if b - a < 30:
                continue
            near, far = (float(np.nanmedian(self.height[(np.abs(s) < width_mm / 2) & (t > lo) & (t < lo + 10)]))
                         for lo in (a, b - 10))
            out[name] = {"pipe_side_mm": round(near, 1), "edge_side_mm": round(far, 1),
                         "run_mm": round(b - a - 10), "slope_pct": round((far - near) / (b - a - 10) * 100, 1)}
        return out

    def result(self):
        c = self.corners
        side = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
        e = np.roll(c, -1, 0) - c
        ang = [float(np.degrees(np.arccos(np.clip(-e[i - 1] @ e[i] / side[i - 1] / side[i], -1, 1)))) for i in range(4)]
        p = self.pipe_mm()
        cen = p["center_mm"] if p else c.mean(0)
        return {"unit": "mm", "origin": "front_left", "x_axis": "right", "y_axis": "back",
                "outline_mm": c.round(1).tolist(), "outline_auto": self.auto_outline,
                "sides_mm": dict(zip(("front", "right", "back", "left"), side.round(1).tolist())),
                "corner_deg": [round(a, 1) for a in ang], "area_mm2": round(float(cv2.contourArea(c.astype(np.float32)))),
                "pipe": p, "slopes": self.slopes(cen, p["diameter_mm"] / 2 if p else 0),
                "reference_plane": self.ref, "reference_noise_mm": round(self.noise, 2),
                "step_at_outline_mm": None if self.step_mm is None else round(self.step_mm, 1),
                "camera_tilt_deg": round(float(np.degrees(np.arccos(-self.n[2]))), 1),
                "mm_per_px": self.cfg["mm_per_px"], "image_origin_mm": [float(self.x[0]), float(self.y[0])],
                "camera_to_drawing": {"R": self.R.tolist(), "t": self.t0.tolist()}}
