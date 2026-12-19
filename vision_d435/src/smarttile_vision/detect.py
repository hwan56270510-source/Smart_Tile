"""배관 입구(어두운 원)와 주변 바닥면 찾기."""

import cv2
import numpy as np


def median_depth(depth, cx, cy, r):
    h, w = depth.shape
    d = depth[max(0, int(cy - r)):min(h, int(cy + r) + 1), max(0, int(cx - r)):min(w, int(cx + r) + 1)]
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 0.0


def _refine(gray, p):
    """테두리를 따라 밝기가 가장 급하게 바뀌는 위치로 타원을 다시 맞춘다 (원본 해상도)."""
    (cx, cy), (a, b), ang = p["center"], p["axes"], p["angle"]
    r = p["diameter_px"] / 2
    half = max(4.0, 0.2 * r)                        # 테두리 앞뒤로 살펴볼 폭 [px]
    k = np.arange(-half, half + 0.25, 0.5)
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    e = np.stack([a / 2 * np.cos(t), b / 2 * np.sin(t)], 1) @ np.array([[ca, sa], [-sa, ca]])
    n = e / np.linalg.norm(e, axis=1, keepdims=True)
    q = ((cx, cy) + e[:, None] + n[:, None] * k[None, :, None]).astype(np.float32)
    prof = cv2.remap(gray, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.gradient(cv2.GaussianBlur(prof.astype(np.float32), (9, 1), 0), axis=1)
    i = grad.argmax(1)
    ok = (i > 0) & (i < len(k) - 1) & (grad.max(1) > 0.3 * np.median(grad.max(1)))
    if ok.sum() < 60:
        return p
    pts = (e + n * k[i][:, None])[ok]
    rad = np.hypot(*pts.T)
    pts = pts[np.abs(rad - np.median(rad)) < 0.25 * r].astype(np.float32)
    if len(pts) < 60:
        return p
    (ex, ey), (a2, b2), ang2 = cv2.fitEllipse(pts)
    if np.hypot(ex, ey) > half or not 0.75 < (a2 + b2) / (a + b) < 1.3:
        return p
    return {**p, "center": (cx + ex, cy + ey), "axes": (a2, b2), "angle": float(ang2),
            "diameter_px": (a2 + b2) / 2}


def find_pipe(color, depth, K, cfg, work_width=960):
    """화면 중심 근처에서 배관 입구 타원을 찾는다.

    여러 밝기로 이진화한 윤곽에 타원을 맞추고, 둘레를 따라 '안은 어둡고 밖은 밝은'
    비율과 밝기 차로 고른다. 반환: dict(center, axes, angle, diameter_px, ...) 또는 None.
    """
    s = min(1.0, work_width / color.shape[1])
    g = gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    h, w = g.shape
    pcx, pcy, R = K[0, 2] * s, K[1, 2] * s, cfg["search_radius_ratio"] * h
    z = median_depth(depth, K[0, 2], K[1, 2], R / s)
    if z > 0:
        dmin, dmax = (d * K[0, 0] * s / z for d in cfg["diameter_mm"])
    else:
        dmin, dmax = 0.02 * h, 0.5 * h          # 깊이가 없으면 화면 비율로만 거른다
    dmin = max(dmin, 8)

    m = int(dmax)
    x0, y0 = max(0, int(pcx - R - m)), max(0, int(pcy - R - m))
    roi = g[y0:min(h, int(pcy + R + m)), x0:min(w, int(pcx + R + m))]
    lo, hi = np.percentile(roi, (0.2, 95))
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    unit = np.stack([np.cos(t), np.sin(t)], 1)
    best = None
    for th in np.linspace(lo + 5, hi - 5, 14):
        bw = (roi < th).astype(np.uint8)
        for c in cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if not 2.2 * dmin < len(c) < 5 * dmax:
                continue
            (ex, ey), (a, b), ang = cv2.fitEllipse(c)
            ex, ey = ex + x0, ey + y0
            d = (a + b) / 2
            if not (dmin <= d <= dmax) or min(a, b) < cfg["min_axis_ratio"] * max(a, b):
                continue
            if np.hypot(ex - pcx, ey - pcy) > R:
                continue
            if abs(cv2.contourArea(c) / (np.pi * a * b / 4) - 1) > 0.12:
                continue
            ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            p = unit * (a / 2, b / 2) @ np.array([[ca, sa], [-sa, ca]])
            off = max(2.0, 0.08 * d) / (d / 2)
            val = []
            for k in (1 + off, 1 - off):
                q = (p * k + (ex, ey)).astype(np.float32)
                val.append(cv2.remap(g, q[:, :1], q[:, 1:], cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE).ravel().astype(float))
            diff = val[0] - val[1]
            support, contrast = float((diff > cfg["min_contrast"] / 2).mean()), float(np.median(diff))
            if support < cfg["min_support"] or contrast < cfg["min_contrast"]:
                continue
            near = 1 - 0.5 * np.hypot(ex - pcx, ey - pcy) / R
            score = support * min(contrast, 80) * near
            if best is None or score > best["score"]:
                best = {"center": ((ex + .5) / s - .5, (ey + .5) / s - .5), "axes": (a / s, b / s),
                        "angle": float(ang), "diameter_px": d / s, "support": support,
                        "contrast": contrast, "score": float(score)}
    return _refine(gray, best) if best else None


def floor_plane(depth, K, center, r_inner_px, radius_mm, max_points=6000):
    """배관 주변 바닥에 평면을 맞춘다.

    반환: dict(tilt_deg, distance_mm(배관 중심 방향 깊이), valid_ratio, rms_mm, normal, d) 또는 None.
    """
    z0 = median_depth(depth, *center, r_inner_px * 2)
    if z0 <= 0:
        return None
    h, w = depth.shape
    R = radius_mm * K[0, 0] / z0
    step = max(1, int(np.sqrt(np.pi * R * R / max_points)))
    v, u = np.mgrid[max(0, int(center[1] - R)):min(h, int(center[1] + R)):step,
                    max(0, int(center[0] - R)):min(w, int(center[0] + R)):step]
    rr = np.hypot(u - center[0], v - center[1])
    sel = (rr < R) & (rr > r_inner_px * 1.6)      # 배관 자체는 제외
    u, v = u[sel], v[sel]
    z = depth[v, u]
    ok = z > 0
    if ok.sum() < 200:
        return None
    u, v, z = u[ok], v[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    keep = np.abs(z - np.median(z)) < 100
    for _ in range(4):                              # 벗어난 점을 빼며 다시 맞춘다
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c, full_matrices=False)[2][2]
        r = (P - c) @ n
        s = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < max(3 * s, 3.0)
    n = n if n[2] < 0 else -n                       # 카메라 쪽을 향하게
    ray = np.array([(center[0] - K[0, 2]) / K[0, 0], (center[1] - K[1, 2]) / K[1, 1], 1.0])
    return {"tilt_deg": float(np.degrees(np.arccos(min(1.0, -n[2])))),
            "distance_mm": float((c @ n) / (ray @ n)), "valid_ratio": float(ok.mean()),
            "rms_mm": float(np.sqrt(np.mean(r[keep] ** 2))), "normal": n.tolist(), "d": float(-c @ n)}
