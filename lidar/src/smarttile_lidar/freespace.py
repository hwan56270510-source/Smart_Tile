"""합친 스캔 → 방 외곽, 벽에 붙은 물체, 독립 물체(배관), 시공 가능 영역.

각 지점에서 레이저가 지나간 영역(빈 공간)을 합친다. 벽이 꺾이거나 단차가 있어도 그대로 따라간다.
"""

import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN


def largest(g):
    return max(g.geoms, key=lambda p: p.area) if hasattr(g, "geoms") else g


def parts(g):
    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and not p.is_empty]


def visible_polygon(angles, XY, origin, max_gap_deg):
    """각도 순 측정점을 이은 빈 공간. 반사가 없던 큰 각도 틈은 모르는 영역으로 비운다."""
    o = np.argsort(angles)
    a, Q = np.asarray(angles)[o], XY[o]
    gap = np.degrees(np.diff(np.append(a, a[0] + 2 * np.pi)))
    pts = []
    for q, g in zip(Q, gap):
        pts.append(tuple(q))
        if g > max_gap_deg:
            pts.append(tuple(origin))
    return Polygon(pts).buffer(0)


def wall_rectangle(XY, slice_m=0.02, band_m=0.08):
    """축 정렬된 점에서 네 벽의 대표 위치. 폭 2cm 조각마다 가장 바깥 점을 모아 중앙값을 쓴다."""
    lines = []
    for ax, sign in ((0, -1), (1, -1), (0, 1), (1, 1)):
        v, t = XY[:, ax] * sign, np.floor(XY[:, 1 - ax] / slice_m).astype(int)
        ext = np.array([v[t == k].max() for k in np.unique(t)])
        ext = ext[ext > np.percentile(ext, 90) - band_m]   # 벽 앞 물체가 가린 조각 제외
        lines.append(sign * float(np.median(ext)))
    return box(*lines)


def fit_circle(Q):
    c0 = (Q.min(axis=0) + Q.max(axis=0)) / 2
    r0 = np.ptp(Q, axis=0).max() / 2
    s = least_squares(lambda p: np.hypot(Q[:, 0] - p[0], Q[:, 1] - p[1]) - p[2],
                      (*c0, r0), loss="soft_l1", f_scale=0.003)
    x, y, r = s.x
    th = np.sort(np.arctan2(Q[:, 1] - y, Q[:, 0] - x))
    cover = 360 - np.degrees(np.diff(np.append(th, th[0] + 2 * np.pi)).max())
    return (x, y), abs(r), float(np.sqrt(np.mean(s.fun ** 2))), float(cover)


def build_map(scans, cfg):
    """scans: [{angle, XY, origin}] (방 축에 정렬된 좌표, m)."""
    XY = np.vstack([s["XY"] for s in scans])
    sid = np.concatenate([np.full(len(s["XY"]), i) for i, s in enumerate(scans)])
    free = unary_union([visible_polygon(s["angle"], s["XY"], s["origin"], cfg["max_gap_deg"])
                        for s in scans])
    c = cfg["close_m"]
    free = largest(free.buffer(c, join_style=2).buffer(-c, join_style=2))
    free = Polygon(free.exterior)     # 안쪽 구멍은 아래에서 물체로 따로 찾는다
    rect = wall_rectangle(XY)

    # 벽에 붙은 물체: 벽 사각형 안인데 빈 공간이 아닌 두꺼운 덩어리
    h = cfg["attached_min_thickness_m"] / 2
    obstacles = []
    unseen = rect.difference(free)
    # 다시 부풀릴 때 모서리가 빈 공간으로 튀어나가지 않도록 원래 영역으로 자른다
    thick = unseen.buffer(-h, join_style=2).buffer(h, join_style=2).intersection(unseen)
    for p in parts(thick):
        if p.area >= cfg["attached_min_area_m2"]:
            obstacles.append({"type": "attached", "polygon": p.simplify(cfg["simplify_m"])})
    room = largest(unary_union([free] + [o["polygon"].buffer(c, join_style=2).intersection(rect)
                                         for o in obstacles]))
    room = Polygon(room.exterior).simplify(cfg["simplify_m"])

    # 독립 물체: 방 경계와 떨어진 점 군집 (2개 이상 지점에서 보여야 인정)
    inner = room.buffer(-cfg["wall_margin_m"])
    for o in obstacles:
        inner = inner.difference(o["polygon"].buffer(cfg["wall_margin_m"]))
    cand = np.array([inner.contains(Point(*q)) for q in XY])
    Q, qs = XY[cand], sid[cand]
    rejected = []
    if len(Q):
        lab = DBSCAN(eps=cfg["eps_m"], min_samples=cfg["min_samples"]).fit_predict(Q)
        for k in sorted(set(lab) - {-1}):
            C, views = Q[lab == k], len(set(qs[lab == k]))
            if views < min(cfg["min_views"], len(scans)):
                rejected.append({"n_points": len(C), "views": views, "centroid": C.mean(axis=0)})
                continue
            ctr, r, rms, cover = fit_circle(C)
            o = {"type": "standing", "n_points": len(C), "views": views}
            if cover >= cfg["circle_min_cover_deg"] and r <= cfg["circle_max_radius_m"] \
                    and rms <= cfg["circle_max_rms_m"]:
                o.update(type="pipe", polygon=Point(*ctr).buffer(r, 32), radius=r, rms=rms,
                         cover_deg=cover)
            else:
                o["polygon"] = unary_union([Point(*q).buffer(0.003) for q in C]).convex_hull
            obstacles.append(o)

    clear = cfg["clearance_m"]
    tileable = room.difference(unary_union([o["polygon"].buffer(clear) for o in obstacles])) \
        if obstacles else room
    return {"room": room, "rect": rect, "obstacles": obstacles, "tileable": tileable,
            "rejected": rejected}
