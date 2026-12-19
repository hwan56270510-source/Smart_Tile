"""외곽 + 유가 → 경사면 4개로 나눈 타일 조각과 재단선.

1. 외곽 모서리와 유가 모서리를 이은 선(경사가 꺾이는 선)으로 네 면을 나눈다.
2. 타일 줄눈으로 다시 자르고 줄눈 폭만큼 뺀다 (선 양쪽에 반씩, 한 번만).
3. 면의 기울기만큼 길이를 늘려 펼친다. 위에서 본 길이보다 실제 타일 길이가 길다.
4. 원판 타일 안에 조각을 놓고, 타일 테두리가 아닌 변을 재단선으로 낸다.
"""

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon, box
from shapely.ops import linemerge, unary_union

FACES = ("front", "right", "back", "left")


def parts(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def lines(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "LineString" and p.length > 0]


def min_width(p):
    """조각 안에 들어가는 가장 큰 원의 지름."""
    lo, hi = 0.0, np.sqrt(p.area)
    for _ in range(20):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if p.buffer(-m).is_empty else (m, hi)
    return 2 * lo


class CutPlan:
    def __init__(self, outline, drain_center, drop, cfg):
        """outline: 앞왼쪽부터 반시계 4점 [mm], drop: 유가가 외곽보다 낮은 높이 [mm]."""
        self.cfg, self.drop = cfg, float(drop)
        self.outline = np.asarray(outline, float)
        self.O = Polygon(self.outline)
        (w, h), c = cfg["drain"]["size"], np.asarray(drain_center, float) + cfg["drain"]["offset"]
        self.drain = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 + c
        self.D = Polygon(self.drain)
        if not self.O.buffer(-cfg["edge_gap"] - cfg["drain_gap"] - 10).contains(self.D):
            raise ValueError("유가가 외곽 밖이거나 너무 가깝습니다. 유가 크기와 중심을 확인하세요.")
        j = cfg["joint"]
        self.joint = self.outline.mean(0) if j == "center" else np.asarray(j, float)
        self.warnings = []
        self._split()
        self._place()

    # --- 1, 2. 나누기
    def _split(self):
        c, g = self.cfg, self.cfg["grout"]
        W, H = c["tile"]
        x0, y0, x1, y1 = self.O.bounds
        self.faces = [Polygon([self.outline[i], self.outline[(i + 1) % 4], self.drain[(i + 1) % 4], self.drain[i]])
                      for i in range(4)]
        self.hips = [LineString([self.outline[i], self.drain[i]]) for i in range(4)]
        span = lambda o, p, a, b: [o + k * p for k in range(-50, 51) if a < o + k * p < b]  # noqa: E731
        self.jx, self.jy = span(self.joint[0], W + g, x0, x1), span(self.joint[1], H + g, y0, y1)
        joints = [LineString([(x, y0 - 9), (x, y1 + 9)]) for x in self.jx] + \
                 [LineString([(x0 - 9, y), (x1 + 9, y)]) for y in self.jy]
        region = self.O.buffer(-c["edge_gap"], join_style=2).difference(self.D.buffer(c["drain_gap"], join_style=2))
        ext = [affinity.scale(h, 1.2, 1.2) for h in self.hips]       # 끝에서 줄눈이 끊기지 않게 조금 연장
        if g > 0:
            region = region.difference(unary_union([l.buffer(g / 2, cap_style=2) for l in joints + ext]))
        self.pieces = []
        for i, f in enumerate(self.faces):
            cells = {}
            cut = region.intersection(f)
            for q in (parts(cut) if g > 0 else [r for p in parts(cut) for r in self._split_zero(p, joints)]):
                if q.area < 1:
                    continue
                p = q.representative_point()
                key = (sum(p.x > x for x in self.jx), sum(p.y > y for y in self.jy))
                cells.setdefault(key, []).append(q)
            for key, qs in cells.items():
                for q in qs:
                    self.pieces.append({"face": i, "cell": key, "flat": q.simplify(0.01)})
        for p in self.pieces:
            p["true"] = self._unfold(p["flat"], p["face"])
            p["width"] = min_width(p["true"])

    @staticmethod
    def _split_zero(poly, cutters):
        from shapely.ops import split
        out = [poly]
        for l in cutters:
            out = [r for q in out for r in parts(split(q, l))]
        return out

    # --- 3. 펼치기
    def _unfold(self, poly, i):
        """바깥 변을 고정하고 경사 방향 길이를 실제 길이로 늘린다."""
        a, b = self.outline[i], self.outline[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        w = np.array([-u[1], u[0]])
        run = np.mean([(self.drain[i] - a) @ w, (self.drain[(i + 1) % 4] - a) @ w])
        k = np.hypot(1, self.drop / run)
        f = lambda r: [a + ((p - a) @ u) * u + ((p - a) @ w) * k * w for p in np.asarray(r.coords)]  # noqa: E731
        return Polygon(f(poly.exterior), [f(r) for r in poly.interiors])

    def face_info(self):
        out = {}
        for i, n in enumerate(FACES):
            a, b = self.outline[i], self.outline[(i + 1) % 4]
            u = (b - a) / np.linalg.norm(b - a)
            run = float(np.mean([(self.drain[j] - a) @ np.array([-u[1], u[0]]) for j in (i, (i + 1) % 4)]))
            out[n] = {"run_mm": round(run, 1), "slope_pct": round(self.drop / run * 100, 1),
                      "true_length_mm": round(float(np.hypot(run, self.drop)), 1)}
        return out

    # --- 4. 원판에 놓기
    def _place(self):
        (W, H), g = self.cfg["tile"], self.cfg["grout"]
        self.tiles = []
        for key in sorted({p["cell"] for p in self.pieces}, key=lambda k: (k[1], k[0])):
            ox = (self.jx[key[0]] - g / 2 - W) if key[0] < len(self.jx) else self.jx[-1] + g / 2 if self.jx else self.O.bounds[0]
            oy = (self.jy[key[1]] - g / 2 - H) if key[1] < len(self.jy) else self.jy[-1] + g / 2 if self.jy else self.O.bounds[1]
            todo = sorted((p for p in self.pieces if p["cell"] == key), key=lambda p: -p["true"].area)
            first = True
            while todo:
                tid, sheet, left, done = f"T{len(self.tiles) + 1}", box(0, 0, W, H), [], []
                for p in todo:
                    q = self._fit(affinity.translate(p["true"], -ox, -oy), sheet, done)
                    (left if q is None else done).append(p if q is None else q)
                    if q is not None:
                        p.update(tile=tid, placed=q)
                if not done:
                    raise ValueError("타일보다 큰 조각이 있습니다. 줄눈 위치(joint)를 바꾸세요.")
                if not first:
                    self.warnings.append(f"{tid}: 한 장에 다 들어가지 않아 추가한 타일")
                border = sheet.exterior.buffer(0.3)
                cut = [l for q in done for l in self._cut_edges(q, border, (W, H))]
                self.tiles.append({"id": tid, "cell": key, "origin_mm": [round(float(ox), 1), round(float(oy), 1)],
                                   "paths": cut})
                todo, first = left, False
        for n, p in enumerate(sorted(self.pieces, key=lambda p: (p["tile"], p["face"])), 1):
            p["id"] = f"P{n}"
            if p["width"] < self.cfg["min_piece_width"]:
                self.warnings.append(f"P{n}: 폭이 {p['width']:.0f} mm 로 좁음")
        self.pieces.sort(key=lambda p: int(p["id"][1:]))

    def _fit(self, q, sheet, done):
        """가장 적게 움직여 타일 안에 넣고 다른 조각과 kerf 이상 띄운다."""
        keep = unary_union(done).buffer(self.cfg["kerf"] - 1e-6, join_style=2) if done else None
        x0, y0, x1, y1 = q.bounds
        W, H = sheet.bounds[2:]
        if x1 - x0 > W + 0.05 or y1 - y0 > H + 0.05:
            return None
        dx, dy = np.clip(0, -x0, W - x1), np.clip(0, -y0, H - y1)
        s = np.arange(-60, 60.5, 0.5)
        X, Y = np.meshgrid(s, s)
        for i in np.argsort(np.hypot(X, Y), axis=None):
            tx, ty = dx + X.flat[i], dy + Y.flat[i]
            if x0 + tx < -0.05 or y0 + ty < -0.05 or x1 + tx > W + 0.05 or y1 + ty > H + 0.05:
                continue
            r = affinity.translate(q, tx, ty)
            if keep is None or not keep.intersects(r):
                return r
        return None

    @staticmethod
    def _cut_edges(q, border, size):
        rest = q.exterior.difference(border)
        ls = lines(rest)
        ls = lines(linemerge(MultiLineString(ls))) if len(ls) > 1 else ls
        snap = lambda v, m: 0.0 if v < 0.35 else float(m) if v > m - 0.35 else round(v, 1)  # noqa: E731
        return [[[snap(x, size[0]), snap(y, size[1])] for x, y in l.simplify(0.05).coords]
                for l in ls if l.length > 1]          # 테두리에 닿는 끝은 테두리까지 긋는다

    # --- 검산
    def check(self):
        flat = unary_union([p["flat"] for p in self.pieces])
        overlap = sum(p["flat"].area for p in self.pieces) - flat.area
        want = self.O.area - self.D.area
        hip = []
        for i in range(4):                    # 꺾이는 선의 길이는 양쪽 면에서 펼쳐도 같아야 한다
            la, lb = (self._unfold(Polygon([*self.hips[i].coords, self.outline[(i + 2) % 4]]), f).exterior.coords
                      for f in (i, (i - 1) % 4))
            hip.append(abs(np.hypot(*(np.subtract(la[1], la[0]))) - np.hypot(*(np.subtract(lb[1], lb[0])))))
        placed = all(box(0, 0, *self.cfg["tile"]).buffer(0.1).contains(p["placed"]) for p in self.pieces)
        return {"pieces": len(self.pieces), "tiles": len(self.tiles),
                "area_to_cover_mm2": round(want, 1), "pieces_area_mm2": round(flat.area, 1),
                "joint_area_mm2": round(want - flat.area, 1), "overlap_mm2": round(abs(overlap), 3),
                "hip_length_mismatch_mm": round(float(max(hip)), 2), "all_inside_tiles": bool(placed)}
