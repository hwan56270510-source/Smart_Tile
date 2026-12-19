"""시공 영역 위 타일 격자 배치: 온장/절단 판정, 시작 위치 탐색, 수량 계산 (단위 mm)."""

import math

import numpy as np
import shapely
from shapely.ops import unary_union


def tiling_region(room, obstacles, joint, tol):
    """방 외곽에서 벽 간격을, 물체에서 둘레 간격을 뺀 '타일이 놓일 수 있는 영역'."""
    r = tol / 2   # 외곽선의 가는 잡음(뾰족한 자국) 정리
    room = room.buffer(-r, join_style=2).buffer(2 * r, join_style=2).buffer(-r, join_style=2)
    region = room.buffer(-joint["wall_gap"], join_style=2)
    if obstacles:
        region = region.difference(unary_union(
            [o.buffer(joint["obstacle_gap"]) for o in obstacles]))
    return region


class Planner:
    def __init__(self, region, cfg):
        self.region, self.cfg = region, cfg
        self.w, self.h = cfg["tile"]["width"], cfg["tile"]["height"]
        self.px, self.py = self.w + cfg["joint"]["grout"], self.h + cfg["joint"]["grout"]
        tol = cfg["count"]["tolerance"]
        self.grown, self.shrunk = region.buffer(tol, join_style=2), region.buffer(-tol, join_style=2)
        shapely.prepare(self.grown)
        shapely.prepare(self.shrunk)

    def cells(self, ox, oy):
        x0, y0, x1, y1 = self.region.bounds
        xs = np.arange(x0 + ox - self.px, x1, self.px)
        ys = np.arange(y0 + oy - self.py, y1, self.py)
        X, Y = (a.ravel() for a in np.meshgrid(xs, ys))
        boxes = shapely.box(X, Y, X + self.w, Y + self.h)
        used = shapely.intersects(self.shrunk, boxes)
        boxes = boxes[used]
        return boxes, shapely.contains(self.grown, boxes)

    def evaluate(self, ox, oy):
        boxes, full = self.cells(ox, oy)
        pieces = shapely.intersection(boxes[~full], self.region)
        s = self.cfg["search"]
        sliver = shapely.is_empty(shapely.buffer(pieces, -s["min_piece"] / 2))
        n, cut = len(boxes), int((~full).sum())
        score = n + s["cut_weight"] * cut + s["sliver_weight"] * int(sliver.sum())
        return {"ox": float(ox), "oy": float(oy), "score": score, "total": n, "full": n - cut,
                "cut": cut, "sliver": int(sliver.sum())}

    def search(self):
        """격자 시작 위치를 한 주기 안에서 모두 시험. 동점이면 가장 좁은 조각이 넓은 배치."""
        step = self.cfg["search"]["step"]
        res = [self.evaluate(ox, oy) for ox in np.arange(0, self.px, step)
               for oy in np.arange(0, self.py, step)]
        best = min(r["score"] for r in res)
        ties = [r for r in res if r["score"] <= best + 1e-9]
        for r in ties:
            boxes, full = self.cells(r["ox"], r["oy"])
            p = shapely.intersection(boxes[~full], self.region)
            r["min_width"] = min((2 * piece_radius(g) for g in p), default=self.w)
        return max(ties, key=lambda r: r["min_width"]), res


def piece_radius(g):
    """조각 안에 들어가는 가장 큰 원의 반지름."""
    ps = [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
    return max((shapely.length(shapely.maximum_inscribed_circle(p, 1.0)) for p in ps), default=0.0)


def layout(planner, ox, oy, obstacles):
    """칸별 상세. 행은 A부터(아래→위), 열은 1부터(왼쪽→오른쪽)."""
    boxes, full = planner.cells(ox, oy)
    b = shapely.bounds(boxes)
    cols = np.round((b[:, 0] - b[:, 0].min()) / planner.px).astype(int)
    rows = np.round((b[:, 1] - b[:, 1].min()) / planner.py).astype(int)
    gap = planner.cfg["joint"]["obstacle_gap"]
    tiles = []
    for g, f, bb, c, r in zip(boxes, full, b, cols, rows):
        t = {"id": f"{chr(65 + r)}{c + 1}", "kind": "full" if f else "cut", "cell": g, "piece": g}
        if not f:
            piece = g.intersection(planner.region)
            t["piece"] = piece
            near = [o["type"] for o in obstacles if o["polygon"].buffer(gap).intersects(g)]
            t["reason"] = "+".join(sorted(set(near))) or "wall"
            t["width"] = round(2 * piece_radius(piece))
            t["sliver"] = t["width"] < planner.cfg["search"]["min_piece"]
        tiles.append(t)
    return sorted(tiles, key=lambda t: (t["id"][0], int(t["id"][1:])))


def quantities(full, cut, cfg):
    need = full + cut
    rec = math.ceil(need * (1 + cfg["count"]["spare_ratio"]) - 1e-9)
    box = cfg["tile"]["per_box"]
    boxes = math.ceil(rec / box)
    return {"full": full, "cut": cut, "minimum": need, "recommended": rec,
            "boxes": boxes, "delivered": boxes * box}
