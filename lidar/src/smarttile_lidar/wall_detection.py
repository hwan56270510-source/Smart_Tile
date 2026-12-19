"""RANSAC 벽 선분 검출, 주 방향(Manhattan) 스냅, 동일 직선 병합, 외곽/내부 분류."""

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import MultiPoint, Point


@dataclass
class Segment:
    p0: np.ndarray
    p1: np.ndarray
    idx: np.ndarray                 # 원본 점 배열 인덱스
    kind: str = "unknown"           # "wall" | "interior"
    snapped: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def vec(self):
        return self.p1 - self.p0

    @property
    def length(self):
        return float(np.linalg.norm(self.vec))

    @property
    def u(self):
        return self.vec / max(self.length, 1e-12)

    @property
    def n(self):
        u = self.u
        return np.array([-u[1], u[0]])

    @property
    def mid(self):
        return 0.5 * (self.p0 + self.p1)

    @property
    def angle(self):
        return float(np.arctan2(self.u[1], self.u[0]))

    def to_dict(self):
        return {
            "kind": self.kind, "snapped": self.snapped,
            "p0": [round(float(v), 4) for v in self.p0],
            "p1": [round(float(v), 4) for v in self.p1],
            "length_m": round(self.length, 4),
            "angle_deg": round(np.degrees(self.angle), 2),
            "n_points": int(len(self.idx)),
        }


def fit_line_pca(P):
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[0]


def _segment_on_line(P, idx, c, u):
    t = (P[idx] - c) @ u
    return Segment(c + u * t.min(), c + u * t.max(), np.asarray(idx))


def detect_segments(P, threshold, min_points, min_length, max_gap_abs, gap_factor,
                    angular_res_rad, iterations=300, seed=0, max_failures=20):
    """순차 RANSAC. P 는 각도 순으로 정렬된 (N,2) 점 배열.

    후보 직선은 각도 순서상 가까운 두 점으로 만든다(무작위 전역 샘플보다 효율적).
    찾은 직선의 inlier 를 직선 방향으로 정렬해 큰 틈에서 잘라 개별 선분으로 만든다.
    반환: (segments, 할당되지 않은 점 인덱스)
    """
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(P))
    segments = []
    fails = 0
    while len(remaining) >= min_points and fails < max_failures:
        Q = P[remaining]
        m = len(Q)
        best, best_cnt = None, 0
        for _ in range(iterations):
            i = int(rng.integers(m))
            j = (i + int(rng.integers(2, max(3, min(15, m - 1))))) % m
            d = Q[j] - Q[i]
            L = np.hypot(*d)
            if L < 1e-4:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            inl = np.abs((Q - Q[i]) @ nrm) < threshold
            cnt = int(inl.sum())
            if cnt > best_cnt:
                best, best_cnt = inl, cnt
        if best is None or best_cnt < min_points:
            break

        for _ in range(2):  # 전체 inlier 로 재추정
            c, u = fit_line_pca(Q[best])
            nrm = np.array([-u[1], u[0]])
            best = np.abs((Q - c) @ nrm) < threshold

        loc = np.flatnonzero(best)
        t = (Q[loc] - c) @ u
        o = np.argsort(t)
        loc, t = loc[o], t[o]
        r_mean = float(np.linalg.norm(Q[loc], axis=1).mean())
        max_gap = max(max_gap_abs, gap_factor * r_mean * angular_res_rad)
        cuts = np.flatnonzero(np.diff(t) > max_gap) + 1

        taken = []
        for run in np.split(loc, cuts):
            if len(run) < min_points:
                continue
            cc, uu = fit_line_pca(Q[run])
            seg = _segment_on_line(Q, run, cc, uu)
            if seg.length >= min_length:
                seg.idx = remaining[run]
                segments.append(seg)
                taken.append(run)
        if taken:
            keep = np.ones(m, bool)
            keep[np.concatenate(taken)] = False
            remaining = remaining[keep]
            fails = 0
        else:
            fails += 1
    return segments, remaining


def dominant_angle(segments):
    """길이 가중 4θ 원형 평균 → 서로 직교하는 주 방향 θ0 ∈ (-45°, 45°]."""
    z = sum(s.length * np.exp(4j * s.angle) for s in segments)
    return float(np.angle(z) / 4.0)


def _refit_with_direction(P, seg, theta):
    u = np.array([np.cos(theta), np.sin(theta)])
    c = P[seg.idx].mean(axis=0)
    new = _segment_on_line(P, seg.idx, c, u)
    new.kind, new.snapped, new.meta = seg.kind, True, seg.meta
    return new


def snap_to_axes(P, segments, theta0, tol_deg):
    out = []
    for s in segments:
        d = s.angle - theta0
        k = np.round(d / (np.pi / 2))
        if abs(d - k * np.pi / 2) <= np.radians(tol_deg):
            out.append(_refit_with_direction(P, s, theta0 + k * np.pi / 2))
        else:
            out.append(s)
    return out


def _same_line(a, b, angle_tol, offset_tol):
    da = abs((a.angle - b.angle + np.pi / 2) % np.pi - np.pi / 2)
    if da > angle_tol:
        return False
    return abs(a.n @ (b.mid - a.mid)) <= offset_tol


def merge_collinear(P, segments, angle_tol_deg, offset_tol_m):
    """같은 직선 위(각도·오프셋 유사)의 선분을 하나로 병합 (문 틈 등 끊긴 벽 연결)."""
    segs = list(segments)
    angle_tol = np.radians(angle_tol_deg)
    changed = True
    while changed:
        changed = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i], segs[j]
                if a.kind != b.kind or not _same_line(a, b, angle_tol, offset_tol_m):
                    continue
                idx = np.concatenate([a.idx, b.idx])
                if a.snapped and b.snapped:
                    m = Segment(a.p0, a.p1, idx, a.kind, True)
                    m = _refit_with_direction(P, m, a.angle)
                else:
                    c, u = fit_line_pca(P[idx])
                    m = _segment_on_line(P, idx, c, u)
                    m.kind = a.kind
                segs[i] = m
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def classify_boundary(P, segments, tol_abs, tol_ratio):
    """볼록 껍질 경계 근처 선분 = 외곽 벽, 안쪽 선분 = 내부 물체."""
    hull = MultiPoint([tuple(p) for p in P]).convex_hull
    ring = hull.exterior
    tol = max(tol_abs, tol_ratio * np.sqrt(hull.area))
    for s in segments:
        d = np.mean([ring.distance(Point(*p)) for p in (s.p0, s.mid, s.p1)])
        s.kind = "wall" if d <= tol else "interior"
        s.meta["hull_dist_m"] = round(float(d), 4)
    return hull, tol
