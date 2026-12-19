"""DBSCAN 장애물 군집화."""

import numpy as np
from shapely import prepared
from shapely.geometry import Point
from sklearn.cluster import DBSCAN


def obstacle_candidates(P, candidate_idx, room, wall_margin_m):
    """방 안쪽(벽에서 wall_margin 이상 떨어진) 후보 점만 남긴다."""
    if room is None or len(candidate_idx) == 0:
        return np.array([], dtype=int)
    inner = room.buffer(-wall_margin_m)
    if inner.is_empty:
        return np.array([], dtype=int)
    prep = prepared.prep(inner)
    keep = [i for i in candidate_idx if prep.contains(Point(*P[i]))]
    return np.asarray(keep, dtype=int)


def cluster_points(Pc, eps_m, min_samples):
    if len(Pc) < min_samples:
        return np.full(len(Pc), -1)
    return DBSCAN(eps=eps_m, min_samples=min_samples).fit_predict(Pc)


def adaptive_eps(Pc, eps_m, eps_factor, angular_res_rad):
    """먼 점일수록 점 간격이 넓어지므로 eps 를 거리에 맞춰 키운다."""
    if len(Pc) == 0:
        return eps_m
    r = float(np.percentile(np.linalg.norm(Pc, axis=1), 90))
    return max(eps_m, eps_factor * r * angular_res_rad)
