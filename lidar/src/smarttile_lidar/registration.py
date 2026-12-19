"""여러 지점 스캔 정합: 격자 상관으로 초기값 → 2D point-to-line ICP → 전체 동시 보정.

모든 지점에서 센서가 대략 같은 방향을 향한다고 가정한다(±max_rot_deg).
회전 1 + 이동 2 자유도만 풀면 되므로 3D 용 Open3D ICP 대신 직접 푼다.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree


def apply_pose(pose, P):
    """pose = (x, y, θ): 센서 좌표 → 기준 좌표."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return P @ np.array([[c, s], [-s, c]]) + np.asarray(pose[:2])


def voxel_downsample(P, size):
    """가까운 벽에 점이 몰리는 것을 없앤다 (칸마다 평균 1점)."""
    _, inv = np.unique(np.floor(P / size).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    return np.column_stack([np.bincount(inv, P[:, k]) / n for k in range(2)])


def point_normals(P, k=8):
    """이웃 점 PCA 법선과 직선성(0~1)."""
    _, nb = cKDTree(P).query(P, k=min(k, len(P)))
    Q = P[nb] - P[nb].mean(axis=1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    return v[:, :, 0], 1.0 - w[:, 0] / np.maximum(w[:, 1], 1e-12)


def correlate_initial(target, source, max_rot_deg=12, cell=0.02):
    """회전을 조금씩 바꿔 가며 점유 격자의 상관이 가장 큰 이동을 찾는다."""
    def grid(P):
        ij = np.round(P / cell).astype(int)
        lo = ij.min(axis=0) - 3
        g = np.zeros(ij.max(axis=0) - lo + 4)
        g[tuple((ij - lo).T)] = 1.0
        return gaussian_filter(g, 1.0), lo

    gt, lt = grid(target)
    best = (-1.0, None)
    for deg in np.arange(-max_rot_deg, max_rot_deg + 0.1, 1.0):
        th = np.radians(deg)
        gs, ls = grid(apply_pose((0, 0, th), source))
        corr = fftconvolve(gt, gs[::-1, ::-1])
        k = np.unravel_index(np.argmax(corr), corr.shape)
        if corr[k] > best[0]:
            t = (np.array(k) - (np.array(gs.shape) - 1) + lt - ls) * cell
            best = (corr[k], np.array([t[0], t[1], th]))
    return best[1]


def icp_point_to_line(target, source, pose, max_dist=(0.10, 0.06, 0.04, 0.03), iters=15):
    n, lin = point_normals(target)
    tree = cKDTree(target)
    pose = np.array(pose, float)
    for md in max_dist:
        for _ in range(iters):
            S = apply_pose(pose, source)
            d, j = tree.query(S, distance_upper_bound=md)
            m = np.isfinite(d)
            m[m] &= lin[j[m]] > 0.9           # 벽처럼 곧은 곳만 사용
            if m.sum() < 10:
                raise RuntimeError("ICP 대응점 부족: 스캔끼리 겹치는 벽이 없습니다.")
            N, R = n[j[m]], S[m] - pose[:2]
            e = np.einsum("ij,ij->i", N, target[j[m]] - S[m])
            w = 1.0 / np.maximum(1.0, np.abs(e) / 0.01)   # Huber
            A = np.column_stack([N, N[:, 1] * R[:, 0] - N[:, 0] * R[:, 1]])
            dx = np.linalg.lstsq(A * w[:, None] ** .5, e * w ** .5, rcond=None)[0]
            pose += dx
            if np.abs(dx).max() < 1e-6:
                break
    return pose


def overlap_residual(target, source, max_dist=0.05):
    """겹치는 점의 직선까지 거리 |e| [m] 과 겹침 비율."""
    n, lin = point_normals(target)
    d, j = cKDTree(target).query(source, distance_upper_bound=max_dist)
    m = np.isfinite(d)
    m[m] &= lin[j[m]] > 0.9
    return np.abs(np.einsum("ij,ij->i", n[j[m]], target[j[m]] - source[m])), float(m.mean())


def register_scans(scans, max_rot_deg=12, voxel=0.01, rounds=10):
    """scans: [(N,2)]. 첫 스캔 좌표계 기준 pose 목록과 스캔별 정합 통계를 돌려준다."""
    D = [voxel_downsample(P, voxel) for P in scans]
    poses = [np.zeros(3)]
    for i in range(1, len(D)):
        ref = np.vstack([apply_pose(p, q) for p, q in zip(poses, D)])
        poses.append(icp_point_to_line(ref, D[i], correlate_initial(ref, D[i], max_rot_deg)))
    for _ in range(rounds if len(D) > 2 else 0):   # 각 스캔을 나머지 전체에 다시 맞춤
        for i in range(1, len(D)):
            ref = np.vstack([apply_pose(poses[k], D[k]) for k in range(len(D)) if k != i])
            poses[i] = icp_point_to_line(ref, D[i], poses[i], max_dist=(0.03,))
    stats = []
    for i in range(len(D)):
        others = [apply_pose(poses[k], D[k]) for k in range(len(D)) if k != i]
        if not others:
            break
        e, ov = overlap_residual(np.vstack(others), apply_pose(poses[i], D[i]))
        stats.append({"residual_median_mm": round(float(np.median(e)) * 1000, 1),
                      "residual_p90_mm": round(float(np.percentile(e, 90)) * 1000, 1),
                      "overlap_ratio": round(ov, 2)})
    return poses, stats
