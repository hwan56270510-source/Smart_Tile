"""도면 생성 단계별 시각화."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon


def _patch(ax, poly, **kw):
    geoms = poly.geoms if hasattr(poly, "geoms") else [poly]
    for g in geoms:
        if g.is_empty:
            continue
        ax.add_patch(MplPolygon(np.asarray(g.exterior.coords), closed=True, **kw))
        for hole in g.interiors:
            ax.add_patch(MplPolygon(np.asarray(hole.coords), closed=True,
                                    facecolor="white", edgecolor=kw.get("edgecolor", "k"),
                                    linewidth=kw.get("linewidth", 1)))


def plot_pipeline(path, raw_xy, P, segments, hull, room, obstacles, cand_xy, labels,
                  room_mm, obstacles_mm, tileable_mm, sensor_mm, title, show=False):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))

    # 1) 필터 결과
    ax = axes[0]
    ax.scatter(raw_xy[:, 0], raw_xy[:, 1], s=1, c="#c8c8c8", label=f"raw ({len(raw_xy)})")
    ax.scatter(P[:, 0], P[:, 1], s=4, c="#1f77b4", label=f"median filtered ({len(P)})")
    ax.scatter([0], [0], c="red", s=30, marker="^", label="LiDAR")
    ax.set_title("1. Range filter + per-angle median (sensor frame, m)")

    # 2) 벽 · 장애물 검출
    ax = axes[1]
    ax.scatter(P[:, 0], P[:, 1], s=2, c="#bbbbbb")
    hx, hy = hull.exterior.xy
    ax.plot(hx, hy, "--", c="#999999", lw=0.8, label="convex hull")
    if room is not None:
        rx, ry = room.exterior.xy
        ax.plot(rx, ry, c="k", lw=1, alpha=0.5, label="room polygon")
    for s in segments:
        c = "#2ca02c" if s.kind == "wall" else "#ff7f0e"
        ax.plot([s.p0[0], s.p1[0]], [s.p0[1], s.p1[1]], c=c, lw=3)
    ax.plot([], [], c="#2ca02c", lw=3, label="wall segment (RANSAC)")
    ax.plot([], [], c="#ff7f0e", lw=3, label="interior segment")
    if len(cand_xy):
        for lab in sorted(set(labels)):
            m = labels == lab
            ax.scatter(cand_xy[m, 0], cand_xy[m, 1], s=10,
                       c="k" if lab == -1 else f"C{(lab + 3) % 10}", marker="x" if lab == -1 else "o")
    for o in obstacles:
        _patch(ax, o["polygon"], facecolor="none", edgecolor="red", linewidth=1.2)
    ax.scatter([0], [0], c="red", s=30, marker="^")
    ax.set_title("2. RANSAC walls / DBSCAN obstacles (sensor frame, m)")

    for ax in axes[:2]:
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)

    # 3) 최종 도면 (방 좌표계, mm)
    ax = axes[2]
    _patch(ax, room_mm, facecolor="#eef2f7", edgecolor="k", linewidth=2)
    _patch(ax, tileable_mm, facecolor="#d9f0d3", edgecolor="none")
    for o in obstacles_mm:
        _patch(ax, o, facecolor="#f4b6b6", edgecolor="#c0392b", linewidth=1.2, hatch="///")
    ax.scatter([sensor_mm.x], [sensor_mm.y], c="red", s=40, marker="^", zorder=5)
    c = np.asarray(room_mm.exterior.coords)
    cen = np.asarray(room_mm.centroid.coords[0])
    for i in range(len(c) - 1):
        a, b = c[i], c[i + 1]
        L = np.hypot(*(b - a))
        if L < 1:
            continue
        m = (a + b) / 2
        out = m - cen
        out = out / max(np.hypot(*out), 1e-9)
        ax.annotate(f"{L:.0f}", m + out * 0.06 * np.ptp(c, axis=0).max(),
                    ha="center", va="center", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.15)
    ax.grid(alpha=0.3)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title("3. Floor plan (room frame, mm)")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
