"""벽 선분 → 닫힌 바닥 폴리곤, 장애물 차집합, 방 좌표계 변환."""

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point
from shapely.ops import polygonize, unary_union


def room_polygon(wall_segments, sensor_xy=(0.0, 0.0), extend_m=None):
    """외곽 벽 선분을 연장·교차시켜 polygonize 하고, 센서를 포함하는 면을 방으로 고른다.

    볼록(사각형 등) 공간을 가정한다. 실패하면 벽 점의 최소 회전 사각형으로 대체.
    반환: (Polygon, method 문자열)
    """
    if len(wall_segments) < 3:
        return None, "insufficient_walls"
    pts = np.vstack([np.vstack([s.p0, s.p1]) for s in wall_segments])
    if extend_m is None:
        extend_m = float(np.ptp(pts, axis=0).max())
    lines = [LineString([s.p0 - s.u * extend_m, s.p1 + s.u * extend_m])
             for s in wall_segments]
    faces = list(polygonize(unary_union(lines)))
    sensor = Point(*sensor_xy)
    inside = [f for f in faces if f.contains(sensor)]
    if inside:
        return inside[0], "polygonize"
    if faces:
        return max(faces, key=lambda f: f.area), "polygonize_largest"
    return MultiPoint([tuple(p) for p in pts]).minimum_rotated_rectangle, "min_rect"


def obstacle_polygons(P, labels, room, buffer_m, min_area_m2):
    obs = []
    for lab in sorted(set(labels) - {-1}):
        cluster = P[labels == lab]
        poly = MultiPoint([tuple(p) for p in cluster]).convex_hull.buffer(buffer_m)
        poly = poly.intersection(room)
        if poly.is_empty or poly.area < min_area_m2:
            continue
        obs.append({"label": int(lab), "n_points": int(len(cluster)), "polygon": poly})
    return obs


def room_frame_transform(room, theta0_rad):
    """센서 좌표계 → 방 좌표계 (주 방향을 X축에 맞추고 방 최소 꼭짓점을 원점으로).

    반환: geom → geom 함수, 변환 파라미터 dict
    """
    rot_deg = -np.degrees(theta0_rad)
    r = affinity.rotate(room, rot_deg, origin=(0, 0))
    minx, miny = r.bounds[0], r.bounds[1]

    def tf(g):
        return affinity.translate(affinity.rotate(g, rot_deg, origin=(0, 0)), -minx, -miny)

    return tf, {"rotate_deg": round(rot_deg, 3), "translate_m": [round(-minx, 4), round(-miny, 4)]}


def scale_to_mm(g):
    return affinity.scale(g, 1000.0, 1000.0, origin=(0, 0))


def edge_lengths(poly):
    c = np.asarray(poly.exterior.coords)
    return [float(np.hypot(*(c[i + 1] - c[i]))) for i in range(len(c) - 1)]
