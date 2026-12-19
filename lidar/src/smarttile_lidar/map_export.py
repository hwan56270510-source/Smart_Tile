"""도면 저장: GeoJSON / DXF (mm 단위), 요약 JSON."""

import json

from shapely.geometry import mapping


def save_geojson(path, room_mm, obstacles_mm, tileable_mm, sensor_mm, props=None):
    feats = [
        {"type": "Feature", "properties": {"layer": "room"}, "geometry": mapping(room_mm)},
        {"type": "Feature", "properties": {"layer": "tileable"}, "geometry": mapping(tileable_mm)},
        {"type": "Feature", "properties": {"layer": "sensor"}, "geometry": mapping(sensor_mm)},
    ]
    for i, o in enumerate(obstacles_mm):
        feats.append({"type": "Feature", "properties": {"layer": "obstacle", "id": i},
                      "geometry": mapping(o)})
    fc = {"type": "FeatureCollection", "properties": {"units": "mm", **(props or {})},
          "features": feats}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f, ensure_ascii=False, indent=1)


def _polys(g):
    if g.is_empty:
        return []
    return list(g.geoms) if hasattr(g, "geoms") else [g]


def save_dxf(path, room_mm, obstacles_mm, sensor_mm, points_mm=None):
    import ezdxf

    doc = ezdxf.new(setup=True)
    doc.units = ezdxf.units.MM
    for name, color in (("WALL", 7), ("OBSTACLE", 1), ("SENSOR", 3), ("SCAN_POINTS", 8)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()
    for p in _polys(room_mm):
        msp.add_lwpolyline(list(p.exterior.coords), close=True, dxfattribs={"layer": "WALL"})
    for o in obstacles_mm:
        for p in _polys(o):
            msp.add_lwpolyline(list(p.exterior.coords), close=True,
                               dxfattribs={"layer": "OBSTACLE"})
    msp.add_circle((sensor_mm.x, sensor_mm.y), radius=20, dxfattribs={"layer": "SENSOR"})
    if points_mm is not None:
        for x, y in points_mm:
            msp.add_point((float(x), float(y)), dxfattribs={"layer": "SCAN_POINTS"})
    doc.saveas(path)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
