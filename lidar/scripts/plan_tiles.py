"""도면 → 타일 배치, 온장/절단 수량, 절단 목록.

  python scripts/plan_tiles.py --session room1                  # room1 의 가장 최근 측정
  python scripts/plan_tiles.py --session room1 --grout 5 --wall-gap 5

입력: merge_map.py 가 만든 rooms/<측정 폴더>/map/map.geojson
출력: rooms/<측정 폴더>/tiles/tiles.png | .dxf | .json, cut_list.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shapely.geometry import shape  # noqa: E402

from smarttile_lidar.config import load_config  # noqa: E402
from smarttile_lidar.sessions import find_session  # noqa: E402
from smarttile_lidar.tile_grid import Planner, layout, quantities, tiling_region  # noqa: E402

REASON_KO = {"wall": "벽", "attached": "세면대", "pipe": "배관", "standing": "물체"}


def polys(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]


def load_map(folder):
    path = folder / "map" / "map.geojson"
    if not path.exists():
        raise SystemExit(f"도면이 없습니다: {path}\n먼저 python scripts/merge_map.py --session {folder.name}")
    feats = json.loads(path.read_text(encoding="utf-8"))["features"]
    room = next(shape(f["geometry"]) for f in feats if f["properties"]["layer"] == "room")
    obs = [shape(f["geometry"]) for f in feats if f["properties"]["layer"] == "obstacle"]
    types = [o["type"] for o in json.loads(
        (folder / "map" / "summary.json").read_text(encoding="utf-8"))["obstacles"]]
    return room, [{"type": t, "polygon": g} for t, g in zip(types, obs)]


def plot(path, room, obstacles, tiles, title):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, PathPatch
    from matplotlib.path import Path as MPath

    def draw(ax, g, **kw):
        for p in polys(g):
            rings = [p.exterior, *p.interiors]
            ax.add_patch(PathPatch(MPath.make_compound_path(
                *[MPath(np.asarray(r.coords), closed=True) for r in rings]), **kw))

    fig, ax = plt.subplots(figsize=(11, 9.5))
    draw(ax, room, fc="#8a8a8a", ec="k", lw=2)
    color = {"full": "#cfe8cf", "cut": "#ffd59a", "sliver": "#f28b82"}
    for t in tiles:
        k = "sliver" if t.get("sliver") else t["kind"]
        draw(ax, t["cell"], fc="none", ec="#999999", lw=0.6, ls=":")
        draw(ax, t["piece"], fc=color[k], ec="#444444", lw=0.8)
        x, y = t["piece"].representative_point().coords[0]
        ax.text(x, y, t["id"], ha="center", va="center", fontsize=10)
    for o in obstacles:
        draw(ax, o["polygon"], fc="#c0392b", ec="k", alpha=0.75)
    ax.legend(handles=[Patch(fc=color["full"], ec="k", label="full"),
                       Patch(fc=color["cut"], ec="k", label="cut"),
                       Patch(fc=color["sliver"], ec="k", label="thin cut"),
                       Patch(fc="#c0392b", ec="k", label="obstacle"),
                       Patch(fc="#8a8a8a", ec="k", label="joint / gap")],
              loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_dxf(path, room, obstacles, tiles):
    import ezdxf

    doc = ezdxf.new(setup=True)
    doc.units = ezdxf.units.MM
    for n, c in (("WALL", 7), ("OBSTACLE", 1), ("TILE_FULL", 3), ("TILE_CUT", 30), ("TILE_ID", 8)):
        doc.layers.add(n, color=c)
    msp = doc.modelspace()

    def add(g, layer):
        for p in polys(g):
            for r in (p.exterior, *p.interiors):
                msp.add_lwpolyline(list(r.coords)[:-1], close=True, dxfattribs={"layer": layer})

    add(room, "WALL")
    for o in obstacles:
        add(o["polygon"], "OBSTACLE")
    for t in tiles:
        add(t["piece"], "TILE_FULL" if t["kind"] == "full" else "TILE_CUT")
        x, y = t["piece"].representative_point().coords[0]
        msp.add_text(t["id"], height=25, dxfattribs={"layer": "TILE_ID", "insert": (x, y)})
    doc.saveas(path)


def main():
    ap = argparse.ArgumentParser(description="floor plan -> tile layout and quantities")
    ap.add_argument("--session", required=True)
    ap.add_argument("--config", default=str(ROOT / "config" / "tile.yaml"))
    ap.add_argument("--grout", type=float, help="줄눈 폭 [mm]")
    ap.add_argument("--wall-gap", type=float, help="벽과 타일 사이 간격 [mm]")
    ap.add_argument("--obstacle-gap", type=float, help="세면대·배관 둘레 간격 [mm]")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for k in ("grout", "wall_gap", "obstacle_gap"):
        if getattr(args, k) is not None:
            cfg["joint"][k] = getattr(args, k)
    if min(cfg["joint"].values()) < 0:
        raise SystemExit("줄눈과 간격은 0 이상이어야 합니다.")

    folder = find_session(args.session)
    print(f"측정 폴더: {folder}")
    room, obstacles = load_map(folder)
    region = tiling_region(room, [o["polygon"] for o in obstacles], cfg["joint"],
                           cfg["count"]["tolerance"])
    pl = Planner(region, cfg)
    best, tried = pl.search()
    tiles = layout(pl, best["ox"], best["oy"], obstacles)
    cuts = [t for t in tiles if t["kind"] == "cut"]
    q = quantities(len(tiles) - len(cuts), len(cuts), cfg)

    out = folder / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in cuts:
        cx, cy = t["cell"].bounds[:2]
        x0, y0, x1, y1 = t["piece"].bounds
        # 꼭짓점은 타일 왼쪽 아래 모서리를 (0, 0) 으로 한 좌표
        rings = [[[round(x - cx, 1), round(y - cy, 1)] for x, y in r.coords[:-1]]
                 for p in polys(t["piece"]) for r in (p.exterior, *p.interiors)]
        rows.append({"id": t["id"], "reason": t["reason"], "width_mm": round(x1 - x0),
                     "height_mm": round(y1 - y0), "narrowest_fit_mm": t["width"],
                     "thin": t["sliver"], "outline_mm": rings})
    with open(out / "cut_list.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["타일", "절단 이유", "가로(mm)", "세로(mm)", "얇은 조각"])
        for r in rows:
            w.writerow([r["id"], "+".join(REASON_KO[k] for k in r["reason"].split("+")),
                        r["width_mm"], r["height_mm"], "예" if r["thin"] else ""])
    ori = min(tiles, key=lambda t: t["cell"].bounds[:2])["cell"].bounds
    (out / "tiles.json").write_text(json.dumps(
        {"session": folder.name, "config": cfg, "quantities": q,
         "grid_origin_mm": [round(ori[0], 1), round(ori[1], 1)],
         "grid_pitch_mm": [pl.px, pl.py], "layouts_tried": len(tried),
         "room_area_m2": round(room.area / 1e6, 3), "tiling_area_m2": round(region.area / 1e6, 3),
         "cuts": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(out / "tiles.png", room, obstacles, tiles,
         f"{folder.name}: full {q['full']}, cut {q['cut']}, bring {q['recommended']} "
         f"| tile {pl.w}x{pl.h}, joint {cfg['joint']['grout']:g} mm")
    save_dxf(out / "tiles.dxf", room, obstacles, tiles)

    j = cfg["joint"]
    print(f"타일 {pl.w}x{pl.h}, 줄눈 {j['grout']:g}, 벽 간격 {j['wall_gap']:g}, "
          f"물체 간격 {j['obstacle_gap']:g} mm → 격자 간격 {pl.px:g} mm")
    print(f"배치 {len(tried)}가지 시험: 필요 타일 {min(r['total'] for r in tried)}~"
          f"{max(r['total'] for r in tried)}장, 얇은 조각 {min(r['sliver'] for r in tried)}~"
          f"{max(r['sliver'] for r in tried)}개")
    print(f"온장 {q['full']} + 절단 {q['cut']} = 최소 {q['minimum']}장 "
          f"(얇은 조각 {sum(t['sliver'] for t in cuts)}개)")
    print(f"권장 반입량 {q['recommended']}장 (여유 {cfg['count']['spare_ratio']:.0%}) "
          f"→ {q['boxes']}박스 ({q['delivered']}장)")
    print(f"저장: {out / 'tiles.png'} (+ tiles.dxf, tiles.json, cut_list.csv)")


if __name__ == "__main__":
    main()
