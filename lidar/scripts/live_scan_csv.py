"""YDLIDAR X2L 실시간 표시 + 스캔 CSV 저장.

EaiLidarTest 를 종료한 뒤 smarttile_lidar 환경에서 실행한다.

기본 = 키 측정 모드: 화면은 계속 보이고, 키를 누를 때만 저장한다.
  python scripts/live_scan_csv.py --session room1

  Space / Enter : 현재 지점 측정 (기본 5초) → 끝나면 다음 지점(S1 → S2 → ...)으로
  Backspace     : 측정 중이면 취소, 대기 중이면 직전 지점으로 돌아가 다시 측정
  Esc / 창 닫기 : 종료
  (키는 그래프 창을 클릭한 상태에서 눌러야 한다)

  --point S3 : S3 부터 시작    --duration 10 : 지점당 10초    --delay 3 : 키 누르고 3초 뒤 시작

즉시 수집 모드: 실행하자마자 저장 (--no-plot 이면 항상 이 모드)
  python scripts/live_scan_csv.py --auto --session room1 --point S1 --duration 5

저장: rooms/<session>_<날짜>_<시각>/raw/<point>_<시각>.csv  (+ 같은 이름의 .meta.json)
실행할 때마다 새 폴더가 생긴다. 직전 측정에 지점을 추가하려면 --resume 을 붙인다.
"""

import argparse
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smarttile_lidar.config import load_config  # noqa: E402
from smarttile_lidar.lidar_device import (  # noqa: E402
    describe_ports, find_lidar_port, open_lidar, polar_to_xy,
)
from smarttile_lidar.scan_io import ScanCsvWriter  # noqa: E402
from smarttile_lidar.sessions import find_session, new_session, scan_files  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="YDLIDAR X2L live scan → CSV")
    ap.add_argument("--config", help="설정 YAML 경로 (기본: config/lidar.yaml)")
    ap.add_argument("--port", help="COM 포트 (기본: 설정값, auto 면 자동 검색)")
    ap.add_argument("--session", default="scan",
                    help="공간 이름. rooms/<이름>_<날짜>_<시각>/ 폴더가 새로 생긴다")
    ap.add_argument("--resume", action="store_true",
                    help="새 폴더 대신 이 이름의 가장 최근 폴더에 이어서 저장")
    ap.add_argument("--point", default="", help="측정 지점 라벨 (예: S1)")
    ap.add_argument("--duration", type=float, help="지점당 수집 시간 [s]. --auto 에서 0 = 수동 종료")
    ap.add_argument("--auto", action="store_true", help="키 입력 없이 실행 즉시 수집")
    ap.add_argument("--delay", type=float, default=0.0,
                    help="키를 누른 뒤 측정 시작까지 대기 [s] (비켜설 시간)")
    ap.add_argument("--no-plot", action="store_true", help="실시간 그래프 없이 수집")
    ap.add_argument("--note", default="", help="메타데이터에 남길 메모")
    return ap.parse_args()


def build_output_path(folder, point):
    return folder / "raw" / f"{point or 'scan'}_{datetime.now():%Y%m%d_%H%M%S}.csv"


def resolve_port(cfg, cli_port):
    port = cli_port or str(cfg["serial"]["port"])
    if port.lower() != "auto":
        return port
    found = find_lidar_port()
    if not found:
        raise RuntimeError(
            "CP210x(LiDAR) 포트를 찾지 못했습니다. USB 연결과 드라이버를 확인하거나 "
            f"--port 로 직접 지정하세요.\n현재 포트 목록:\n{describe_ports()}"
        )
    return found


class LivePlot:
    def __init__(self, plot_range, title):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.keys = []
        # matplotlib 기본 단축키(q=닫기, backspace=뒤로 등)가 측정 키와 겹치지 않게 해제
        for name in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[name] = []
        plt.ion()
        self.fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_title(title)
        ax.set_xlabel("X (m)  - sensor front")
        ax.set_ylabel("Y (m)  - sensor left (+)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-plot_range, plot_range)
        ax.set_ylim(-plot_range, plot_range)
        ax.grid(True, alpha=0.35)
        ax.scatter([0], [0], c="red", s=25, label="LiDAR")
        ax.annotate("", xy=(0.5, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="red"))
        self.points = ax.scatter([], [], s=6, c="#00a6d6")
        self.status = ax.text(0.02, 0.98, "Waiting for scan...",
                              transform=ax.transAxes, va="top", family="monospace")
        ax.legend(loc="upper right")
        self.banner = ax.text(0.5, 0.02, "", transform=ax.transAxes, ha="center",
                              va="bottom", fontsize=13, weight="bold", color="white",
                              bbox=dict(boxstyle="round", fc="#555555", ec="none"))
        self.banner.set_visible(False)
        self.fig.canvas.mpl_connect("key_press_event", lambda e: self.keys.append(e.key))
        self.fig.tight_layout()

    def pop_key(self):
        return self.keys.pop(0) if self.keys else None

    def set_banner(self, text, color):
        self.banner.set_text(text)
        self.banner.get_bbox_patch().set_facecolor(color)
        self.banner.set_visible(True)

    def alive(self):
        return self.plt.fignum_exists(self.fig.number)

    def update(self, xy, text):
        if xy:
            self.points.set_offsets(xy)
        self.status.set_text(text)
        self.fig.canvas.draw_idle()
        self.plt.pause(0.001)

    def idle(self):
        self.plt.pause(0.01)

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)


def next_point(label):
    """S1 → S2, P09 → P10, 숫자가 없으면 뒤에 2 를 붙인다."""
    m = re.search(r"(\d+)$", label)
    if not m:
        return label + "2"
    n = m.group(1)
    return label[:m.start()] + str(int(n) + 1).zfill(len(n))


class ScanReader:
    """SDK 스캔 1회전을 읽어 거리 필터와 좌표 변환까지 한다."""

    def __init__(self, lidar, cfg):
        import ydlidar

        self.lidar = lidar
        self.scan = ydlidar.LaserScan()
        self.mirror_y = bool(cfg["coordinates"]["mirror_y"])
        self.fmin = float(cfg["filter"]["min_range_m"])
        self.fmax = float(cfg["filter"]["max_range_m"])
        self.prev_stamp = None
        self.freq_hz = 0.0

    def read(self):
        """(timestamp, stamp, n_raw, freq_hz, pts) 또는 수신 실패 시 None."""
        scan = self.scan
        if not self.lidar.doProcessSimple(scan):
            return None
        timestamp = datetime.now().isoformat(timespec="milliseconds")
        n_raw = len(scan.points)
        pts = []
        for p in scan.points:
            a, r = float(p.angle), float(p.range)
            if not (math.isfinite(a) and math.isfinite(r)):
                continue
            if not self.fmin <= r <= self.fmax:
                continue
            x, y = polar_to_xy(a, r, self.mirror_y)
            pts.append((a, r, x, y))

        # SDK 가 scan.scanFreq 를 채우지 않으므로(항상 0) 스캔 간 stamp 차이로 계산.
        # stamp 의 절대값은 장치 기준이라 의미 없고, 차이만 유효하다.
        stamp = int(scan.stamp)
        if self.prev_stamp is not None and stamp > self.prev_stamp:
            inst = 1e9 / (stamp - self.prev_stamp)
            self.freq_hz = inst if self.freq_hz == 0.0 else 0.8 * self.freq_hz + 0.2 * inst
        self.prev_stamp = stamp
        return timestamp, stamp, n_raw, self.freq_hz, pts


class Capture:
    """한 지점의 측정. 첫 스캔이 들어온 때부터 duration 초 동안 CSV 에 기록한다."""

    STALL_S = 5.0  # 이 시간 동안 스캔이 하나도 안 들어오면 중단

    def __init__(self, cfg, port, folder, point, note, duration):
        self.point, self.duration = point, duration
        self.path = build_output_path(folder, point)
        self.writer = ScanCsvWriter(self.path, {
            "created": datetime.now().isoformat(timespec="seconds"),
            "port": port, "session": folder.name, "point": point, "note": note,
            "duration_s_requested": duration, "config": cfg,
        })
        self.t_start = None
        self.t_last = time.monotonic()
        self.fail_count = 0

    @property
    def elapsed(self):
        return time.monotonic() - self.t_start if self.t_start else 0.0

    @property
    def done(self):
        return self.duration > 0 and self.elapsed >= self.duration

    @property
    def stalled(self):
        return time.monotonic() - self.t_last > self.STALL_S

    def add(self, data):
        if data is None:
            self.fail_count += 1
            return
        timestamp, stamp, n_raw, freq_hz, pts = data
        if not pts:
            return
        self.t_last = time.monotonic()
        if self.t_start is None:
            self.t_start = self.t_last
        self.writer.write_scan(self.writer.scan_count, timestamp, stamp, n_raw, freq_hz, pts)

    def finish(self, complete=True):
        w = self.writer
        w.close({"duration_s_actual": round(self.elapsed, 2), "complete": complete,
                 "doProcessSimple_failures": self.fail_count})
        if not complete:
            # generate_map.py 가 '<point>*.csv' 최신 파일로 고르지 않도록 이름을 바꾼다
            for p in (w.path, w.meta_path):
                p.rename(p.with_name("incomplete_" + p.name))
            print(f"[{self.point}] 측정 중단 → incomplete_{w.path.name} (도면에는 쓰이지 않음)")
            return
        st = w.meta["stats"]
        print(f"[{self.point}] CSV 저장 완료: {w.path}")
        print(f"  스캔 {st['scans']}개, {self.elapsed:.1f}s, "
              f"스캔당 유효점 평균 {st['valid_points_per_scan_mean']} "
              f"(min {st['valid_points_per_scan_min']}, max {st['valid_points_per_scan_max']}), "
              f"수신 실패 {self.fail_count}회")


def status_text(data, extra=""):
    _, _, n_raw, freq_hz, pts = data
    return f"pts {len(pts):4d}/{n_raw:4d} | {freq_hz:4.1f} Hz{extra}"


def run_auto(reader, plot, new_capture, point, duration, is_ok):
    """실행 즉시 한 지점을 수집한다."""
    cap = new_capture(point, duration)
    try:
        while is_ok() and not cap.done and not (plot and not plot.alive()):
            data = reader.read()
            cap.add(data)
            if plot and data:
                plot.update([p[2:] for p in data[4]],
                            status_text(data, f" | {cap.elapsed:5.1f}s"))
            elif plot:
                plot.idle()
    finally:
        # 시간을 정하지 않은 수집은 사용자가 끄는 것이 정상 종료다
        cap.finish(complete=cap.writer.scan_count > 0 and (duration <= 0 or cap.done))


def run_keys(reader, plot, new_capture, point, duration, delay, is_ok):
    """키를 누를 때마다 한 지점씩 수집한다."""
    cap = None       # 진행 중인 측정
    t_arm = None     # 키를 누른 시각 (delay 대기 중)
    previous = None  # 직전에 끝낸 지점
    saved = []
    try:
        while is_ok() and plot.alive():
            key = plot.pop_key()
            if key == "escape":
                break
            if key in (" ", "space", "enter") and cap is None and t_arm is None:
                t_arm = time.monotonic()
            elif key == "backspace":
                if cap:
                    cap.finish(complete=False)
                    cap = None
                elif t_arm is not None:
                    t_arm = None
                elif previous:
                    point, previous = previous, None
                    print(f"[{point}] 다시 측정합니다. Space 를 누르세요.")

            if t_arm is not None and time.monotonic() - t_arm >= delay:
                t_arm = None
                cap = new_capture(point, duration)
                print(f"[{point}] 측정 시작 - 센서를 움직이지 마세요")

            data = reader.read()
            if cap:
                cap.add(data)
                if cap.done:
                    cap.finish()
                    saved.append(point)
                    previous, point = point, next_point(point)
                    cap = None
                    print(f"  → 센서를 {point} 위치로 옮긴 뒤 Space (끝내려면 Esc)")
                elif cap.stalled:
                    print("스캔이 들어오지 않습니다. 케이블과 전원을 확인하세요.")
                    cap.finish(complete=False)
                    cap = None

            if cap:
                plot.set_banner(f"REC {point}  {cap.elapsed:.1f} / {duration:.0f} s  - DO NOT MOVE",
                                "#c0392b")
            elif t_arm is not None:
                plot.set_banner(f"{point} starts in {delay - (time.monotonic() - t_arm):.0f} s",
                                "#d68910")
            else:
                last = f"{previous} saved.  " if previous else ""
                plot.set_banner(f"{last}Next: {point}  [Space] measure", "#1e8449")
            if data:
                plot.update([p[2:] for p in data[4]], status_text(
                    data, "\n[Space] measure  [Backspace] redo/cancel  [Esc] quit"))
            else:
                plot.idle()
    finally:
        if cap:
            cap.finish(complete=False)
        print(f"저장한 지점: {', '.join(dict.fromkeys(saved)) or '없음'}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    auto = args.auto or args.no_plot
    folder = find_session(args.session) if args.resume else new_session(args.session)
    if auto:
        point = args.point
        duration = args.duration if args.duration is not None else float(
            cfg["capture"]["default_duration_s"])
    else:
        done = list(scan_files(folder))
        point = args.point or (
            next_point(max(done, key=lambda p: (len(p), p))) if done else "S1")
        duration = args.duration if args.duration is not None else float(
            cfg["capture"]["key_duration_s"])
        if duration <= 0:
            raise SystemExit("키 측정 모드에서는 --duration 이 0보다 커야 합니다.")

    port = resolve_port(cfg, args.port)

    import ydlidar  # SDK 는 실제 수집 시에만 필요

    def new_capture(pt, dur):
        return Capture(cfg, port, folder, pt, args.note, dur)

    lidar = open_lidar(port, cfg)
    plot = None
    try:
        print(f"스캔 시작: {port} @ {cfg['serial']['baudrate']} baud")
        if not args.no_plot:
            plot = LivePlot(float(cfg["capture"]["plot_range_m"]),
                            f"YDLIDAR X2L  {folder.name}")
        reader = ScanReader(lidar, cfg)
        if auto:
            print(f"{duration:.1f}초 수집 후 자동 종료합니다." if duration > 0
                  else "종료: 그래프 창 닫기 또는 Ctrl+C")
            run_auto(reader, plot, new_capture, point, duration, ydlidar.os_isOk)
        else:
            print(f"저장 폴더: {folder}")
            print(f"그래프 창을 클릭하고 Space 를 누르면 {point} 를 {duration:.0f}초 측정합니다.")
            run_keys(reader, plot, new_capture, point, duration, args.delay, ydlidar.os_isOk)
    except KeyboardInterrupt:
        print("사용자 요청으로 종료합니다.")
    finally:
        lidar.turnOff()
        lidar.disconnecting()
        if plot:
            plot.close()


if __name__ == "__main__":
    main()
