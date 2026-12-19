"""YDLIDAR X2L 연결 · 포트 검색."""

import math

from serial.tools import list_ports

# Silicon Labs CP210x USB-UART (X2L 변환보드)
CP210X_VID = 0x10C4
CP210X_PID = 0xEA60


def find_lidar_port():
    """CP210x 장치를 찾아 COM 포트 이름을 돌려준다. 없으면 None."""
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == CP210X_VID and p.pid == CP210X_PID:
            return p.device
    for p in ports:
        if "CP210" in (p.description or ""):
            return p.device
    return None


def describe_ports():
    lines = [f"  {p.device}: {p.description}" for p in list_ports.comports()]
    return "\n".join(lines) if lines else "  (연결된 시리얼 포트 없음)"


def open_lidar(port, cfg):
    """설정대로 SDK 를 초기화하고 스캔을 시작한 CYdLidar 객체를 돌려준다."""
    import ydlidar

    lc = cfg["lidar"]
    ydlidar.os_init()
    lidar = ydlidar.CYdLidar()
    lidar.setlidaropt(ydlidar.LidarPropSerialPort, port)
    lidar.setlidaropt(ydlidar.LidarPropSerialBaudrate, int(cfg["serial"]["baudrate"]))
    lidar.setlidaropt(ydlidar.LidarPropLidarType, ydlidar.TYPE_TRIANGLE)
    lidar.setlidaropt(ydlidar.LidarPropDeviceType, ydlidar.YDLIDAR_TYPE_SERIAL)
    lidar.setlidaropt(ydlidar.LidarPropScanFrequency, float(lc["scan_frequency_hz"]))
    lidar.setlidaropt(ydlidar.LidarPropSampleRate, int(lc["sample_rate_k"]))
    lidar.setlidaropt(ydlidar.LidarPropSingleChannel, bool(lc["single_channel"]))
    lidar.setlidaropt(ydlidar.LidarPropIntenstiy, bool(lc["intensity"]))
    lidar.setlidaropt(ydlidar.LidarPropSupportMotorDtrCtrl, bool(lc["motor_dtr_ctrl"]))
    lidar.setlidaropt(ydlidar.LidarPropMaxAngle, float(lc["max_angle_deg"]))
    lidar.setlidaropt(ydlidar.LidarPropMinAngle, float(lc["min_angle_deg"]))
    lidar.setlidaropt(ydlidar.LidarPropMaxRange, float(lc["max_range_m"]))
    lidar.setlidaropt(ydlidar.LidarPropMinRange, float(lc["min_range_m"]))

    if not lidar.initialize():
        raise RuntimeError(
            f"LiDAR 초기화 실패 ({port}). EaiLidarTest 가 포트를 잡고 있지 않은지, "
            f"전원/케이블을 확인하세요.\n현재 포트 목록:\n{describe_ports()}"
        )
    if not lidar.turnOn():
        lidar.disconnecting()
        raise RuntimeError("LiDAR 스캔 시작(turnOn) 실패")
    return lidar


def polar_to_xy(angle_rad, range_m, mirror_y):
    x = range_m * math.cos(angle_rad)
    y = range_m * math.sin(angle_rad)
    return x, (-y if mirror_y else y)
