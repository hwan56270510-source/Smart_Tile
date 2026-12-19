# LiDAR 파트

2D LiDAR(YDLIDAR X2L)로 방을 여러 지점에서 스캔해 평면도(mm)를 만들고, 타일 배치와 온장·절단 수량을 계산합니다.

| 평면도 | 타일 배치 |
|---|---|
| ![평면도](docs/example_map.png) | ![타일 배치](docs/example_tiles.png) |

## 1. 설치

Windows 10/11 64비트와 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)(또는 Anaconda), [Git](https://git-scm.com/download/win)이 필요합니다.
Anaconda Prompt에서:

```powershell
git clone https://github.com/hwan56270510-source/Smart_Tile.git
cd Smart_Tile\lidar
conda env create -f environment.yml
conda activate smarttile_lidar
```

`smarttile_lidar` 환경이 이미 있으면 `conda env create -f environment.yml -n 다른이름` 으로 만듭니다.
LiDAR SDK는 `wheels/`에 들어 있어 함께 설치됩니다. 컴파일러는 필요 없습니다.

## 2. 센서 없이 예제 실행

저장소에 화장실 모형 측정(`room02`, 3개 지점)이 들어 있습니다.

```powershell
python scripts/merge_map.py --session room02
python scripts/plan_tiles.py --session room02
```

아래처럼 나오면 정상입니다. 결과는 `rooms\room02_20261219_011455\`의 `map`, `tiles` 폴더에 생깁니다.

```text
[3] 방 평균 치수 1477 x 1225 mm, ...
온장 9 + 절단 16 = 최소 25장 (얇은 조각 0개)
```

## 3. 센서로 측정

**준비**
1. USB 드라이버 설치: [Silicon Labs CP210x VCP](https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers)
2. X2L을 USB로 연결합니다. 포트는 자동으로 찾습니다. 못 찾으면 `--port COM3`처럼 지정하세요.
3. 제조사 뷰어(EaiLidarTest)를 켜 두었다면 완전히 종료합니다.

**실행**

```powershell
python scripts/live_scan_csv.py --session room1    # 측정
python scripts/merge_map.py --session room1        # 평면도
python scripts/plan_tiles.py --session room1       # 타일 배치와 수량
```

그래프 창을 클릭한 상태에서 키를 누릅니다.

| 키 | 동작 |
|---|---|
| Space / Enter | 현재 지점을 5초 측정하고 저장, 다음 지점(S1 → S2 → ...)으로 |
| Backspace | 측정 중이면 취소, 대기 중이면 직전 지점을 다시 측정 |
| Esc | 종료 |

- 실행할 때마다 새 폴더가 생깁니다. 직전 측정에 지점을 추가하려면 `--resume`을 붙입니다.
- `--duration 10`: 지점당 10초, `--delay 3`: 키를 누르고 3초 뒤 시작, `--point S3`: S3부터 시작

**측정 요령**
- 3~4개 지점에서, 센서를 모두 같은 방향(±12° 이내)으로 놓고 측정합니다. 정면(0°)은 모터가 있는 쪽입니다.
- 센서는 벽과 물체에서 12cm 이상 떨어뜨리고, 진동으로 움직이지 않게 고정합니다.
- 직사각형 방을 기준으로 만들었습니다. L자 방은 검증하지 않았습니다.
- 벽은 센서 스캔 높이보다 높아야 합니다. 유리, 거울, 검은색, 광택 면은 측정이 잘 안 될 수 있습니다.
- `정합이 불안정합니다`가 나오면 다시 측정하세요.

## 4. 결과 파일

`--session room1`은 가장 최근 `room1` 측정을 씁니다. 예전 측정은 폴더 이름 전체를 넣습니다.

```text
rooms/room1_20261220_143005/
  raw/     원본 스캔 CSV (지우면 복구 불가)
  map/     map.png, map.dxf, map.geojson, summary.json
  tiles/   tiles.png, tiles.dxf, tiles.json, cut_list.csv
```

- 좌표: 단위 mm, 네 벽의 평균 위치로 만든 사각형의 왼쪽 아래가 (0, 0)
- 절단 한 칸은 새 타일 1장으로 셉니다(자투리 재사용 안 함).
- 세면대 홈과 배관 구멍 모양은 `cut_list.csv`가 아니라 `tiles.png`, `tiles.dxf`에서 봅니다.
- 실측 치수와의 오차 평가는 아직 하지 않았습니다. 절단 치수는 참고용입니다.

## 5. 설정

| 파일 | 내용 |
|---|---|
| [config/tile.yaml](config/tile.yaml) | 타일 크기, 줄눈, 벽·물체 간격, 여유율, 박스당 수량 |
| [config/lidar.yaml](config/lidar.yaml) | 포트, 측정 시간, 거리 범위, 좌우 방향 |
| [config/map.yaml](config/map.yaml) | 필터, 정합, 물체 인식 조건 |

줄눈은 명령에서 바로 바꿀 수도 있습니다: `python scripts/plan_tiles.py --session room1 --grout 5 --wall-gap 5`

## 6. 문제 해결

- **포트를 찾지 못함:** 드라이버 설치와 USB 케이블(데이터 전송용인지)을 확인합니다.
- **`Failed to start the lidar`:** 원본 YDLidar-SDK의 Windows 문제입니다. 다른 곳에서 받은 `ydlidar`가 설치되어 있으면 `python -m pip install --force-reinstall --no-deps wheels/ydlidar-1.2.4-cp310-cp310-win_amd64.whl` 로 다시 설치합니다.
- **`wheels/`의 SDK:** [YDLidar-SDK](https://github.com/YDLIDAR/YDLidar-SDK) 커밋 `e008f32`에 [patches/](patches/)의 수정을 적용해 빌드했습니다(Python 3.10, Windows 64비트 전용). 라이선스는 [wheels/YDLidar-SDK_LICENSE.txt](wheels/YDLidar-SDK_LICENSE.txt)에 있습니다.
