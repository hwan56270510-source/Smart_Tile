# 비전 파트 (D435)

배수구(유가) 주변을 위에서 촬영해 mm 도면을 만들고, 타일 조각과 재단선을 계산합니다.

| mm 도면 | 조각 분할 | 타일별 재단선 |
|---|---|---|
| ![도면](docs/example_topview.png) | ![분할](docs/example_cut_plan.png) | ![재단선](docs/example_tiles.png) |

## 1. 설치

Windows 64비트와 Miniconda(또는 Anaconda)가 필요합니다. Anaconda Prompt에서:

```powershell
git clone https://github.com/hwan56270510-source/Smart_Tile.git
cd Smart_Tile\vision_d435
conda env create -f environment.yml
conda activate smarttile_vision
```

## 2. 카메라 없이 예제 실행

`virtual_DATA/`에 정답 치수를 아는 가상 장면이 들어 있습니다.

```powershell
python scripts/capture_d435.py --replay virtual_DATA/bare          # 자동 촬영 화면 (Esc 종료)
python scripts/make_topview.py virtual_DATA/mortar --out examples_out/mortar/topview
python scripts/plan_cuts.py examples_out/mortar --drain 155 155 --drop 5
```

마지막에 `조각 8개, 타일 4장`이 나오면 정상입니다.

## 3. D435로 실행

USB 3 포트를 권장합니다. USB 2에서도 1280×720, 10fps로 동작합니다. RealSense Viewer는 끄고 실행하세요.

```powershell
python scripts/capture_d435.py      # 촬영
python scripts/make_topview.py      # 가장 최근 촬영 → mm 도면
python scripts/plan_cuts.py         # 조각과 재단선
```

### 촬영

십자선을 배관 중심에 맞추면 자동으로 찍힙니다. 배관 인식, 깊이, 거리, 기울기, 중심, 흔들림, 선명도, 노출을
모두 통과한 상태가 0.4초 이어지면 통과한 프레임 10장을 모아 저장합니다.

- 키: Space = 바로 촬영, R = 다시, Esc = 종료
- 옵션: `--diameter 27`(배관 입구 안지름 실측값), `--manual`(Space 로만 촬영)
- 기준값: `config/capture.yaml`
- 원형 배관 입구를 찾습니다. 유가 덮개가 배관을 가리면 자동 촬영이 되지 않습니다.

`captures/<이름>_<날짜>_<시각>/` 에 저장됩니다.

| 파일 | 내용 |
|---|---|
| color.png | 가장 선명한 컬러 프레임 |
| depth.png | 같은 프레임의 깊이 (컬러에 정렬, 16비트, 단위는 meta 의 depth_unit_mm) |
| depth_median_mm.npy | 여러 프레임의 깊이 중앙값 [mm], 0 = 없음 |
| depth_raw_stack.npz | 정렬 전 원본 깊이 |
| meta.json | 카메라 내부값, 중심 오차, 기울기, 거리, 통과 여부, 사용한 설정 |

### mm 도면

- 외곽을 못 찾으면 `--click` 으로 모서리 4개를 직접 찍습니다.
- 출력: `topview/` 의 topview.png(치수), topview_raw.png, height.png, height_mm.npy, topview.json
- 좌표: 외곽의 앞왼쪽(사진의 아래 왼쪽) 모서리 = (0, 0), 오른쪽 +X, 뒤쪽 +Y, 기준면(외곽 윗면) 높이 = 0
- 카메라 기울기는 깊이로 구한 기준면에 맞춰 보정합니다.

### 조각과 재단선

- 유가 크기와 높이 차는 실측값을 넣는 것을 권장합니다: `--drain 150 150 --drop 5`
- 설정: `config/cutplan.yaml` (타일, 줄눈, 유가 크기, 높이 차, 타일 줄눈 위치). 유가 100×100은 가정값입니다.
- 출력: `cut/` 의 cut_plan.png, tiles.png, cut_plan.json, `paths/T1.json` ...
- `paths/` 는 XY 플로터로 넘기는 파일입니다. 타일 왼쪽 아래 = (0, 0), 단위 mm, 항상 `approved: false` 로 나옵니다.

## 4. 검증 상태

- 가상 데이터(정답 600 mm, 노이즈 없음): 외곽 601~604 mm, 높이 차 5.0 mm
- 조각 분할: 빈칸 600, 유가 150, 줄눈 0, 평면 → 337,500 mm², 8조각, 타일 4장 (계산값과 일치)
- 실제 D435: 목업 1장으로 동작만 확인했습니다. 반복 정밀도와 실제 재단 맞춤은 아직 검증하지 않았습니다.

## 5. 코드 구조

```text
scripts/   capture_d435.py (촬영) · make_topview.py (mm 도면) · plan_cuts.py (재단선)
src/smarttile_vision/
  camera.py       D435 / 파일 재생
  detect.py       배관 입구, 바닥면
  autocapture.py  촬영 판단·저장 (화면과 분리, UI 에서 그대로 사용)
  topview.py      외곽, 기준면, mm 도면, 높이
  cutplan.py      조각 분할, 펼치기, 원판 배치, 재단선
config/    capture.yaml · topview.yaml · cutplan.yaml
```
