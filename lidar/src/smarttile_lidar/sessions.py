"""측정 폴더 관리: rooms/<이름>_<YYYYmmdd_HHMMSS>/{raw,map,tiles}.

한 번의 측정에 대한 원본과 결과가 모두 한 폴더에 있으므로, 필요 없으면 폴더째 지우면 된다.
"""

import re
from datetime import datetime

from . import PROJECT_ROOT

ROOMS_DIR = PROJECT_ROOT / "rooms"


def _check(name):
    if not name or re.search(r'[\\/:*?"<>|]', name) or name.strip(" .") != name:
        raise SystemExit(f"폴더 이름으로 쓸 수 없는 이름입니다: {name!r}")


def scan_files(folder):
    """{지점: 최신 CSV}. 중단된 측정(incomplete_)은 제외."""
    latest = {}
    for f in sorted((folder / "raw").glob("*.csv"), key=lambda p: p.stem[-15:]):
        if not f.name.startswith("incomplete_"):
            latest[f.stem[:-16]] = f      # <지점>_YYYYmmdd_HHMMSS
    return latest


def new_session(name):
    """새 측정 폴더 경로 (실제 폴더는 첫 저장 때 만들어진다)."""
    _check(name)
    return ROOMS_DIR / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"


def find_session(name):
    """폴더 전체 이름이면 그 폴더, 'room1' 처럼 짧은 이름이면 스캔이 있는 가장 최근 폴더."""
    _check(name)
    if (ROOMS_DIR / name).is_dir():
        return ROOMS_DIR / name
    pat = re.compile(re.escape(name) + r"_\d{8}_\d{6}", re.IGNORECASE)
    dirs = [d for d in ROOMS_DIR.glob("*") if d.is_dir() and pat.fullmatch(d.name)]
    found = sorted((d for d in dirs if scan_files(d)), key=lambda d: d.name[-15:])
    if not found:
        have = ", ".join(sorted(d.name for d in ROOMS_DIR.glob("*") if d.is_dir())) or "없음"
        raise SystemExit(f"'{name}' 측정 폴더를 찾지 못했습니다. 현재 폴더: {have}")
    if len(found) > 1:
        print(f"'{name}' 측정 {len(found)}개 중 가장 최근 것을 씁니다.")
    return found[-1]
