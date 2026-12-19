"""YAML 설정 로드."""

from pathlib import Path

import yaml

from . import PROJECT_ROOT

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "lidar.yaml"


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(p):
    """설정 파일의 상대 경로를 프로젝트 루트 기준 절대 경로로 바꾼다."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
