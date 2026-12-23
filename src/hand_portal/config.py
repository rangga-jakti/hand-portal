"""Simple TOML config with safe defaults."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True
    smoothing_alpha: float = 0.45
    feather_px: int = 9
    glow_strength: float = 0.85
    min_confidence: float = 0.35
    pinch_threshold_px: float = 42.0
    backgrounds_folder: str = "backgrounds"
    record_folder: str = "recordings"


def load_config(path: str | Path = "config.toml") -> Config:
    cfg = Config()
    path = Path(path)
    if not path.exists():
        return cfg
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for key, value in data.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg
