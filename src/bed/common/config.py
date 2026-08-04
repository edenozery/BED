"""Global configuration: project paths and device selection.

Replaces the hardcoded `/Users/eden/projects/BED/...` argparse defaults that were
scattered across every script in the original prototype with one YAML-backed
settings object.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

# src/bed/common/config.py -> project root is 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class Paths(BaseModel):
    project_root: Path = PROJECT_ROOT
    models_root: Path = PROJECT_ROOT / "models"
    data_root: Path = PROJECT_ROOT / "data"
    outputs_root: Path = PROJECT_ROOT / "outputs"
    configs_root: Path = PROJECT_ROOT / "configs"


class Settings(BaseModel):
    paths: Paths = Field(default_factory=Paths)
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Settings":
        path = path or DEFAULT_CONFIG_PATH
        if not path.exists():
            return cls()
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls(**raw)


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.load()
    return _settings


def resolve_device(requested: Optional[str] = None) -> str:
    """Pick a torch device string, falling back gracefully.

    Mirrors the ad-hoc MPS-fallback logic that was duplicated across the original
    pipeline scripts (CUDA > MPS > CPU), but as one shared implementation.
    """
    import torch

    requested = requested or get_settings().device
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
