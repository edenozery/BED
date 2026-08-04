"""Model registry: the single source of truth mapping logical model names to weight
files and their metrics/status.

Replaces the tribal knowledge scattered across dozens of `args.yaml`/`results.csv`
files in the original prototype (e.g. "which basketball_detector/train_* run had the
best mAP") with one small, git-tracked YAML file: configs/models_registry.yaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from bed.common.config import get_settings


class ModelEntry:
    def __init__(self, category: str, name: str, version: str, data: Dict[str, Any], project_root: Path):
        self.category = category
        self.name = name
        self.version = version
        self.data = data
        self._project_root = project_root

    @property
    def path(self) -> Optional[Path]:
        raw = self.data.get("path")
        if raw is None:
            return None
        p = Path(raw)
        return p if p.is_absolute() else self._project_root / p

    @property
    def status(self) -> str:
        return self.data.get("status", "unknown")

    @property
    def metrics(self) -> Dict[str, Any]:
        return self.data.get("metrics", {})

    def __repr__(self) -> str:
        return f"ModelEntry({self.category}.{self.name}:{self.version}, status={self.status}, path={self.path})"


class ModelRegistry:
    def __init__(self, registry_path: Optional[Path] = None):
        settings = get_settings()
        self._project_root = settings.paths.project_root
        self._registry_path = registry_path or (settings.paths.configs_root / "models_registry.yaml")
        self._data: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self._registry_path.exists():
            raise FileNotFoundError(f"Model registry not found at {self._registry_path}")
        with open(self._registry_path) as f:
            self._data = yaml.safe_load(f) or {}

    def get(self, category: str, name: str, version: str = "latest") -> ModelEntry:
        try:
            entry_data = self._data[category][name]
        except KeyError as exc:
            raise KeyError(f"No registry entry for '{category}.{name}'") from exc

        if version == "latest":
            version = entry_data.get("latest") or self._infer_latest_version(entry_data)
        try:
            version_data = entry_data[version]
        except KeyError as exc:
            raise KeyError(f"No version '{version}' for '{category}.{name}'") from exc

        return ModelEntry(category=category, name=name, version=version, data=version_data, project_root=self._project_root)

    @staticmethod
    def _infer_latest_version(entry_data: Dict[str, Any]) -> str:
        versions = [k for k in entry_data.keys() if k != "latest"]
        if not versions:
            raise KeyError("No versions defined for this entry")
        return sorted(versions)[-1]
