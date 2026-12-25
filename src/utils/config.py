"""YAML configuration loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml

from src.utils.exceptions import ConfigurationError
from src.utils.paths import get_project_root, resolve_project_path


def load_yaml_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a single YAML configuration file.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed dictionary representation of the YAML document.
    """
    resolved = resolve_project_path(path)
    if not resolved.exists():
        raise ConfigurationError(f"Configuration file not found: {resolved}")
    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in {resolved}: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigurationError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")
    return data


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged: Dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_names: Optional[Iterable[str]] = None,
    configs_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load and merge standard YAML configurations from configs/.

    Args:
        config_names: Sequence of config filenames or stems (defaults to all core configs).
        configs_dir: Optional explicit configuration directory override.

    Returns:
        Merged configuration dictionary.
    """
    cfg_root = (
        Path(configs_dir).resolve()
        if configs_dir is not None
        else get_project_root() / "configs"
    )
    if not cfg_root.exists():
        raise ConfigurationError(f"Configuration directory does not exist: {cfg_root}")

    names = list(
        config_names
        if config_names is not None
        else ("default.yaml", "data.yaml", "models.yaml", "training.yaml", "evaluation.yaml")
    )

    merged: Dict[str, Any] = {}
    for name in names:
        filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
        cfg_path = cfg_root / filename
        if not cfg_path.exists():
            raise ConfigurationError(f"Required configuration file missing: {cfg_path}")
        merged = deep_merge_dicts(merged, load_yaml_file(cfg_path))
    return merged


def require_keys(config: Dict[str, Any], keys: Iterable[str]) -> None:
    """Validate that required dotted keys exist in a configuration dictionary."""
    for dotted_key in keys:
        cursor: Any = config
        for part in dotted_key.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                raise ConfigurationError(f"Missing required configuration key: {dotted_key}")
            cursor = cursor[part]
