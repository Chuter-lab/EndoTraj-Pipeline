"""YAML run-config loading with attribute access."""
from __future__ import annotations

import os
from pathlib import Path

import yaml


class Config(dict):
    """A dict that also supports attribute access and nested dicts."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, key, value):
        self[key] = value


def to_plain(node):
    """Recursively convert Config/nested structures to plain dict/list/scalars, so
    checkpoints don't pickle the custom Config class (which breaks torch.load's
    weights_only path)."""
    if isinstance(node, dict):
        return {k: to_plain(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [to_plain(v) for v in node]
    return node


def load_config(path: str | Path) -> Config:
    """Load a YAML config, expanding ``~`` and environment variables in string values."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    def expand(node):
        if isinstance(node, dict):
            return Config({k: expand(v) for k, v in node.items()})
        if isinstance(node, list):
            return [expand(v) for v in node]
        if isinstance(node, str):
            return os.path.expanduser(os.path.expandvars(node))
        return node

    return expand(raw)
