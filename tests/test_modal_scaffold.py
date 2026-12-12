"""Tests for the Modal scaffold and cloud environment setup configuration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_environment_json_is_valid() -> None:
    env_path = REPO_ROOT / ".agents" / "environment.json"
    assert env_path.is_file()
    payload = json.loads(env_path.read_text(encoding="utf-8"))
    assert isinstance(payload.get("install"), str)
    assert ".[modal]" in payload["install"]
    # Never hardcode secrets in repo setup config
    lower = env_path.read_text(encoding="utf-8").lower()
    assert "modal_token_secret" not in lower
    assert "as-" not in lower


def test_modal_scaffold_imports_cleanly() -> None:
    if importlib.util.find_spec("modal") is None:
        pytest.skip("modal optional extra not installed in this Python interpreter")

    from modal_apps import common, smoke_test

    assert common.LOCAL_REFERENCE_DIR.is_dir()
    assert common.WEIGHTS_VOLUME_NAME == "matchmakers-weights"
    assert common.RUNS_VOLUME_NAME == "matchmakers-runs"
    assert smoke_test.app.name == "matchmakers-smoke-test"
