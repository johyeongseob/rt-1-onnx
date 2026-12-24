"""Shared pytest configuration for the RT-1 ONNX test suite."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


REPOSITORY_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_DIR / "onnx"))
sys.path.insert(0, str(REPOSITORY_DIR / "scripts"))

TENSORFLOW_REFERENCE = (
    REPOSITORY_DIR / "tests" / "fixtures" / "episode_00001_tensorflow.json"
)


@pytest.fixture(scope="session")
def tensorflow_reference() -> dict:
  return json.loads(TENSORFLOW_REFERENCE.read_text("utf-8"))
