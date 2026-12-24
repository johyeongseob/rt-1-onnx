"""Run Fractal Episode 1 through ONNX and compare with official TensorFlow.

Requires the ONNX models and Episode 1 test data. Download them with:

  python scripts/download_use_model.py
  python scripts/download_rt1_onnx.py
"""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from release_files import RELEASE_FILES
from release_files import TEST_DATA
from release_files import USE_MODEL
from release_files import local_path


ACTION_ATOL = 1e-5
MISSING_FILES = [
    name for name in RELEASE_FILES if not local_path(name).is_file()
]

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        bool(MISSING_FILES),
        reason=f"{len(MISSING_FILES)} model or test-data files are missing; "
        "run scripts/download_rt1_onnx.py",
    ),
]


@pytest.fixture(scope="module")
def onnx_episode(tensorflow_reference):
  from rt1_pipeline import RT1ONNXPipeline  # pylint: disable=g-import-not-at-top

  frames = sorted(name for name in TEST_DATA if "/frames/" in name)
  images = np.stack([
      np.asarray(Image.open(local_path(name)).convert("RGB"), dtype=np.uint8)
      for name in frames
  ])[np.newaxis]
  pipeline = RT1ONNXPipeline(
      *(local_path(name) for name in (
          "film_efficientnet.onnx", "token_learner.onnx", "transformer.onnx"
      )),
      use_model=local_path(next(iter(USE_MODEL))),
  )
  return pipeline.predict_episode_instruction(
      images, tensorflow_reference["instruction"]
  )


def test_frame_count(onnx_episode, tensorflow_reference):
  tokens, _ = onnx_episode
  assert tokens.shape == (1, tensorflow_reference["num_frames"], 11)


def test_action_tokens_match_exactly(onnx_episode, tensorflow_reference):
  tokens, _ = onnx_episode
  expected = np.array(
      [step["action_tokens"] for step in tensorflow_reference["steps"]]
  )
  mismatched = np.flatnonzero((tokens[0] != expected).any(axis=1))
  assert mismatched.size == 0, f"Token mismatch frames: {mismatched.tolist()}"


def test_continuous_actions_match(onnx_episode, tensorflow_reference):
  _, actions = onnx_episode
  steps = tensorflow_reference["steps"]
  max_error = 0.0
  for key, value in actions.items():
    expected = np.array([step["actions"][key] for step in steps])
    error = float(np.max(np.abs(value[0] - expected)))
    max_error = max(max_error, error)
    assert error <= ACTION_ATOL, f"{key}: max abs error {error:.3e}"
  print(f"Maximum absolute action error: {max_error:.3e}")
