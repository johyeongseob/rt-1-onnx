"""Check frame-by-frame ONNX inference against the TensorFlow reference."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image
import pytest

from release_files import RELEASE_FILES
from release_files import TEST_DATA
from release_files import USE_MODEL
from release_files import local_path
from rt1_policy import RT1ONNXPolicy


pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(
        not all(local_path(name).is_file() for name in RELEASE_FILES),
        reason="model or test-data files are missing; "
        "run scripts/download_rt1_onnx.py",
    ),
]


@pytest.fixture(scope="module")
def policy():
  from rt1_pipeline import RT1ONNXPipeline  # pylint: disable=g-import-not-at-top

  return RT1ONNXPolicy(RT1ONNXPipeline(
      local_path("film_efficientnet.onnx"),
      local_path("token_learner.onnx"),
      local_path("transformer.onnx"),
      use_model=local_path(next(iter(USE_MODEL))),
  ))


def _load_frame(name: str) -> np.ndarray:
  return np.asarray(Image.open(local_path(name)).convert("RGB"), dtype=np.uint8)


def test_step_requires_reset(policy):
  with pytest.raises(RuntimeError):
    RT1ONNXPolicy(policy._pipeline).step(np.zeros((256, 320, 3), np.uint8))


def test_streaming_matches_tensorflow_and_reset_clears_history(
    policy, tensorflow_reference
):
  frames = [
      _load_frame(name) for name in sorted(TEST_DATA) if "/frames/" in name
  ]
  steps = tensorflow_reference["steps"]
  durations = []
  policy.reset(tensorflow_reference["instruction"])
  for index, (frame, expected) in enumerate(zip(frames, steps, strict=True)):
    start = time.perf_counter()
    tokens, actions = policy.step(frame)
    durations.append(time.perf_counter() - start)
    assert tokens.tolist() == expected["action_tokens"], f"frame {index}"
    for key, value in actions.items():
      np.testing.assert_allclose(
          value, expected["actions"][key], rtol=0, atol=1e-5,
          err_msg=f"frame {index}: {key}",
      )
  print(f"Median step latency: {np.median(durations) * 1000:.0f} ms")

  policy.reset(tensorflow_reference["instruction"])
  for frame, expected in zip(frames[:8], steps[:8], strict=True):
    tokens, _ = policy.step(frame)
    assert tokens.tolist() == expected["action_tokens"]
