"""Frame-by-frame RT-1 ONNX policy for closed-loop control."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from rt1_pipeline import EMBEDDING_DIM
from rt1_pipeline import IMAGE_TOKENS
from rt1_pipeline import RT1ONNXPipeline
from rt1_pipeline import TIME_STEPS


class RT1ONNXPolicy:
  """Keep the rolling six-frame history and predict one action per image."""

  def __init__(self, pipeline: RT1ONNXPipeline) -> None:
    self._pipeline = pipeline
    self._embedding: npt.NDArray[np.float32] | None = None
    self._history: npt.NDArray[np.float32] | None = None
    self._time_index = 0

  def reset(self, instruction: str) -> None:
    """Start a new episode with a natural-language instruction."""
    self._embedding = self._pipeline.encode_instructions(instruction)
    self._history = np.zeros(
        (1, TIME_STEPS, IMAGE_TOKENS, EMBEDDING_DIM), dtype=np.float32
    )
    self._time_index = 0

  def step(
      self, image: npt.NDArray[np.uint8]
  ) -> tuple[npt.NDArray[np.int64], dict[str, npt.NDArray]]:
    """Predict the action for the newest ``[H, W, 3]`` uint8 RGB image.

    Returns:
      A pair containing ``[11]`` action tokens and unbatched decoded actions.
    """
    if self._embedding is None or self._history is None:
      raise RuntimeError("Call reset() with an instruction before step().")
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
      raise TypeError("image must be a NumPy uint8 array.")
    if image.ndim != 3 or image.shape[-1] != 3:
      raise ValueError(
          f"image must have shape [H, W, 3]; received {image.shape}."
      )

    encoded = self._pipeline._encode_images(  # pylint: disable=protected-access
        image[np.newaxis, np.newaxis], self._embedding
    )
    if self._time_index >= TIME_STEPS:
      self._history = np.roll(self._history, -1, axis=1)
    action_time = min(self._time_index, TIME_STEPS - 1)
    self._history[:, action_time] = encoded[:, 0]
    tokens, actions = self._pipeline._predict_image_history(  # pylint: disable=protected-access
        self._history, action_time=action_time
    )
    self._time_index += 1
    return tokens[0], {key: value[0] for key, value in actions.items()}


__all__ = ["RT1ONNXPolicy"]
