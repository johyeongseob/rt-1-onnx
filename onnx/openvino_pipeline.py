"""RT-1 inference with the ONNX policy modules executed by OpenVINO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import openvino as ov

from rt1_pipeline import DEFAULT_USE_MODEL
from rt1_pipeline import RT1ONNXPipeline


UNBATCHED_INPUTS = ("attention_mask",)


class _OpenVINOModule:
  """Expose a batch-1 OpenVINO model through the ONNX Runtime `run` call."""

  def __init__(self, core: ov.Core, path: Path, device: str, config: dict):
    model = core.read_model(str(path))
    model.reshape({
        port.any_name: [
            1 if dimension.is_dynamic else dimension.get_length()
            for dimension in port.partial_shape
        ]
        for port in model.inputs
    })
    self._request = core.compile_model(
        model, device, config
    ).create_infer_request()

  def run(
      self, output_names: None, inputs: dict[str, npt.NDArray]
  ) -> list[npt.NDArray]:
    del output_names  # Every policy module has one output.
    batch_size = next(
        value.shape[0] for name, value in inputs.items()
        if name not in UNBATCHED_INPUTS
    )
    outputs = []
    for index in range(batch_size):
      self._request.infer({
          name: value if name in UNBATCHED_INPUTS else value[index:index + 1]
          for name, value in inputs.items()
      })
      outputs.append(self._request.get_output_tensor(0).data.copy())
    return [np.concatenate(outputs)]


class RT1OpenVINOPipeline(RT1ONNXPipeline):
  """Run the three policy modules on an OpenVINO device.

  The USE encoder stays on ONNX Runtime; it runs once per instruction.
  """

  def __init__(
      self,
      film_model: Path | str,
      token_learner_model: Path | str,
      transformer_model: Path | str,
      use_model: Path | str = DEFAULT_USE_MODEL,
      device: str = "CPU",
      precision: str = "f32",
  ) -> None:
    self._core = ov.Core()
    self._device = device
    self._config = {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_PRECISION_HINT": precision,
    }
    super().__init__(
        film_model, token_learner_model, transformer_model, use_model
    )

  def _load_policy_model(self, path: Path) -> _OpenVINOModule:
    return _OpenVINOModule(self._core, path, self._device, self._config)


__all__ = ["RT1OpenVINOPipeline"]
