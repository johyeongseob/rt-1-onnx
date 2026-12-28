"""Measure RT-1 step latency and action equivalence for one runtime.

A step covers the complete path from one uint8 camera image to one decoded
action. Instruction encoding and model loading are not included. Every runtime
receives the language embedding stored in the dataset, so token differences come
from the policy modules and not from the USE encoder. Tokens are compared with
the official TensorFlow outputs in validation_artifacts/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


REPOSITORY_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = REPOSITORY_DIR / "models"
ARTIFACTS_DIR = REPOSITORY_DIR / "validation_artifacts"
RUNTIMES = ("tensorflow", "onnxruntime", "openvino")


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--runtime", choices=RUNTIMES, required=True)
  parser.add_argument("--device", default="CPU", help="OpenVINO device.")
  parser.add_argument("--precision", choices=("f32", "f16"), default="f32")
  parser.add_argument("--episodes", type=int, nargs="+", default=[1, 3])
  parser.add_argument("--warmup", type=int, default=10)
  parser.add_argument(
      "--output-dir", type=Path, default=ARTIFACTS_DIR / "runtimes"
  )
  return parser.parse_args()


class _TensorFlowPolicy:
  """Give the official SavedModel the same reset/step interface."""

  def __init__(self) -> None:
    sys.path[:0] = [
        str(REPOSITORY_DIR / "official"),
        str(REPOSITORY_DIR / "official/validation"),
    ]
    import tensorflow as tf  # pylint: disable=g-import-not-at-top
    import tensorflow_probability  # pylint: disable=g-import-not-at-top,unused-import
    import tf_agents  # pylint: disable=g-import-not-at-top,unused-import
    import validate_end_to_end  # pylint: disable=g-import-not-at-top

    self._tf = tf
    self._helpers = validate_end_to_end
    self._policy = tf.saved_model.load(str(
        REPOSITORY_DIR
        / "official/robotics_transformer/trained_checkpoints/rt1main"
    ))

  def reset(self, instruction: str, embedding: np.ndarray) -> None:
    self._instruction, self._embedding = instruction, embedding
    self._state = self._policy.get_initial_state(
        self._tf.constant(1, self._tf.int32)
    )
    self._index = 0

  def step(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
    time_step = self._helpers._time_step(  # pylint: disable=protected-access
        self._helpers._observation(  # pylint: disable=protected-access
            image, self._embedding, self._instruction
        ),
        first=self._index == 0,
    )
    result = self._policy.action(time_step, self._state)
    self._state = result.state
    tokens = self._state["action_tokens"].numpy()[
        0, min(self._index, 5), :, 0, 0
    ]
    actions = {
        key: result.action[key].numpy()[0]
        for key in self._helpers.ACTION_ORDER
    }
    self._index += 1
    return tokens, actions


def _load_policy(args: argparse.Namespace):
  if args.runtime == "tensorflow":
    return _TensorFlowPolicy()
  sys.path.insert(0, str(REPOSITORY_DIR / "onnx"))
  from rt1_policy import RT1ONNXPolicy  # pylint: disable=g-import-not-at-top

  models = [
      MODELS_DIR / name / f"{name}.onnx"
      for name in ("film_efficientnet", "token_learner", "transformer")
  ]
  if args.runtime == "onnxruntime":
    from rt1_pipeline import RT1ONNXPipeline  # pylint: disable=g-import-not-at-top

    return RT1ONNXPolicy(RT1ONNXPipeline(*models))
  from openvino_pipeline import RT1OpenVINOPipeline  # pylint: disable=g-import-not-at-top

  return RT1ONNXPolicy(RT1OpenVINOPipeline(
      *models, device=args.device, precision=args.precision
  ))


def main() -> None:
  args = _parse_args()
  name = args.runtime
  if args.runtime == "openvino":
    name += f"_{args.device.lower()}_{args.precision}"
  policy = _load_policy(args)

  durations, mismatches, max_error, frame_count = [], 0, 0.0, 0
  for episode in args.episodes:
    episode_name = f"episode_{episode:05d}"
    episode_dir = REPOSITORY_DIR / "data/fractal_samples" / episode_name
    instruction = json.loads(
        (episode_dir / "metadata.json").read_text("utf-8")
    )["instruction"]
    reference = json.loads(
        (ARTIFACTS_DIR / episode_name / "episode/official.json")
        .read_text("utf-8")
    )
    images = [
        np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        for path in sorted((episode_dir / "frames").glob("frame_*.png"))
    ]
    if reference["instruction"] != instruction:
      raise ValueError(f"{episode_name}: reference instruction differs.")
    if len(images) != len(reference["steps"]):
      raise ValueError(f"{episode_name}: reference length differs.")

    embedding = np.load(
        episode_dir / "language_embedding.npy", allow_pickle=False
    ).astype(np.float32).reshape(512)

    def reset():
      if args.runtime == "tensorflow":
        policy.reset(instruction, embedding)
      else:
        policy.reset(language_embedding=embedding)

    if not durations:
      reset()
      for index in range(args.warmup):
        policy.step(images[index % len(images)])
    reset()
    steps = []
    for index, (image, expected) in enumerate(
        zip(images, reference["steps"], strict=True)
    ):
      start = time.perf_counter()
      tokens, actions = policy.step(image)
      durations.append((time.perf_counter() - start) * 1000)
      mismatches += int(np.sum(tokens != np.array(expected["action_tokens"])))
      max_error = max(max_error, *(
          float(np.max(np.abs(value - np.array(expected["actions"][key]))))
          for key, value in actions.items()
      ))
      steps.append({
          "frame_index": index,
          "ms": round(durations[-1], 2),
          "action_tokens": np.asarray(tokens).tolist(),
          "actions": {k: np.asarray(v).tolist() for k, v in actions.items()},
      })
    frame_count += len(images)
    output_dir = args.output_dir / name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{episode_name}.json").write_text(json.dumps({
        "episode_index": episode,
        "instruction": instruction,
        "num_frames": len(images),
        "steps": steps,
    }, indent=2) + "\n", encoding="utf-8")

  summary = {
      "runtime": name,
      "frames": frame_count,
      "median_ms": round(float(np.median(durations)), 1),
      "p95_ms": round(float(np.percentile(durations, 95)), 1),
      "token_mismatches": mismatches,
      "tokens_compared": frame_count * 11,
      "max_action_error": max_error,
  }
  (output_dir / "summary.json").write_text(
      json.dumps(summary, indent=2) + "\n", encoding="utf-8"
  )
  print(json.dumps(summary))


if __name__ == "__main__":
  main()
