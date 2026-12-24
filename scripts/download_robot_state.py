"""Save the recorded robot state of an already downloaded Fractal episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


REPOSITORY_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = "gs://gresearch/robotics/fractal20220817_data/0.1.0"
STATE_KEYS = ("base_pose_tool_reached", "gripper_closed", "vector_to_go")


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Download end-effector states for a local episode."
  )
  parser.add_argument("--episode-index", type=int, required=True)
  parser.add_argument("--dataset-dir", default=DATASET_DIR)
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  episode_dir = (
      REPOSITORY_DIR / "data/fractal_samples"
      / f"episode_{args.episode_index:05d}"
  )
  local_steps = json.loads((episode_dir / "steps.json").read_text("utf-8"))
  builder = tfds.builder_from_directory(args.dataset_dir)
  index = args.episode_index
  dataset = builder.as_dataset(
      split=f"train[{index}:{index + 1}]",
      decoders={"steps": {"observation": {
          "image": tfds.decode.SkipDecoding()
      }}},
  )
  steps = list(next(iter(dataset))["steps"].as_numpy_iterator())

  recorded = np.array([step["action"]["world_vector"] for step in steps])
  local = np.array([step["action"]["world_vector"] for step in local_steps])
  if recorded.shape != local.shape or not np.allclose(recorded, local):
    raise ValueError("The downloaded state does not match the local episode.")

  output_path = episode_dir / "robot_state.json"
  output_path.write_text(json.dumps([
      {key: step["observation"][key].tolist() for key in STATE_KEYS}
      for step in steps
  ], indent=2) + "\n", encoding="utf-8")
  print(f"Saved {len(steps)} robot states to {output_path}")


if __name__ == "__main__":
  main()
