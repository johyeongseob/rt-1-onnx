# Copyright 2026 rt-1-onnx contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare the converted ONNX USE Large /5 with the original TensorFlow model.

Every downloaded episode instruction and several extra sentences are embedded
by both models. Episode results are also compared with the embeddings stored
in the dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import tensorflow as tf


REPOSITORY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIR / "onnx"))

from use_tokenizer import UseTokenizer  # pylint: disable=wrong-import-position

EXTRA_INSTRUCTIONS = (
    "",
    "!!!",
    "coke",
    "Pick the RXBAR, please!",
    "  move   coke can  near water bottle ",
    "pick 7up can & 100% orange-juice (cold)",
    "콜라 캔을 집어줘. 吃饭！ 🤖",
    "open the top drawer and then place the green can into it " * 5,
)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--tensorflow-model",
      type=Path,
      default=REPOSITORY_DIR / "official" / "use_large_v5",
      help="Original USE Large /5 SavedModel directory.",
  )
  parser.add_argument(
      "--onnx-dir",
      type=Path,
      default=REPOSITORY_DIR / "models" / "use_large_v5",
      help="Directory containing use_large_v5.onnx and vocab.txt.",
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=REPOSITORY_DIR / "data" / "fractal_samples",
      help="Parent directory containing episode_XXXXX directories.",
  )
  parser.add_argument(
      "--atol",
      type=float,
      default=1e-6,
      help="Largest accepted absolute difference of one embedding value.",
  )
  return parser.parse_args()


def _max_error(left: np.ndarray, right: np.ndarray) -> float:
  return float(np.abs(left - right).max())


def main() -> None:
  args = _parse_args()
  if args.atol < 0.0:
    raise ValueError("--atol must be zero or greater.")
  episode_dirs = sorted(
      path.parent for path in args.data_dir.glob("episode_*/metadata.json")
  )
  if not episode_dirs:
    raise FileNotFoundError(f"No episodes were found in {args.data_dir}")

  tokenizer = UseTokenizer(args.onnx_dir / "vocab.txt")
  # No custom operator library is registered: standard ONNX is sufficient.
  session = ort.InferenceSession(
      str(args.onnx_dir / "use_large_v5.onnx"),
      providers=["CPUExecutionProvider"],
  )
  tensorflow_model = tf.saved_model.load(str(args.tensorflow_model))

  def embed_onnx(text: str) -> np.ndarray:
    token_ids = tokenizer.encode(text)
    return session.run(["embedding"], {"token_ids": token_ids})[0][0]

  def embed_tensorflow(text: str) -> np.ndarray:
    return tensorflow_model([text]).numpy()[0]

  tensorflow_errors = []
  dataset_errors = []
  out_of_vocabulary = 0
  for episode_dir in episode_dirs:
    metadata = json.loads((episode_dir / "metadata.json").read_text("utf-8"))
    instruction = metadata["instruction"]
    stored = np.load(episode_dir / "language_embedding.npy").reshape(-1)
    actual = embed_onnx(instruction)
    tensorflow_errors.append(
        _max_error(actual, embed_tensorflow(instruction))
    )
    dataset_errors.append(_max_error(actual, stored))
    out_of_vocabulary += bool(
        (tokenizer.encode(instruction) >= tokenizer.vocabulary_size).any()
    )

  extra_errors = [
      _max_error(embed_onnx(text), embed_tensorflow(text))
      for text in EXTRA_INSTRUCTIONS
  ]

  print(
      f"Episodes: {len(episode_dirs)} "
      f"({out_of_vocabulary} with out-of-vocabulary words)"
  )
  print(f"  ONNX vs TensorFlow, max error: {max(tensorflow_errors):.2e}")
  print(f"  ONNX vs dataset, max error:    {max(dataset_errors):.2e}")
  print(f"Extra sentences: {len(extra_errors)}")
  print(f"  ONNX vs TensorFlow, max error: {max(extra_errors):.2e}")
  worst = max(tensorflow_errors + dataset_errors + extra_errors)
  match = worst <= args.atol
  print(f"Match (atol={args.atol}): {match}")
  if not match:
    raise AssertionError("The ONNX USE embeddings differ from the original.")


if __name__ == "__main__":
  main()
