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
"""Compare the Python USE tokenizer with the original TensorFlow model.

Runs the text-processing operations stored in the original USE Large /5
SavedModel and checks that `onnx/use_tokenizer.py` returns the same word ids.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import tensorflow as tf
from tensorflow.core.protobuf import saved_model_pb2
from tensorflow.python.framework import function_def_to_graph


REPOSITORY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIR / "onnx"))

from use_tokenizer import fingerprint64  # pylint: disable=wrong-import-position
from use_tokenizer import NUM_HASH_BUCKETS  # pylint: disable=wrong-import-position
from use_tokenizer import UseTokenizer  # pylint: disable=wrong-import-position

EXTRA_INSTRUCTIONS = (
    "",
    "   ",
    "!!!",
    "Pick the RXBAR, please!",
    "  move   coke can  near\twater bottle ",
    "pick 7up can & 100% orange-juice (cold)",
    "line one\nline two",
    "<S> pick </S> <EMPTY>",
    "Éclair CAFÉ naïve ¿dónde? “quoted” — dash…",
    "콜라 캔을 집어줘. 吃饭！ 🤖",
    "supercalifragilisticexpialidocious" * 5,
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
      "--vocabulary",
      type=Path,
      default=REPOSITORY_DIR / "models" / "use_large_v5" / "vocab.txt",
      help="Vocabulary extracted from the original model.",
  )
  parser.add_argument(
      "--data-dir",
      type=Path,
      default=REPOSITORY_DIR / "data" / "fractal_samples",
      help="Parent directory containing episode_XXXXX directories.",
  )
  return parser.parse_args()


def _load_original_text_processing(model_dir: Path) -> tuple:
  """Load only the text operations; the network weights are not needed."""
  saved_model = saved_model_pb2.SavedModel()
  saved_model.ParseFromString((model_dir / "saved_model.pb").read_bytes())
  library = saved_model.meta_graphs[0].graph_def.library
  pruned = [f for f in library.function if "pruned" in f.signature.name]
  encoder = max(pruned, key=lambda function: len(function.node_def))
  initializer = min(pruned, key=lambda function: len(function.node_def))

  def import_nodes(function, suffix, inputs):
    graph_def = function_def_to_graph.function_def_to_graph(
        function
    ).as_graph_def()
    name = next(n.name for n in graph_def.node if n.name.endswith(suffix))
    graph_def = tf.compat.v1.graph_util.extract_sub_graph(graph_def, [name])
    return tf.import_graph_def(
        graph_def, input_map=inputs, return_elements=[name], name=""
    )[0]

  with tf.Graph().as_default() as graph:
    text = tf.compat.v1.placeholder(tf.string, [None], name="text")
    ids = import_nodes(
        encoder,
        "hash_table_Lookup/SelectV2",
        {encoder.signature.input_arg[0].name: text},
    )
    table = next(
        op for op in graph.get_operations() if op.type == "HashTableV2"
    )
    constants = {n.name: n for n in initializer.node_def}
    load = next(
        n for n in initializer.node_def if n.op == "LookupTableImportV2"
    )
    words, word_ids = (
        tf.make_ndarray(constants[i.split(":")[0]].attr["value"].tensor)
        for i in load.input[1:3]
    )
    load_table = tf.raw_ops.LookupTableImportV2(
        table_handle=table.outputs[0], keys=words, values=word_ids
    )
    session = tf.compat.v1.Session(graph=graph)
    session.run(load_table)
  return session, text, ids.outputs[0]


def _compare_hashes() -> int:
  """Compare random byte strings of every length from 0 to 300."""
  generator = random.Random(0)
  data = [
      generator.randbytes(size) for size in range(301) for _ in range(10)
  ]
  expected = tf.strings.to_hash_bucket_fast(data, NUM_HASH_BUCKETS).numpy()
  actual = [fingerprint64(value) % NUM_HASH_BUCKETS for value in data]
  mismatches = int(np.count_nonzero(expected != actual))
  print(f"Hashes: {len(data)} compared, {mismatches} mismatches")
  return mismatches


def _compare_instructions(args: argparse.Namespace) -> int:
  episode_instructions = [
      json.loads(path.read_text("utf-8"))["instruction"]
      for path in sorted(args.data_dir.glob("episode_*/metadata.json"))
  ]
  if not episode_instructions:
    raise FileNotFoundError(f"No episodes were found in {args.data_dir}")

  tokenizer = UseTokenizer(args.vocabulary)
  session, text, ids = _load_original_text_processing(args.tensorflow_model)
  mismatches = 0
  for label, instructions in (
      ("Episode instructions", episode_instructions),
      ("Extra instructions", EXTRA_INSTRUCTIONS),
  ):
    failed = 0
    for instruction in instructions:
      expected = session.run(ids, {text: [instruction.encode("utf-8")]})
      actual = tokenizer.encode(instruction)
      if not np.array_equal(expected, actual):
        failed += 1
        print(f"  {instruction!r}: {expected.tolist()} != {actual.tolist()}")
    print(f"{label}: {len(instructions)} compared, {failed} mismatches")
    mismatches += failed

  example = "pick rxbar chocolate"
  print(f"Example: {example!r} -> {tokenizer.encode(example).tolist()}")
  return mismatches


def main() -> None:
  args = _parse_args()
  mismatches = _compare_hashes() + _compare_instructions(args)
  if mismatches:
    raise AssertionError(f"{mismatches} results differ from TensorFlow.")
  print("Match: True")


if __name__ == "__main__":
  main()
