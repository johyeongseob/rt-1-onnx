"""Convert the original USE Large /5 network to ONNX and save its vocabulary.

The original SavedModel processes text inside TensorFlow. This script exports
only the neural network, which starts at the word ids; `onnx/use_tokenizer.py`
produces those ids from the exported vocabulary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import tensorflow as tf
from tensorflow.core.framework import function_pb2
from tensorflow.core.framework import graph_pb2
from tensorflow.core.protobuf import saved_model_pb2
from tensorflow.python.framework import function_def_to_graph
import tf2onnx


REPOSITORY_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPOSITORY_DIR / "official" / "use_large_v5"
DEFAULT_OUTPUT_DIR = REPOSITORY_DIR / "models" / "use_large_v5"

_EMBEDDING_LOOKUP = "EncoderTransformer/EmbeddingLookup/"
_POSITIONS = "text_preprocessor_1/PackPositions/transpose"
_DENSE_SHAPE = "text_preprocessor_1/PackPositions/SparseTensor/dense_shape"


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Convert the original USE Large /5 network to ONNX."
  )
  parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
  parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
  parser.add_argument("--opset", type=int, default=17)
  return parser.parse_args()


def _read_functions(
    model_dir: Path,
) -> tuple[function_pb2.FunctionDef, function_pb2.FunctionDef]:
  """Return the encoder and the vocabulary initializer functions."""
  saved_model = saved_model_pb2.SavedModel()
  saved_model.ParseFromString((model_dir / "saved_model.pb").read_bytes())
  library = saved_model.meta_graphs[0].graph_def.library
  pruned = [f for f in library.function if "pruned" in f.signature.name]
  pruned.sort(key=lambda function: len(function.node_def))
  return pruned[-1], pruned[0]


def _read_vocabulary(initializer: function_pb2.FunctionDef) -> list[str]:
  """Return the vocabulary words ordered by id."""
  nodes = {node.name: node for node in initializer.node_def}
  table = next(
      n for n in initializer.node_def if n.op == "LookupTableImportV2"
  )
  words, ids = (
      tf.make_ndarray(nodes[name.split(":")[0]].attr["value"].tensor)
      for name in table.input[1:3]
  )
  if sorted(ids.tolist()) != list(range(len(ids))):
    raise ValueError("Vocabulary ids must be consecutive and start at zero.")
  vocabulary = [words[i].decode("utf-8") for i in np.argsort(ids)]
  if any("\n" in word for word in vocabulary):
    raise ValueError("Vocabulary words must not contain a newline.")
  return vocabulary


def _read_weights(
    model_dir: Path, encoder: function_pb2.FunctionDef
) -> dict[str, np.ndarray]:
  """Return the weight array passed to each encoder argument."""
  model = tf.saved_model.load(str(model_dir))
  # The signature forwards its captured variables to the encoder in order.
  variables = model.signatures["serving_default"].captured_inputs
  arguments = [argument.name for argument in encoder.signature.input_arg[1:]]
  if len(variables) != len(arguments):
    raise ValueError(
        f"Expected {len(arguments)} variables, got {len(variables)}."
    )
  return {
      name: tf.raw_ops.ReadVariableOp(
          resource=variable, dtype=tf.float32
      ).numpy()
      for name, variable in zip(arguments, variables)
  }


def _merge_embedding_shards(weights: dict[str, np.ndarray]) -> np.ndarray:
  """Join the shards; word `i` is row `i // shards` of shard `i % shards`."""
  prefix = "embeddings_sharded_"
  count = sum(name.startswith(prefix) for name in weights)
  shards = [weights[f"{prefix}{index}"] for index in range(count)]
  merged = np.empty(
      (sum(len(shard) for shard in shards), shards[0].shape[1]), np.float32
  )
  for index, shard in enumerate(shards):
    merged[index::count] = shard
  return merged


def _freeze_network(
    encoder: function_pb2.FunctionDef, weights: dict[str, np.ndarray]
) -> tuple[graph_pb2.GraphDef, str, str]:
  """Return the network graph, its embedding input, and its output name."""
  graph_def = function_def_to_graph.function_def_to_graph(
      encoder
  ).as_graph_def()
  output = next(iter(encoder.ret.values())).split(":")[0]

  embedding_inputs = {
      name
      for node in graph_def.node
      for name in node.input
      if name.startswith(_EMBEDDING_LOOKUP)
      and not node.name.startswith(_EMBEDDING_LOOKUP)
  }
  if len(embedding_inputs) != 1:
    raise ValueError(f"Unexpected embedding outputs: {embedding_inputs}")
  embedding = embedding_inputs.pop()

  frozen = graph_pb2.GraphDef(versions=graph_def.versions)
  for node in graph_def.node:
    if node.name in (embedding, _POSITIONS, _DENSE_SHAPE):
      # Cut the graph here; these values are supplied by the caller.
      placeholder = frozen.node.add(name=node.name, op="Placeholder")
      dtype = tf.float32 if node.name == embedding else tf.int64
      placeholder.attr["dtype"].type = dtype.as_datatype_enum
    elif node.op == "ReadVariableOp":
      constant = frozen.node.add(name=node.name, op="Const")
      value = weights[node.input[0]]
      constant.attr["dtype"].type = tf.float32.as_datatype_enum
      constant.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(value))
    else:
      frozen.node.add().CopyFrom(node)
  frozen = tf.compat.v1.graph_util.extract_sub_graph(frozen, [output])
  return frozen, embedding, output


def _add_word_embeddings(
    model: onnx.ModelProto, word_embeddings: np.ndarray
) -> None:
  """Prepend the word embedding table so the model starts at word ids.

  The table is about 500 MB. Adding it after the conversion keeps tf2onnx from
  copying it many times and running out of memory.
  """
  graph = model.graph
  graph.initializer.append(
      onnx.numpy_helper.from_array(word_embeddings, "word_embeddings")
  )
  graph.node.insert(
      0,
      onnx.helper.make_node(
          "Gather",
          ["word_embeddings", "token_ids"],
          [graph.input[0].name],
          name="word_embedding_lookup",
      ),
  )
  del graph.input[:]
  graph.input.append(
      onnx.helper.make_tensor_value_info(
          "token_ids", onnx.TensorProto.INT64, ["words"]
      )
  )


def main() -> None:
  args = _parse_args()
  model_dir = args.model_dir.expanduser().resolve()
  output_dir = args.output_dir.expanduser().resolve()
  if args.opset < 1:
    raise ValueError("--opset must be positive.")
  if not (model_dir / "saved_model.pb").is_file():
    raise FileNotFoundError(f"USE Large /5 was not found: {model_dir}")

  encoder, initializer = _read_functions(model_dir)
  vocabulary = _read_vocabulary(initializer)
  weights = _read_weights(model_dir, encoder)
  word_embeddings = _merge_embedding_shards(weights)
  network, embedding_name, output_name = _freeze_network(encoder, weights)
  del weights

  spec = tf.TensorSpec(
      [None, word_embeddings.shape[1]], tf.float32, name="token_embeddings"
  )

  @tf.function(input_signature=[spec])
  def inference(token_embeddings: tf.Tensor) -> dict[str, tf.Tensor]:
    # One instruction: every word belongs to row 0 of the batch.
    length = tf.shape(token_embeddings, out_type=tf.int64)[0]
    column = tf.range(length)
    outputs = tf.import_graph_def(
        network,
        input_map={
            embedding_name: token_embeddings,
            _POSITIONS: tf.stack([tf.zeros_like(column), column], axis=1),
            _DENSE_SHAPE: tf.stack([tf.constant(1, tf.int64), length]),
        },
        return_elements=[f"{output_name}:0"],
        name="",
    )
    return {"embedding": tf.ensure_shape(outputs[0], [1, 512])}

  onnx_model, _ = tf2onnx.convert.from_function(
      inference, input_signature=[spec], opset=args.opset
  )
  _add_word_embeddings(onnx_model, word_embeddings)

  output_dir.mkdir(parents=True, exist_ok=True)
  vocabulary_path = output_dir / "vocab.txt"
  vocabulary_path.write_bytes(
      "".join(f"{word}\n" for word in vocabulary).encode("utf-8")
  )
  output_path = output_dir / "use_large_v5.onnx"
  onnx.save(onnx_model, str(output_path))
  print(f"Saved vocabulary to {vocabulary_path}")
  print(f"Saved ONNX model to {output_path}")


if __name__ == "__main__":
  main()
