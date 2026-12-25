# TensorFlow-ONNX Equivalence Tests

This directory contains cross-framework comparison tools for verifying that the
modular ONNX RT-1 pipeline preserves the behavior of the official TensorFlow
`rt1main` policy. Run all commands from the repository root after activating the
WSL virtual environment.

## Method

```text
Official TensorFlow output -> validation_artifacts/.../tensorflow.*
ONNX output                -> validation_artifacts/.../onnx.*
Comparison                 -> Match: True
```

## Image preprocessing

```bash
python official/validation/validate_preprocessors.py
python onnx/validation/validate_preprocessors.py
python comparison/preprocessors.py

python official/validation/validate_resize.py
python onnx/validation/validate_resize.py
python comparison/resize.py
```

## Language embedding

Compare the Python tokenizer and the converted ONNX USE Large `/5` with the
original TensorFlow model for every downloaded episode. The embeddings are also
compared with the `language_embedding.npy` files stored in the dataset.

```bash
python comparison/use_tokenizer.py
python comparison/use_large_v5.py
```

The word ids must be identical. Small floating-point differences are expected
in the embeddings, which match with `atol=1e-6`.

## FiLM-EfficientNet

```bash
python official/validation/validate_film_efficientnet.py
python onnx/validation/validate_film_efficientnet.py
python comparison/film_efficientnet.py
```

Expected output shape: `[1, 9, 9, 512]`.

## TokenLearner

```bash
python official/validation/validate_token_learner.py
python onnx/validation/validate_token_learner.py
python comparison/token_learner.py
```

Expected output shape: `[1, 8, 512]`.

## Six-frame image history

```bash
python official/validation/validate_image_history.py
python onnx/validation/validate_image_history.py
python comparison/image_history.py
```

Expected output shape: `[1, 6, 8, 512]`.

## Transformer

Create the 114-token input sequence and causal attention mask, then compare the
TensorFlow and ONNX Transformer outputs.

```bash
python comparison/prepare_transformer_input.py
python official/validation/validate_transformer.py
python onnx/validation/validate_transformer.py
python comparison/transformer.py
```

Expected output shape: `[1, 114, 256]`.

To explicitly build the sequence from the ONNX image history:

```bash
python comparison/prepare_transformer_input.py --source onnx
```

## Action decoding

```bash
python official/validation/validate_action_decoder.py
python onnx/validation/validate_action_decoder.py
python comparison/action.py
```

The decoder produces `terminate_episode`, `world_vector`, `rotation_delta`,
`gripper_closedness_action`, `base_displacement_vector`, and
`base_displacement_vertical_rotation`.

## End-to-end: first six frames

```bash
python official/validation/validate_end_to_end.py
python onnx/validation/validate_end_to_end.py
python comparison/end_to_end_models.py
```

Omit `--instruction` for reproducible comparisons so both pipelines use the
instruction stored in the episode metadata. The ONNX entry point encodes that
instruction with the local ONNX USE Large `/5` model instead of loading the
precomputed embedding.

## End-to-end: complete episode

```bash
python official/validation/validate_episode.py
python onnx/validation/validate_episode.py
python comparison/end_to_end_episode.py
```

Expected result for all 66 frames of Episode 1:

```text
Frames compared: 66
Token mismatch frames: []
Action mismatches: []
Maximum absolute action error: 2.384185791015625e-07
Match: True
```

Outputs:

```text
validation_artifacts/episode_00001/episode/official.json
validation_artifacts/episode_00001/episode/onnx.json
```
