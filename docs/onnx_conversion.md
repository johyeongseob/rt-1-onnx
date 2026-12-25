# ONNX Conversion and Inference

This guide converts the official Google `rt1main` checkpoint into three modular
ONNX policy models, converts Google's USE Large `/5` to ONNX, and connects them
for complete episode inference.

## Prerequisites

- Ubuntu 22.04 and Python 3.10 environment
- Dependencies from the root `requirements.txt`
- Official Robotics Transformer and Tensor2Robot sources
- Official `rt1main` checkpoint
- Original TensorFlow USE Large `/5`
- A downloaded Fractal episode

See [setup](setup.md), [downloads](downloads.md), and
[official TensorFlow setup](../official/README.md).

Expected paths:

```text
official/robotics_transformer/
official/tensor2robot/
official/robotics_transformer/trained_checkpoints/rt1main/
official/use_large_v5/
```

## Model split

| ONNX model | Purpose |
| --- | --- |
| `use_large_v5.onnx` | Turn word ids into a 512-dimensional USE embedding |
| `film_efficientnet.onnx` | Extract language-conditioned image features |
| `token_learner.onnx` | Produce eight image tokens per frame |
| `transformer.onnx` | Predict action logits from the six-frame sequence |

The USE tokenizer, image preprocessing, rolling history, Transformer sequence and attention-mask
construction, and action decoding are implemented in NumPy/Python. See
[pipeline.md](pipeline.md).

## Convert the policy models

```bash
python onnx/scripts/convert_film_efficientnet.py
python onnx/scripts/convert_token_learner.py
python onnx/scripts/convert_transformer.py
```

Each converter restores the relevant weights from `rt1main` before export.

```text
models/film_efficientnet/film_efficientnet.onnx
models/token_learner/token_learner.onnx
models/transformer/transformer.onnx
```

The three policy files total approximately 182 MiB. Generated models contain
converted official weights and are ignored by Git because of their size and the
original distribution terms.

## Convert USE Large /5

```bash
python onnx/scripts/convert_use_large.py
```

```text
models/use_large_v5/use_large_v5.onnx
models/use_large_v5/vocab.txt
```

The conversion needs about 8 GB of memory and writes a model of about 560 MiB.
The original model processes text with TensorFlow operations that standard ONNX
does not provide. Only the neural network is converted; `onnx/use_tokenizer.py`
turns the instruction into word ids using the exported vocabulary. Compare both
parts with the original model:

```bash
python comparison/use_tokenizer.py
python comparison/use_large_v5.py
```

## Run an episode with a custom instruction

```bash
python onnx/validation/validate_episode.py \
  --episode-index 1 \
  --instruction "close middle drawer"
```

The command reads every RGB frame, encodes the instruction with ONNX USE,
runs the three ONNX policy modules, selects 11 action tokens per frame, decodes
continuous actions, and writes:

```text
validation_artifacts/episode_00001/episode/onnx.json
```

The JSON contains `episode_index`, `instruction`, `num_frames`, per-frame
`action_tokens`, and decoded `actions`.

Omit `--instruction` to use the instruction stored in `metadata.json`:

```bash
python onnx/validation/validate_episode.py --episode-index 1
```

Additional path options include `--data-dir`, `--artifacts-dir`, and
`--use-model`. Run `python onnx/validation/validate_episode.py --help` for the
current interface.

## Validate conversion accuracy

```bash
python official/validation/validate_episode.py
python onnx/validation/validate_episode.py
python comparison/end_to_end_episode.py
```

Reference result:

```text
Frames compared: 66
Token mismatch frames: []
Action mismatches: []
Maximum absolute action error: 2.384185791015625e-07
Match: True
```

See [comparison/README.md](../comparison/README.md) for module-level validation.
Conversion changes the model representation and runtime, not the provenance of
the checkpoint weights. Review
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) before redistributing models.
