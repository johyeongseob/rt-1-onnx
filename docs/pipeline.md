# RT-1 ONNX Inference Pipeline

This document follows the actual tensor shapes and execution order that convert
a natural-language instruction and camera frames into 11 RT-1 action tokens and
continuous robot actions.

## Architecture

![RT-1 ONNX inference architecture](../assets/rt1_onnx_architecture.svg)

| Model | Purpose | Main output shape |
| --- | --- | --- |
| `use_large_v5.onnx` | Encode one instruction | `[1, 512]` |
| `film_efficientnet.onnx` | Extract language-conditioned visual features | `[B x T, 9, 9, 512]` |
| `token_learner.onnx` | Compress each frame into eight tokens | `[B x T, 8, 512]` |
| `transformer.onnx` | Predict action logits | `[B, 114, 256]` |

The three policy models contain weights converted from the official `rt1main`
checkpoint and total approximately 182 MiB. `use_large_v5.onnx` contains weights
converted from Google's USE Large `/5` and is approximately 560 MiB.

## 1. Inputs

`RT1ONNXPipeline` accepts either instruction strings or precomputed language
embeddings.

```text
images:       uint8 [B, T, H, W, 3]
instructions: str or batch of strings
```

```text
images:             uint8   [B, T, H, W, 3]
language_embedding: float32 [B, 512]
```

`predict_instruction()` consumes exactly six frames.
`predict_episode_instruction()` consumes one or more frames and maintains the
rolling history internally. Direct embeddings are useful when validating the
language encoder separately from the policy.

## 2. Language encoding

```text
instruction string -> tokenizer -> int64 [words] -> USE Large /5 -> float32 [1, 512]
```

The Python tokenizer (`onnx/use_tokenizer.py`) reproduces the text processing of
the original model:

1. lower-case the letters A-Z and remove punctuation
2. split on spaces and add the `<S>` and `</S>` markers
3. look up each word in the 200,004-word vocabulary
4. give an unknown word one of 200,000 extra ids by hashing it

For example, `pick rxbar chocolate` becomes `[0, 502, 304525, 1662, 1]`, where
`rxbar` is not in the vocabulary. The model and vocabulary are loaded from:

```text
models/use_large_v5/use_large_v5.onnx
models/use_large_v5/vocab.txt
```

Instructions in a batch are encoded one at a time. One embedding is repeated for
every frame in the episode.

## 3. Image preprocessing

The pipeline applies the official RT-1 preprocessing order:

1. dtype conversion
2. crop according to the official preprocessing rule
3. resize to `300 x 300`
4. contiguous `float32` conversion for the ONNX models

```text
[B, T, H, W, 3] -> [B x T, 300, 300, 3]
[B, 512]         -> [B x T, 512]
```

The dtype, crop, and resize outputs can each be compared with the official
TensorFlow implementation.

## 4. FiLM-EfficientNet

The image encoder receives both the preprocessed frame and language context.

```text
image:   [B x T, 300, 300, 3]
context: [B x T, 512]
                    |
                    v
features: [B x T, 9, 9, 512]
```

FiLM conditioning allows visual features to change according to the instruction
even when the image itself is unchanged.

## 5. TokenLearner

TokenLearner compresses the `9 x 9` spatial features into eight tokens per frame.

```text
[B x T, 9, 9, 512] -> [B x T, 8, 512] -> [B, T, 8, 512]
```

## 6. Six-frame history

RT-1 uses the most recent six timesteps as Transformer context.

```text
TIME_STEPS = 6
IMAGE_TOKENS = 8
EMBEDDING_DIM = 512
```

The history starts with zeros. The first six frames fill the available slots;
from the seventh frame onward, the oldest frame is removed and the newest frame
is appended. The resulting shape is `[B, 6, 8, 512]`.

During the initial six frames, the pipeline selects actions from the currently
filled timestep. Once the window is full, it selects actions from the final
timestep.

## 7. Transformer sequence

Each timestep combines eight image tokens with 11 zero-initialized action slots.

```text
8 image tokens + 11 action slots = 19 tokens per timestep

[B, 6, 8, 512] + [B, 6, 11, 512]
                     |
                     v
               [B, 6, 19, 512]
                     |
                     v
                 [B, 114, 512]
```

## 8. Attention mask

The Transformer receives a `[114, 114]` causal attention mask. It prevents access
to future timesteps and disallowed action slots according to the RT-1
autoregressive constraints. The mask is constant and is created once when the
pipeline is initialized.

## 9. Transformer logits and token selection

```text
sequence:       float32 [B, 114, 512]
attention_mask: float32 [114, 114]
                         |
                         v
logits:         float32 [B, 114, 256]
```

The vocabulary contains 256 action bins. `argmax` selects the highest-scoring bin
at each action position, and the current timestep contributes the final 11 tokens
with shape `[B, 11]`.

## 10. Action decoding

| Token position | Output | Dimensions | Decoded range |
| ---: | --- | ---: | --- |
| 0 | `terminate_episode` | 1 | one-hot over three modes |
| 1-3 | `world_vector` | 3 | `[-1, 1]` each |
| 4-6 | `rotation_delta` | 3 | `[-pi/2, pi/2]` each |
| 7 | `gripper_closedness_action` | 1 | `[-1, 1]` |
| 8-9 | `base_displacement_vector` | 2 | `[-1, 1]` each |
| 10 | `base_displacement_vertical_rotation` | 1 | `[-pi, pi]` |

Continuous values are reconstructed by mapping token bins `0-255` linearly into
each action range:

```text
normalized = token / 255
value = normalized * (maximum - minimum) + minimum
```

For `terminate_episode`, token values `0`, `1`, and `2` map to three one-hot
modes. Values outside that set fall back to mode 0.

## 11. Complete episode inference

```bash
python onnx/validation/validate_episode.py \
  --episode-index 1 \
  --instruction "close middle drawer"
```

Omit `--instruction` to use the instruction in `metadata.json`. The output is:

```text
validation_artifacts/episode_00001/episode/onnx.json
```

It records the episode index, instruction, frame count, 11 action tokens per
frame, and decoded continuous actions.

## 12. Validation boundaries

The following stages can be compared independently with TensorFlow outputs:

- dtype conversion, crop, and resize
- USE word ids and embedding
- FiLM-EfficientNet features
- TokenLearner image tokens
- six-frame history
- Transformer sequence and attention mask
- Transformer logits
- action tokens and continuous actions

See [`../comparison/README.md`](../comparison/README.md) for commands, tolerances,
and the 66-frame Episode 1 result, and [validation.md](validation.md) for all 100
episodes.

## Current limitations

- `RT1ONNXPipeline` runs all four models with ONNX Runtime on the CPU.
  `RT1OpenVINOPipeline` runs the three policy models with OpenVINO on an Intel
  CPU or integrated GPU; USE Large `/5` stays on ONNX Runtime. Other devices have
  not been tested.
- RT-1 outputs end-effector and mobile-base actions, not individual arm-joint
  values.
- The MuJoCo view is a kinematic replay with computed joint angles, without
  objects or contacts.
