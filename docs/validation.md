# TensorFlow-ONNX Output Equivalence Validation

This document describes how the converted ONNX RT-1 pipeline was compared with
the official TensorFlow implementation from input preparation through the final
robot actions.

## Validation scope

- **Image preprocessing:** dtype conversion, crop, and 300 x 300 resize
- **Language:** ONNX USE Large `/5` output versus the official 512-dimensional
  language embedding stored in the dataset
- **Vision:** FiLM-EfficientNet output, TokenLearner output, and six-frame image
  history
- **Transformer:** input sequence, causal attention mask, and logits
- **Action:** 11 action tokens and decoded continuous actions
- **End-to-end:** action tokens and continuous actions for every frame of a real
  Fractal episode

## End-to-end result

Both pipelines processed all 66 frames of Fractal Episode 1 with the instruction
`close middle drawer`.

```text
Frames compared: 66
Token mismatch frames: []
Action mismatches: []
Maximum absolute action error: 2.384185791015625e-07
Match: True
```

The result shows that the ONNX-only pipeline produces effectively identical
actions to the official reference across the recorded episode. It does not
validate physical robot safety or task success.

## Running the validation

See [`../comparison/README.md`](../comparison/README.md) for module-level
commands, expected tensor shapes, tolerances, and artifact paths.
