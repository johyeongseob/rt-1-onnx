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
- **End-to-end:** action tokens and continuous actions for every frame of 100
  recorded Fractal episodes

## End-to-end result

Every runtime processed Fractal Episodes 1 to 100: 4,183 frames with 11 action
tokens each, 46,013 tokens in total. The language embeddings stored in the
dataset were used, and the results were compared with the official TensorFlow
policy.

| Runtime | Device | Precision | Different tokens | Maximum absolute action error |
| --- | --- | --- | --- | --- |
| ONNX Runtime 1.32.0 | CPU | FP32 | 0 | 2.4e-07 |
| OpenVINO 2026.5.1 | CPU | FP32 | 0 | 2.4e-07 |
| OpenVINO 2026.5.1 | Integrated GPU | FP32 | 1 | 0.025 |
| OpenVINO 2026.5.1 | Integrated GPU | FP16 | 231 | 0.996 |

On the CPU, both runtimes select the same action token as TensorFlow every time.
On the integrated GPU, changing only the precision from FP16 to FP32 reduces the
different tokens from 231 to 1, so FP16 causes nearly all of them. The remaining
one is 2 bins of arm pitch, about 1.4°, in frame 6 of Episode 10.

The automated tests repeat the ONNX Runtime comparison for the 66 frames of
Episode 1, starting from the instruction text. The results do not validate
physical robot safety or task success.

## Running the validation

Compare one runtime with the stored TensorFlow output. The episodes and their
TensorFlow references must exist locally:

```bash
python comparison/benchmark_runtimes.py --runtime openvino --episodes 1 3
```

Add `--device GPU` for an Intel integrated GPU and `--precision f16` for FP16.

See [`../comparison/README.md`](../comparison/README.md) for module-level
commands, expected tensor shapes, tolerances, and artifact paths.
