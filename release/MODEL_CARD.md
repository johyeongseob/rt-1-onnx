---
license: apache-2.0
library_name: onnx
pipeline_tag: robotics
tags:
  - robotics
  - rt-1
  - onnx
  - onnxruntime
  - openvino
  - vision-language-action
---

# RT-1 ONNX

ONNX conversion of Google's official TensorFlow RT-1 (`rt1main` checkpoint),
split into three policy modules, together with the USE Large `/5` instruction
encoder, and verified against the official TensorFlow policy on 100 recorded
Fractal RT-1 episodes.

![Episode 3 camera images, recorded motion, and RT-1 motion from TensorFlow, ONNX Runtime, and OpenVINO](https://raw.githubusercontent.com/johyeongseob/rt-1-onnx/main/assets/google_robot_demo.gif)

Episode 3, `move coke can near water bottle`. The two left columns are
recorded data. The four tiles on the right are RT-1 predictions, labeled with
the median time per policy step. This is a kinematic replay without objects or
contacts.

- Source code, conversion scripts, and documentation:
  <https://github.com/johyeongseob/rt-1-onnx>
- Paper: [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)
- Upstream implementation:
  [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)

This is an independent community conversion. It is not an official Google
product and is not endorsed by Google.

## Files

| File | Purpose | Inputs | Output |
| --- | --- | --- | --- |
| `film_efficientnet.onnx` | Language-conditioned image features | `image` `[N, 300, 300, 3]` float32, `context` `[N, 512]` float32 | `features` `[N, 9, 9, 512]` |
| `token_learner.onnx` | Eight image tokens per frame | `features` `[N, 9, 9, 512]` | `tokens` `[N, 8, 512]` |
| `transformer.onnx` | Action logits for a six-frame history | `sequence` `[B, 114, 512]`, `attention_mask` `[114, 114]` | `logits` `[B, 114, 256]` |
| `use_large_v5.onnx` | Instruction embedding | `token_ids` `[words]` int64 | `embedding` `[1, 512]` |
| `vocab.txt` | Vocabulary for the USE tokenizer | | |
| `test_data/episode_00001/` | 66 RGB frames, metadata, and official TensorFlow actions for Fractal Episode 1 | | |
| `SHA256SUMS` | SHA-256 checksums for every file above | | |

Instructions are encoded with Google's Universal Sentence Encoder Large `/5`.
`use_large_v5.onnx` contains its neural network; the text processing is
reimplemented in Python and matches the original model, including words outside
the vocabulary.

The USE tokenizer, image preprocessing, the six-frame rolling history, the Transformer attention
mask, and action decoding are implemented in Python and NumPy in the GitHub repository
(`onnx/rt1_pipeline.py`). The models are not usable on their own without that
glue code.

## Quick start

Python 3.11 or newer is required.

```bash
git clone https://github.com/johyeongseob/rt-1-onnx
cd rt-1-onnx
pip install -r requirements-inference.txt
python scripts/download_rt1_onnx.py
python scripts/checksums.py verify
pytest
```

`pytest` runs every frame of Fractal Episode 1 through the ONNX pipeline and
compares the result with the official TensorFlow output stored in
`test_data/episode_00001/tensorflow_reference.json`.

## Verification

The official TensorFlow policy and these ONNX models were compared on 100
recorded Fractal episodes: 4,183 frames and 46,013 action tokens.

| Runtime | Device | Precision | Median (ms) | p95 (ms) | Speedup vs ONNX Runtime | Different tokens (of 46,013) |
| --- | --- | --- | --- | --- | --- | --- |
| TensorFlow 2.14.0 (reference) | CPU | FP32 | 562.2 | 601.9 | – | – |
| ONNX Runtime 1.32.0 | CPU | FP32 | 86.2 | 124.6 | 1.0× | **0** |
| OpenVINO 2026.5.1 | CPU | FP32 | 28.6 | 38.8 | **3.0×** | **0** |
| OpenVINO 2026.5.1 | Integrated GPU | FP32 | 15.0 | 15.9 | **5.7×** | 1 (0.002%) |

On the integrated GPU, one token differs, by 2 of the 256 action bins. FP16 is
not recommended: it changes 231 tokens. See the
[validation results](https://github.com/johyeongseob/rt-1-onnx/blob/main/docs/validation.md).

Times cover one policy step without model loading or instruction encoding,
measured on an Intel Core Ultra X7 358H with Arc B390 graphics. Speedup is
relative to the ONNX Runtime median, because both runtimes execute the same ONNX
models. The TensorFlow time is not directly comparable: its policy runs the
Transformer 11 times per step, and the ONNX pipeline runs it once.

To verify file integrity after downloading:

```bash
sha256sum -c SHA256SUMS --ignore-missing
```

## Limitations and safety

- Equivalence was measured on recorded episodes. It does not certify task
  success or physical robot safety.
- Real-robot deployment requires independent safety controls, workspace
  limits, collision prevention, and emergency-stop systems.
- The policy was trained on the Everyday Robots mobile manipulator; actions are
  end-effector deltas in that robot's frame.

## License and attribution

- The ONNX policy models contain parameters converted from the official
  `rt1main` checkpoint distributed in
  [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)
  under the Apache License 2.0. Conversion does not change the provenance of
  those parameters. See `LICENSE` and `NOTICE`.
- `use_large_v5.onnx` and `vocab.txt` contain parameters and the vocabulary of
  Google's [Universal Sentence Encoder Large `/5`](https://www.kaggle.com/models/google/universal-sentence-encoder/tensorFlow2/large/2),
  converted from the original TensorFlow model under the Apache License 2.0.
- `test_data/` contains frames, an instruction, and metadata from the
  [Fractal RT-1 dataset](https://www.tensorflow.org/datasets/catalog/fractal20220817_data),
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The TensorFlow reference actions were produced by the official RT-1 policy.
- The demo GIF shows the
  [MuJoCo Menagerie Google robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot)
  (Apache License 2.0) and resized camera images from the same dataset
  (CC BY 4.0).

## Citation

```bibtex
@article{brohan2022rt1,
  title   = {RT-1: Robotics Transformer for Real-World Control at Scale},
  author  = {Brohan, Anthony and others},
  journal = {arXiv preprint arXiv:2212.06817},
  year    = {2022}
}
```
