# RT-1 ONNX

An open-source project that converts Google's official TensorFlow RT-1 policy
into a portable ONNX inference pipeline and verifies output equivalence on real
RT-1 robot episodes. The goal is to make RT-1 easier to reproduce, inspect, and
extend across different hardware and runtime environments.

## Demo

The following demo replays Episode 3, `move coke can near water bottle`, on the
[MuJoCo Menagerie Google robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot).
From left to right: the recorded camera images, the recorded robot motion, and
the motion produced by the ONNX RT-1 actions.

![Episode 3 camera images, recorded motion, and ONNX RT-1 motion on the Google robot](visualization_artifacts/episode_00003/google_robot_onnx.gif)

This is a kinematic replay without objects or contacts. The policy sees the
recorded images, not the result of its own actions.

## Inference pipeline

The pipeline connects a natural-language instruction and camera observations to
four ONNX models and produces 11 robot action values. See the
[inference pipeline documentation](docs/pipeline.md) for the complete data flow.

![RT-1 ONNX inference architecture](assets/rt1_onnx_architecture.svg)

## Current status

- Reproduced the official TensorFlow RT-1 environment on WSL2 Ubuntu 22.04
- Converted the official `rt1main` checkpoint into modular ONNX models
- Added ONNX USE Large `/5` for instruction-based, ONNX-only inference
- Implemented image preprocessing, six-frame history, Transformer input and
  attention-mask construction, and action decoding in NumPy/Python
- Compared intermediate TensorFlow and ONNX outputs module by module
- Verified end-to-end action equivalence on a complete Fractal episode
- Added a CLI for selecting an episode and entering a custom instruction
- Saved per-frame action tokens and continuous actions as JSON
- Added a MuJoCo-based visualization of camera observations and ONNX actions
- Published conversion, validation, download, and visualization tools

## Roadmap

1. Use inverse kinematics to convert RT-1 end-effector actions into joint values
   for a virtual 6-DOF robot arm.
2. Evaluate OpenVINO for faster RT-1 ONNX inference on edge hardware.

## Equivalence result

The complete 66-frame Fractal Episode 1 with the instruction
`close middle drawer` was evaluated with both the official TensorFlow RT-1
policy and the converted ONNX pipeline.

```text
Frames compared: 66
Token mismatch frames: 0
Continuous-action mismatches: 0
Maximum absolute action error: 2.38e-07
Result: Match
```

This demonstrates that the ONNX policy produces effectively identical actions
to the official TensorFlow reference for the recorded episode. It does not
certify physical robot safety or task success.

## Verify it yourself

Once the policy models and Episode 1 test data are published on the Hugging
Face Hub, the following steps download and verify them without TensorFlow.
Until then, generate the models locally as described in
[ONNX conversion](docs/onnx_conversion.md) and run only the last two commands.

```bash
pip install -r requirements-inference.txt
python scripts/download_use_model.py
python scripts/download_rt1_onnx.py
python scripts/checksums.py verify
pytest
```

Every downloaded file is checked against [`release/SHA256SUMS`](release/SHA256SUMS).
`pytest` runs all 66 frames through the ONNX pipeline and compares the action
tokens and continuous actions with the official TensorFlow output in
[`tests/fixtures/episode_00001_tensorflow.json`](tests/fixtures/episode_00001_tensorflow.json).
The same checks run in [GitHub Actions](.github/workflows/ci.yml).

## Documentation

- [Environment setup](docs/setup.md)
- [Model and dataset downloads](docs/downloads.md)
- [ONNX conversion and inference](docs/onnx_conversion.md)
- [Inference pipeline](docs/pipeline.md)
- [TensorFlow-ONNX validation](docs/validation.md)
- [MuJoCo visualization](docs/mujoco.md)
- [Detailed comparison commands](comparison/README.md)

## Repository layout

```text
rt-1-onnx/
|-- assets/                   # Images used by the README and documentation
|-- comparison/               # TensorFlow-ONNX comparison tools
|-- data/                     # Downloaded Fractal episodes (ignored by Git)
|-- docs/                     # Setup, conversion, pipeline, and visualization docs
|-- models/                   # USE and generated ONNX models (ignored by Git)
|-- official/                 # Official TensorFlow RT-1 sources and validators
|-- onnx/                     # ONNX converters, pipeline, and validators
|-- scripts/                  # Model and episode download tools
|-- validation_artifacts/     # Intermediate tensors and JSON results
|-- visualization/            # Camera and MuJoCo visualization tools
|-- visualization_artifacts/  # Generated GIFs; only selected demos are tracked
|-- CONTRIBUTING.md
|-- LICENSE.md
|-- SECURITY.md
|-- THIRD_PARTY_NOTICES.md
`-- requirements.txt
```

## Scope and safety

- Real-robot deployment requires independent safety controls, workspace limits,
  collision prevention, emergency-stop systems, and task-specific validation.
- The MuJoCo output is a kinematic replay on the Google robot model, not a
  physical simulation of the task.
- This repository is not an official Google product or official ONNX port.

See [SECURITY.md](SECURITY.md) for vulnerability reporting and robot-safety
guidance.

## Related material

- [RT-1 paper review and architecture notes (Korean)](https://johyeongseob.tistory.com/109)

## References

- [RT-1 paper](https://arxiv.org/abs/2212.06817)
- [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)
- [google-research/tensor2robot](https://github.com/google-research/tensor2robot)
- [Universal Sentence Encoder Large `/5`](https://tfhub.dev/google/universal-sentence-encoder-large/5)
- [ONNX conversion of USE Large `/5`](https://huggingface.co/SamLowe/universal-sentence-encoder-large-5-onnx)
- [Fractal RT-1 dataset](https://www.tensorflow.org/datasets/catalog/fractal20220817_data)
- [ONNX](https://onnx.ai/)
- [tf2onnx](https://github.com/onnx/tensorflow-onnx)
- [ONNX Runtime](https://onnxruntime.ai/)
- [ONNX Runtime Extensions](https://github.com/microsoft/onnxruntime-extensions)
- [MuJoCo](https://mujoco.org/)

## License

Original code written for this project is released under the Apache License 2.0.
See [LICENSE.md](LICENSE.md).

External code, models, checkpoints, and datasets remain subject to their
original distribution terms. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and license
details. Google source code under `official/` retains the original copyright and
license notices included in its respective directories.
