# RT-1 ONNX

An open-source project that converts Google's official TensorFlow RT-1 policy
into a portable ONNX inference pipeline and verifies output equivalence on real
RT-1 robot episodes. The goal is to make RT-1 easier to reproduce, inspect, and
extend across different hardware and runtime environments.

## Demo

The following demo replays Episode 3, `move coke can near water bottle`, on the
[MuJoCo Menagerie Google robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot).
The first two columns are recorded data. The other three are RT-1 predictions,
labeled with the median time per policy step.

![Episode 3 camera images, recorded motion, and RT-1 motion from TensorFlow, ONNX Runtime, and OpenVINO](assets/google_robot_demo.gif)

This is a kinematic replay without objects or contacts. The policy sees the
recorded images, not the result of its own actions.

Robot model: MuJoCo Menagerie (Apache 2.0). Camera images:
[Fractal RT-1 dataset](https://www.tensorflow.org/datasets/catalog/fractal20220817_data)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), resized.

## Inference pipeline

The pipeline connects a natural-language instruction and camera observations to
four ONNX models and produces 11 robot action values. See the
[inference pipeline documentation](docs/pipeline.md) for the complete data flow.

![RT-1 ONNX inference architecture](assets/rt1_onnx_architecture.svg)

## Results

The official TensorFlow policy and the converted ONNX models were compared on
100 recorded Fractal episodes: 4,183 frames and 46,013 action tokens.

| Runtime | Device | Precision | Median (ms) | p95 (ms) | Speedup | Different tokens (of 46,013) |
| --- | --- | --- | --- | --- | --- | --- |
| TensorFlow 2.14.0 (reference) | CPU | FP32 | 562.2 | 601.9 | 1.0× | – |
| ONNX Runtime 1.18.1 | CPU | FP32 | 103.8 | 139.5 | 5.4× | **0** |
| OpenVINO 2026.4.1 | CPU | FP32 | 29.3 | 44.1 | 19.2× | **0** |
| OpenVINO 2026.4.1 | Integrated GPU | FP16 | 14.1 | 15.6 | 39.9× | 231 (0.50%) |

- **CPU:** both runtimes reproduce every TensorFlow action token.
- **Integrated GPU:** 223 frames (5.3%) contain at least one different token.
  Most differ by 1 to 3 of the 256 action bins, but the gripper command changed
  from almost still to fully open in two frames.
- **Time:** one policy step, from an image in memory to 11 decoded actions. It
  excludes model loading and instruction encoding. RT-1 controls the robot at
  3 Hz, which leaves about 333 ms per step.
- **Speedup:** relative to the TensorFlow median. Part of it comes from the
  pipeline: the TensorFlow policy runs its Transformer 11 times per step, and
  the ONNX pipeline runs it once.
- **System:** Intel Core Ultra X7 358H with Arc B390 graphics, WSL2 Ubuntu
  24.04, AC power.

## Verify it yourself

The converted models and the Episode 1 test data are published on the
[Hugging Face Hub](https://huggingface.co/johyeongseob/rt-1-onnx). TensorFlow is
not required.

```bash
git clone https://github.com/johyeongseob/rt-1-onnx.git
cd rt-1-onnx
pip install -r requirements-inference.txt
python scripts/download_rt1_onnx.py
python scripts/checksums.py verify
pytest
```

The checksums confirm that the files are intact. `pytest` compares the ONNX
actions with the official TensorFlow output for all 66 frames of Episode 1.

To convert the models yourself, see [ONNX conversion](docs/onnx_conversion.md).

## Documentation

- [Environment setup](docs/setup.md)
- [Model and dataset downloads](docs/downloads.md)
- [ONNX conversion and inference](docs/onnx_conversion.md)
- [Inference pipeline](docs/pipeline.md)
- [TensorFlow-ONNX validation](docs/validation.md)
- [MuJoCo visualization](docs/mujoco.md)
- [Detailed comparison commands](comparison/README.md)

## Scope and safety

This is an independent project, not an official Google product. Matching the
TensorFlow output does not make the policy safe for a real robot; see
[SECURITY.md](SECURITY.md) before any deployment.

## Related material

- [RT-1 paper review and architecture notes (Korean)](https://johyeongseob.tistory.com/109)

## References

**Models and data**

- [RT-1 paper](https://arxiv.org/abs/2212.06817)
- [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)
- [google-research/tensor2robot](https://github.com/google-research/tensor2robot)
- [Universal Sentence Encoder Large `/5`](https://www.kaggle.com/models/google/universal-sentence-encoder/tensorFlow2/large/2)
- [Fractal RT-1 dataset](https://www.tensorflow.org/datasets/catalog/fractal20220817_data)

**Tools**

- [ONNX](https://onnx.ai/)
- [tf2onnx](https://github.com/onnx/tensorflow-onnx)
- [ONNX Runtime](https://onnxruntime.ai/)
- [OpenVINO](https://docs.openvino.ai/)
- [MuJoCo](https://mujoco.org/)
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)

## License

The original code in this project is released under the
[Apache License 2.0](LICENSE.md). Third-party code, models, and datasets,
including the Google source code under `official/`, keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
