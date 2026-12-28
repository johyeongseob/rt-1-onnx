# RT-1 ONNX

Google's official TensorFlow RT-1 robot policy, converted to ONNX and verified
against the original on 100 recorded robot episodes. It turns an instruction and
camera images into robot actions without TensorFlow, on ONNX Runtime or OpenVINO.

**[Models on Hugging Face](https://huggingface.co/johyeongseob/rt-1-onnx)** |
[RT-1 paper](https://arxiv.org/abs/2212.06817) |
[Documentation](#documentation)

## Demo

![Episode 3 camera images, recorded motion, and RT-1 motion from TensorFlow, ONNX Runtime, and OpenVINO](assets/google_robot_demo.gif)

Episode 3, `move coke can near water bottle`. The two left columns are
recorded data. The four tiles on the right are RT-1 predictions, labeled with
the median time to compute one action. All tiles play at the robot's 3 Hz
control rate.

This is a kinematic replay without objects or contacts. The policy sees the
recorded images, not the result of its own actions.

<sub>Robot model:
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot)
(Apache 2.0). Camera images:
[Fractal RT-1 dataset](https://www.tensorflow.org/datasets/catalog/fractal20220817_data)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), resized.</sub>

## Results

The official TensorFlow policy and the converted ONNX models were compared on
100 recorded Fractal episodes: 4,183 frames with 11 action tokens each.

| Runtime | Device | Precision | Median (ms) | p95 (ms) | Speedup vs ONNX Runtime | Different tokens (of 46,013) |
| --- | --- | --- | --- | --- | --- | --- |
| TensorFlow 2.14.0 (reference) | CPU | FP32 | 562.2 | 601.9 | – | – |
| ONNX Runtime 1.32.0 | CPU | FP32 | 86.2 | 124.6 | 1.0× | **0** |
| OpenVINO 2026.5.1 | CPU | FP32 | 28.6 | 38.8 | **3.0×** | **0** |
| OpenVINO 2026.5.1 | Integrated GPU | FP32 | 15.0 | 15.9 | **5.7×** | 1 (0.002%) |

- **Speedup:** the TensorFlow time is not directly comparable, because its policy
  runs the Transformer 11 times per step and the ONNX pipeline runs it once.
- **Time:** one policy step, from an image in memory to 11 decoded actions,
  without model loading and instruction encoding.
- **System:** Intel Core Ultra X7 358H with Arc B390 graphics, WSL2 Ubuntu
  24.04, AC power. Measured with
  [`benchmark_runtimes.py`](comparison/benchmark_runtimes.py).

## Quick start

Python 3.11 or newer is required.

```bash
git clone https://github.com/johyeongseob/rt-1-onnx.git
cd rt-1-onnx
pip install -r requirements-inference.txt
python scripts/download_rt1_onnx.py
```

The last command downloads the models and the Episode 1 test data from the
[Hugging Face Hub](https://huggingface.co/johyeongseob/rt-1-onnx) and checks
their SHA-256 checksums.

### Verify the result

```bash
pytest
```

This compares the ONNX actions with the official TensorFlow output for all 66
frames of Episode 1.

### Use the policy

Save this as a Python file in the repository root:

```python
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "onnx")
from rt1_pipeline import RT1ONNXPipeline
from rt1_policy import RT1ONNXPolicy

policy = RT1ONNXPolicy(RT1ONNXPipeline(
    "models/film_efficientnet/film_efficientnet.onnx",
    "models/token_learner/token_learner.onnx",
    "models/transformer/transformer.onnx",
))
policy.reset("close middle drawer")

# Call step() once for every new camera image.
image = Image.open("data/fractal_samples/episode_00001/frames/frame_0000.png")
tokens, actions = policy.step(np.array(image.convert("RGB")))
print(actions["world_vector"], actions["gripper_closedness_action"])
```

To use OpenVINO, replace `RT1ONNXPipeline` with `RT1OpenVINOPipeline` from
`openvino_pipeline`. It runs on the CPU by default; pass `device="GPU"` for an
Intel integrated GPU.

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

**Related material**

- [RT-1 paper review and architecture notes (Korean)](https://johyeongseob.tistory.com/109)

## License

The original code in this project is released under the
[Apache License 2.0](LICENSE.md). Third-party code, models, and datasets,
including the Google source code under `official/`, keep their own licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
