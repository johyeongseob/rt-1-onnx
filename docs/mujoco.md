# MuJoCo Visualization

These tools replay RT-1 actions on the
[MuJoCo Menagerie Google robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot)
next to the recorded camera images.

Run all commands from the repository root after activating the environment
described in [setup.md](setup.md).

## 1. Prepare the robot model

Place the Menagerie `google_robot` directory here:

```text
models/mujoco_menagerie/google_robot/
```

For example:

```bash
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git \
  ~/mujoco_menagerie
mkdir -p models/mujoco_menagerie
cp -r ~/mujoco_menagerie/google_robot models/mujoco_menagerie/
```

## 2. Prepare an episode

Download the episode and its recorded robot state, then run the policy with the
runtimes to compare. TensorFlow and OpenVINO are optional. Run the last three
commands in the [inference environment](setup.md#inference-only) and all others
in this guide in the TensorFlow environment. The last one needs an Intel GPU:

```bash
python scripts/download_sample_episode.py --episode-index 3
python scripts/download_robot_state.py --episode-index 3
python comparison/benchmark_runtimes.py --runtime tensorflow --episodes 3
python comparison/benchmark_runtimes.py --runtime onnxruntime --episodes 3
python comparison/benchmark_runtimes.py --runtime openvino --episodes 3
python comparison/benchmark_runtimes.py --runtime openvino --device GPU \
  --episodes 3
```

## 3. Replay on the Google robot

This command creates the GIF shown in the README:

```bash
MUJOCO_GL=egl python visualization/mujoco/replay_google_robot.py \
  --episode-index 3 \
  --policy validation_artifacts/runtimes/tensorflow/episode_00003.json \
    "TensorFlow" "CPU, 562 ms" \
  --policy validation_artifacts/runtimes/onnxruntime/episode_00003.json \
    "ONNX Runtime" "CPU, 86 ms" \
  --policy validation_artifacts/runtimes/openvino_cpu_f32/episode_00003.json \
    "OpenVINO" "CPU, 29 ms" \
  --policy validation_artifacts/runtimes/openvino_gpu_f32/episode_00003.json \
    "OpenVINO" "iGPU, 15 ms" \
  --output assets/google_robot_demo.gif
```

The two left columns show the camera images and the recorded robot motion, with
the whole robot below. Each `--policy` adds a tile on the right and takes a
result file and two caption lines. The times in the captions come from the
results table in the
[README](../README.md#results). Without `--policy`, the script uses the official
TensorFlow result `official.json`.

`MUJOCO_GL=egl` renders without a display. The GIF plays at the recorded 3 Hz,
with four display frames per recorded frame.

## How the replay works

- The recorded motion follows the end-effector poses stored in the dataset.
- The policy motion starts from the same pose and adds up the RT-1 actions.
- Inverse kinematics converts both into joint angles.
- The real robot covers only part of each command before the next one arrives.
  This ratio is fitted on the recorded episode and applied to the policy
  actions.

## Limitations

The replay is kinematic. It contains no objects or contacts, and the policy
sees the recorded images rather than the result of its own actions. The joint
angles are computed, not recorded. The replay must not be used to assess robot
safety or task success.
