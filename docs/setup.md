# Environment Setup

This guide describes the reference environment used to execute the official
TensorFlow RT-1 policy, convert it to ONNX, and validate numerical equivalence.

## Inference only

Running the converted models needs neither TensorFlow nor the environment below.
Use Python 3.11 or newer in a separate virtual environment; Ubuntu 24.04 provides
Python 3.12:

```bash
sudo apt install -y python3.12-venv
python3.12 -m venv ~/venvs/rt1-inference
source ~/venvs/rt1-inference/bin/activate
python -m pip install -r requirements-inference.txt
```

Do not install both requirements files in one environment: they pin different
ONNX Runtime versions. The rest of this guide covers conversion and reference
validation.

## Validated environment

| Component | Version |
| --- | --- |
| Host OS | Windows with WSL2 |
| Linux distribution | Ubuntu 22.04 (conversion), Ubuntu 24.04 (100-episode validation) |
| Python | 3.10 |
| TensorFlow | 2.14.0 |
| TensorFlow Probability | 0.22.1 |
| TF-Agents | 0.18.0 |
| TensorFlow Datasets | 4.9.4 |
| ONNX Runtime | 1.18.1 |
| tf2onnx | 1.17.0 |
| MuJoCo | 3.11.0 |

The Python dependencies of this environment are pinned in [`requirements.txt`](../requirements.txt).

## Recommended layout

Keep the virtual environment in the WSL Linux filesystem and the repository and
large artifacts on the Windows filesystem:

```text
~/venvs/rt1-tensorflow/
/mnt/c/Users/<username>/Desktop/rt-1-onnx/
```

Creating the environment under `/mnt/c` can reduce performance and compatibility
because Python must access many small package files through the mounted Windows
filesystem.

## 1. Start Ubuntu 22.04

Run these commands in Windows PowerShell:

```powershell
wsl --list --verbose
wsl -d Ubuntu-22.04
```

Then verify the distribution inside Ubuntu:

```bash
lsb_release -a
```

The `wsl` command belongs to Windows PowerShell. Do not install or invoke it from
inside the Ubuntu shell.

## 2. Install system packages

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev build-essential
```

## 3. Create the virtual environment

```bash
mkdir -p ~/venvs
python3.10 -m venv ~/venvs/rt1-tensorflow
source ~/venvs/rt1-tensorflow/bin/activate
python --version
```

To reuse the environment later:

```bash
source ~/venvs/rt1-tensorflow/bin/activate
```

## 4. Enter the repository

```bash
cd /mnt/c/Users/<username>/Desktop/rt-1-onnx
```

## 5. Install Python dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` covers TensorFlow, ONNX conversion and its checks, and MuJoCo
visualization. Requirements files inside the vendored upstream
directories are retained for reference and are not the project installation
entry point.

## 6. Verify important versions

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
python -c "import onnxruntime as ort; print(ort.__version__)"
python -c "import tf2onnx; print(tf2onnx.__version__)"
python -c "import mujoco; print(mujoco.__version__)"
```

## 7. Prepare sources, models, and data

The following paths must exist for conversion and reference validation:

```text
official/robotics_transformer/
official/tensor2robot/
official/robotics_transformer/trained_checkpoints/rt1main/
official/use_large_v5/
```

Follow [`official/README.md`](../official/README.md) to download the RT-1
checkpoint and USE Large `/5` and to check the official setup. Then follow [downloads.md](downloads.md) and
[onnx_conversion.md](onnx_conversion.md).

## Deactivate the environment

```bash
deactivate
```

The steps above use Ubuntu 22.04, where the RT-1 policy models were converted.
The 100-episode validation ran on Ubuntu 24.04 with the same Python package
versions. Ubuntu 24.04 does not package Python 3.10, so it was installed with
[uv](https://docs.astral.sh/uv/). Native Windows may support parts of the
project. Record package versions, execution providers, and numerical tolerances
when testing other environments.
