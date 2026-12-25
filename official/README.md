# Official TensorFlow Models

Google's original RT-1 and Universal Sentence Encoder (USE) Large `/5`. They are
the source of the ONNX conversion and the reference that the ONNX results are
compared with. They are not needed to run the converted ONNX models.

## Contents

| Path | Origin | Purpose |
| --- | --- | --- |
| `robotics_transformer/` | Google | RT-1 source code |
| `tensor2robot/` | Google, with TensorFlow 2.x changes | Library used by RT-1 |
| `use_large_v5/` | Google, downloaded separately | Turns an instruction into the 512-dimensional embedding used by RT-1 |
| `validation/` | This project | Runs the official models and saves the reference results |
| `*_checkpoint.py` | This project | Load the RT-1 checkpoint into individual modules |

Sources:

- RT-1: [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)
- Tensor2Robot: [google-research/tensor2robot](https://github.com/google-research/tensor2robot)
- USE Large `/5`: [google/universal-sentence-encoder](https://www.kaggle.com/models/google/universal-sentence-encoder/tensorFlow2/large/2)

The source code and licenses of the first two are included in this repository.
Pretrained weights are excluded from Git because of their size.

## 1. Set up the environment

Follow [docs/setup.md](../docs/setup.md) to prepare WSL2, Python 3.10, and the
dependencies. Then activate the environment and enter the repository:

```bash
source ~/venvs/rt1-tensorflow/bin/activate
cd /mnt/c/Users/<username>/Desktop/rt-1-onnx
```

Run all commands below from the repository root.

## 2. Download the RT-1 checkpoint

The weights are stored in Google's repository, partly with
[Git LFS](https://git-lfs.com/). This project uses the `rt1main` checkpoint
(about 570 MB) and the EfficientNet-B3 files (about 90 MB).

```bash
sudo apt install -y git-lfs

GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 \
  https://github.com/google-research/robotics_transformer.git \
  ~/robotics_transformer
git -C ~/robotics_transformer lfs pull --include "trained_checkpoints/rt1main/**"

mkdir -p official/robotics_transformer/trained_checkpoints
cp -r ~/robotics_transformer/trained_checkpoints/rt1main \
  official/robotics_transformer/trained_checkpoints/
cp -r ~/robotics_transformer/film_efficientnet/efficientnet_checkpoints \
  official/robotics_transformer/film_efficientnet/
```

Check that the weights were downloaded:

```bash
ls -l official/robotics_transformer/trained_checkpoints/rt1main
```

`ckpt-424760.data-00000-of-00001` must be 423,721,772 bytes. A file of about
130 bytes is only a Git LFS pointer.

## 3. Download USE Large /5

The dataset already stores an embedding for every instruction, so this model is
not needed to run the validators. It is needed to convert USE to ONNX and to
check the converted model.

The download is about 550 MB. The Kaggle page labels the TensorFlow 2 `large`
variation as version 2; it is the model published on TensorFlow Hub as
`universal-sentence-encoder-large/5`, under the Apache License 2.0.

```bash
mkdir -p official/use_large_v5
curl -L --fail -o official/use_large_v5/use.tar.gz \
  https://www.kaggle.com/api/v1/models/google/universal-sentence-encoder/tensorFlow2/large/2/download
echo "2f5edf452025745e79822069fe8027ddbc682a06ddd8b2bf7b68bd48ab349b2e  official/use_large_v5/use.tar.gz" \
  | sha256sum -c
tar -xzf official/use_large_v5/use.tar.gz -C official/use_large_v5
rm official/use_large_v5/use.tar.gz
```

Expected layout:

```text
official/use_large_v5/
|-- saved_model.pb
`-- variables/
    |-- variables.data-00000-of-00001
    `-- variables.index
```

## 4. Check the setup

Run the official action tokenizer test:

```bash
(cd official && python -m robotics_transformer.tokenizers.action_tokenizer_test)
```

Expected result:

```text
Ran 9 tests

OK (skipped=1)
```

Load USE Large `/5`:

```bash
python - <<'PY'
import tensorflow as tf

model = tf.saved_model.load("official/use_large_v5")
print(model(["pick rxbar chocolate"]).shape)
PY
```

Expected result:

```text
(1, 512)
```

## Changes to Tensor2Robot

The included copy already contains both changes; no action is required.

- `utils/tensorspec_utils.py`: the original relied on `tensorflow.contrib`,
  which TensorFlow 2.x removed. It now uses:

  ```python
  from tensorflow.python.util import nest

  TSPEC = tf.TensorSpec
  ```

- `proto/t2r_pb2.py`: generated from `proto/t2r.proto`. To generate it again:

  ```bash
  (cd official && python -m grpc_tools.protoc \
    -I . --python_out=. tensor2robot/proto/t2r.proto)
  ```
