# Model and Dataset Downloads

This guide covers the ONNX models and the selected Fractal episodes required for RT-1 ONNX inference and validation. Run commands from the
repository root after completing [environment setup](setup.md).

## ONNX models

The models are not published yet. Until then, create them locally as described
in [ONNX conversion](onnx_conversion.md). After publication, one command will
download the four ONNX models, the USE vocabulary, and the Episode 1 test data
from the Hugging Face Hub and verify their SHA-256 checksums:

```bash
python scripts/download_rt1_onnx.py
```

The original TensorFlow models are needed only for conversion and reference
validation. See [`official/README.md`](../official/README.md).

## Fractal RT-1 episodes

Validation uses the public `fractal20220817_data` dataset:

- Version: `0.1.0`
- Catalog: <https://www.tensorflow.org/datasets/catalog/fractal20220817_data>
- GCS source: `gs://gresearch/robotics/fractal20220817_data/0.1.0`

The complete dataset is approximately 111 GiB. The downloader reads only the
requested episodes and writes them in the local sample format.

Download one zero-based episode index:

```bash
python scripts/download_sample_episode.py --episode-index 1
```

Download an inclusive range:

```bash
python scripts/download_sample_episode.py --start-index 2 --end-index 10
```

Omit the index to find the first successful episode within the configured scan
range:

```bash
python scripts/download_sample_episode.py
```

Output layout:

```text
data/fractal_samples/episode_00001/
|-- frames/frame_0000.png
|-- language_embedding.npy
|-- metadata.json
`-- steps.json
```

| File | Purpose |
| --- | --- |
| `frames/frame_*.png` | Time-ordered RGB camera observations |
| `language_embedding.npy` | Stored 512-dimensional language embedding |
| `metadata.json` | Episode index, instruction, and metadata |
| `steps.json` | Recorded timestep information and actions |

Existing episode directories are skipped rather than overwritten. Downloaded
data is ignored by Git and remains subject to the original dataset terms.

## Minimum files for Episode 1 inference

```text
models/film_efficientnet/film_efficientnet.onnx
models/token_learner/token_learner.onnx
models/transformer/transformer.onnx
models/use_large_v5/use_large_v5.onnx
models/use_large_v5/vocab.txt
data/fractal_samples/episode_00001/frames/
data/fractal_samples/episode_00001/metadata.json
```

See [ONNX conversion and inference](onnx_conversion.md) to run them.
