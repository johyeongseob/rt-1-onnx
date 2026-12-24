# Model and Dataset Downloads

This guide downloads the Universal Sentence Encoder model and selected Fractal
episodes required for RT-1 ONNX inference and validation. Run commands from the
repository root after completing [environment setup](setup.md).

## ONNX Universal Sentence Encoder Large /5

RT-1 uses USE Large `/5` to convert natural-language instructions into
512-dimensional embeddings. The ONNX-only pipeline uses a community conversion
of the original TensorFlow Hub model; the TensorFlow SavedModel is not required
for normal ONNX inference.

```bash
python scripts/download_use_model.py
```

Output:

```text
models/universal_sentence_encoder_large_onnx/5/
|-- model.onnx
`-- download_metadata.json
```

The downloader uses the following conversion and verifies its SHA-256 checksum:

- ONNX model: <https://huggingface.co/SamLowe/universal-sentence-encoder-large-5-onnx>
- Original model: <https://tfhub.dev/google/universal-sentence-encoder-large/5>
- SHA-256: `d267b0955793f866593e49ba58474fb57f5314cf757ec0945127c521c569b22f`

`RT1ONNXPipeline` registers the ONNX Runtime Extensions tokenizer operator and
passes instruction strings directly to the model. The model is approximately
562 MiB and is ignored by Git. See
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for distribution terms.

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
models/universal_sentence_encoder_large_onnx/5/model.onnx
data/fractal_samples/episode_00001/frames/
data/fractal_samples/episode_00001/metadata.json
```

See [ONNX conversion and inference](onnx_conversion.md) for the policy models.
