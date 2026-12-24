"""Files distributed in the RT-1 ONNX release and their local repository paths.

Release paths are the canonical names used on the Hugging Face Hub and in
`release/SHA256SUMS`. Local paths are where the inference pipeline, validation
scripts, and tests expect the same files inside this repository.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


REPOSITORY_DIR = Path(__file__).resolve().parent.parent
CHECKSUM_FILE = REPOSITORY_DIR / "release" / "SHA256SUMS"
DEFAULT_HF_REPO_ID = "johyeongseob/rt-1-onnx"
TEST_EPISODE = "episode_00001"
TEST_EPISODE_FRAMES = 66
CHUNK_SIZE = 1024 * 1024

_LOCAL_EPISODE_DIR = f"data/fractal_samples/{TEST_EPISODE}"
_RELEASE_EPISODE_DIR = f"test_data/{TEST_EPISODE}"

# Policy models published in the release repository.
POLICY_MODELS = {
    "film_efficientnet.onnx": "models/film_efficientnet/film_efficientnet.onnx",
    "token_learner.onnx": "models/token_learner/token_learner.onnx",
    "transformer.onnx": "models/transformer/transformer.onnx",
}

# Pinned USE Large /5 conversion. It is downloaded from its original publisher
# by scripts/download_use_model.py and is checksummed here, not re-hosted.
USE_MODEL = {
    "external/universal_sentence_encoder_large_5/model.onnx": (
        "models/universal_sentence_encoder_large_onnx/5/model.onnx"
    ),
}

# Real Fractal Episode 1 input and the official TensorFlow reference output.
TEST_DATA = {
    f"{_RELEASE_EPISODE_DIR}/metadata.json": (
        f"{_LOCAL_EPISODE_DIR}/metadata.json"
    ),
    f"{_RELEASE_EPISODE_DIR}/tensorflow_reference.json": (
        "tests/fixtures/episode_00001_tensorflow.json"
    ),
    **{
        f"{_RELEASE_EPISODE_DIR}/frames/frame_{index:04d}.png": (
            f"{_LOCAL_EPISODE_DIR}/frames/frame_{index:04d}.png"
        )
        for index in range(TEST_EPISODE_FRAMES)
    },
}

RELEASE_FILES = {**POLICY_MODELS, **USE_MODEL, **TEST_DATA}
HUB_FILES = {**POLICY_MODELS, **TEST_DATA}


def local_path(release_path: str) -> Path:
  return REPOSITORY_DIR / RELEASE_FILES[release_path]


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as file:
    while chunk := file.read(CHUNK_SIZE):
      digest.update(chunk)
  return digest.hexdigest()


def read_checksums(path: Path = CHECKSUM_FILE) -> dict[str, str]:
  """Parse a `sha256sum`-compatible checksum file."""
  checksums = {}
  for line_number, line in enumerate(
      path.read_text("utf-8").splitlines(), start=1
  ):
    if not line.strip():
      continue
    digest, separator, name = line.partition("  ")
    if not separator or len(digest) != 64:
      raise ValueError(f"{path}:{line_number}: malformed checksum line.")
    checksums[name] = digest
  return checksums


def write_checksums(checksums: dict[str, str], path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  lines = [f"{checksums[name]}  {name}\n" for name in sorted(checksums)]
  with path.open("w", encoding="utf-8", newline="\n") as file:
    file.writelines(lines)


__all__ = [
    "CHECKSUM_FILE",
    "DEFAULT_HF_REPO_ID",
    "HUB_FILES",
    "POLICY_MODELS",
    "RELEASE_FILES",
    "REPOSITORY_DIR",
    "TEST_DATA",
    "USE_MODEL",
    "local_path",
    "read_checksums",
    "sha256_file",
    "write_checksums",
]
