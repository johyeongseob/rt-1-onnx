"""Download the RT-1 ONNX models and test data from the Hugging Face Hub.

Every file is checked against the checksums committed in release/SHA256SUMS
before it is copied into the local repository layout.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

from huggingface_hub import hf_hub_download

from release_files import DEFAULT_HF_REPO_ID
from release_files import HUB_FILES
from release_files import POLICY_MODELS
from release_files import TEST_DATA
from release_files import USE_MODEL
from release_files import local_path
from release_files import read_checksums
from release_files import sha256_file


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Download the RT-1 ONNX models and Episode 1 test data from "
          "the Hugging Face Hub and verify their SHA-256 checksums."
      )
  )
  parser.add_argument(
      "--repo-id",
      default=os.environ.get("RT1_ONNX_HF_REPO", DEFAULT_HF_REPO_ID),
      help="Hugging Face model repository (env: RT1_ONNX_HF_REPO).",
  )
  parser.add_argument(
      "--revision",
      default=os.environ.get("RT1_ONNX_HF_REVISION", "main"),
      help="Branch, tag, or commit to download (env: RT1_ONNX_HF_REVISION).",
  )
  parser.add_argument(
      "--only",
      choices=("all", "policy", "test-data", "use"),
      default="all",
      help="Subset of files to download.",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Replace local files whose checksum does not match.",
  )
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  selected = {
      "all": HUB_FILES,
      "policy": POLICY_MODELS,
      "test-data": TEST_DATA,
      "use": USE_MODEL,
  }[args.only]
  expected = read_checksums()

  failures = 0
  for name in sorted(selected):
    destination = local_path(name)
    if destination.is_file():
      if sha256_file(destination) == expected[name]:
        print(f"OK       {name} (already present)")
        continue
      if not args.force:
        print(
            f"MISMATCH {name}: {destination} exists with a different "
            "checksum. Use --force to replace it.",
            file=sys.stderr,
        )
        failures += 1
        continue

    cached = Path(hf_hub_download(
        repo_id=args.repo_id, filename=name, revision=args.revision
    ))
    actual = sha256_file(cached)
    if actual != expected[name]:
      print(
          f"MISMATCH {name}: expected {expected[name]}, received {actual}",
          file=sys.stderr,
      )
      failures += 1
      continue
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.download")
    shutil.copyfile(cached, temporary)
    temporary.replace(destination)
    print(f"OK       {name} -> {destination}")

  if failures:
    sys.exit(f"{failures} file(s) failed verification.")
  print(f"Downloaded and verified {len(selected)} files from {args.repo_id}.")


if __name__ == "__main__":
  main()
