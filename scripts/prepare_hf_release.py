"""Stage the Hugging Face Hub release folder for the RT-1 ONNX models.

The staged folder mirrors the Hub repository layout. Every staged file is
verified against release/SHA256SUMS. Uploading is a separate, explicit step.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

from release_files import CHECKSUM_FILE
from release_files import DEFAULT_HF_REPO_ID
from release_files import HUB_FILES
from release_files import REPOSITORY_DIR
from release_files import local_path
from release_files import read_checksums
from release_files import sha256_file
from release_files import write_checksums


DEFAULT_OUTPUT_DIR = REPOSITORY_DIR / "release" / "hf_staging"
METADATA_FILES = {
    "README.md": REPOSITORY_DIR / "release" / "MODEL_CARD.md",
    "LICENSE": REPOSITORY_DIR / "official" / "robotics_transformer" / "LICENSE",
    "NOTICE": REPOSITORY_DIR / "THIRD_PARTY_NOTICES.md",
}


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Stage and verify the Hugging Face Hub release folder."
  )
  parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
  parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID)
  return parser.parse_args()


def main() -> None:
  args = _parse_args()
  output_dir = args.output_dir.expanduser().resolve()
  expected = read_checksums()

  failures = []
  for name in sorted(HUB_FILES):
    source = local_path(name)
    if not source.is_file():
      failures.append(f"MISSING  {name} ({source})")
    elif sha256_file(source) != expected[name]:
      failures.append(f"MISMATCH {name} ({source})")
  if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit("Fix the files above or regenerate release/SHA256SUMS first.")

  if output_dir.exists():
    shutil.rmtree(output_dir)
  for name in sorted(HUB_FILES):
    destination = output_dir / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local_path(name), destination)
  for name, source in METADATA_FILES.items():
    shutil.copyfile(source, output_dir / name)
  write_checksums(
      {name: expected[name] for name in HUB_FILES},
      output_dir / CHECKSUM_FILE.name,
  )

  print(f"Staged {len(HUB_FILES)} release files in {output_dir}")
  print("Review the folder, then upload it and tag the release:")
  print(f"  huggingface-cli upload {args.repo_id} {output_dir} . "
        "--repo-type model")
  print(f"  huggingface-cli tag {args.repo_id} v1.0.0")


if __name__ == "__main__":
  main()
