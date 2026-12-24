"""Generate or verify SHA-256 checksums for the RT-1 ONNX release files."""

from __future__ import annotations

import argparse
import sys

from release_files import CHECKSUM_FILE
from release_files import POLICY_MODELS
from release_files import RELEASE_FILES
from release_files import TEST_DATA
from release_files import USE_MODEL
from release_files import local_path
from release_files import read_checksums
from release_files import sha256_file
from release_files import write_checksums


GROUPS = {
    "all": RELEASE_FILES,
    "models": {**POLICY_MODELS, **USE_MODEL},
    "policy": POLICY_MODELS,
    "test-data": TEST_DATA,
}


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Generate or verify release/SHA256SUMS."
  )
  subparsers = parser.add_subparsers(dest="command", required=True)
  subparsers.add_parser(
      "generate",
      help="Hash the local release files and rewrite release/SHA256SUMS.",
  )
  verify = subparsers.add_parser(
      "verify", help="Check local files against release/SHA256SUMS."
  )
  verify.add_argument(
      "--group",
      choices=sorted(GROUPS),
      default="all",
      help="Subset of release files to verify.",
  )
  return parser.parse_args()


def _generate() -> int:
  missing = [name for name in RELEASE_FILES if not local_path(name).is_file()]
  if missing:
    for name in missing:
      print(f"MISSING  {name} ({local_path(name)})", file=sys.stderr)
    return 1
  checksums = {name: sha256_file(local_path(name)) for name in RELEASE_FILES}
  write_checksums(checksums, CHECKSUM_FILE)
  print(f"Wrote {len(checksums)} checksums to {CHECKSUM_FILE}")
  return 0


def _verify(group: str) -> int:
  expected = read_checksums()
  failures = 0
  for name in sorted(GROUPS[group]):
    path = local_path(name)
    if name not in expected:
      print(f"UNLISTED {name}")
      failures += 1
    elif not path.is_file():
      print(f"MISSING  {name} ({path})")
      failures += 1
    elif sha256_file(path) != expected[name]:
      print(f"MISMATCH {name} ({path})")
      failures += 1
    else:
      print(f"OK       {name}")
  checked = len(GROUPS[group])
  print(f"Verified {checked - failures}/{checked} files.")
  return 1 if failures else 0


def main() -> None:
  args = _parse_args()
  if args.command == "generate":
    sys.exit(_generate())
  sys.exit(_verify(args.group))


if __name__ == "__main__":
  main()
