"""Check that the committed checksum manifest covers every release file."""

from __future__ import annotations

from release_files import RELEASE_FILES
from release_files import read_checksums


def test_checksum_manifest_lists_exactly_the_release_files():
  assert set(read_checksums()) == set(RELEASE_FILES)
