"""Check that the committed checksum manifest covers every release file."""

from __future__ import annotations

from release_files import RELEASE_FILES
from release_files import read_checksums


def test_checksum_manifest_lists_exactly_the_release_files():
  assert set(read_checksums()) == set(RELEASE_FILES)


def test_use_checksum_matches_pinned_download():
  from download_use_model import MODEL_SHA256  # pylint: disable=g-import-not-at-top

  checksums = read_checksums()
  assert checksums[
      "external/universal_sentence_encoder_large_5/model.onnx"
  ] == MODEL_SHA256
