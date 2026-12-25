"""Check the USE tokenizer against ids computed by TensorFlow 2.14."""

from __future__ import annotations

import numpy as np
import pytest

from use_tokenizer import fingerprint64
from use_tokenizer import split_words
from use_tokenizer import UseTokenizer


# tf.strings.to_hash_bucket_fast(word, 2**62), one word per hash code path.
TENSORFLOW_HASHES = {
    "": 1936946117179621455,
    "a": 3694432073954588131,
    "rxbar": 1939671391049904521,
    "abcdefgh": 4533385575889643785,
    "x" * 20: 3621402210320469444,
    "x" * 40: 3168538174772821140,
    "x" * 64: 2304502108871267256,
    "x" * 65: 323337772074164025,
    "x" * 200: 103930210689786815,
}


@pytest.mark.parametrize("word,expected", TENSORFLOW_HASHES.items())
def test_fingerprint_matches_tensorflow(word, expected):
  assert fingerprint64(word.encode("utf-8")) % 2**62 == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Pick the RXBAR, please!", "<S> pick the rxbar please </S>"),
        ("  move   coke can ", "<S> move coke can </S>"),
        ("orange-juice", "<S> orangejuice </S>"),
        ("CAFÉ", "<S> cafÉ </S>"),
        ("", "<EMPTY>"),
        ("!!!", "<EMPTY>"),
    ],
)
def test_split_words(text, expected):
  assert split_words(text) == expected.split(" ")


def test_unknown_word_uses_hash_bucket_after_vocabulary(tmp_path):
  vocabulary_path = tmp_path / "vocab.txt"
  vocabulary_path.write_bytes(b"<S>\n</S>\npick\n")
  ids = UseTokenizer(vocabulary_path).encode("pick rxbar")
  assert ids.dtype == np.int64
  np.testing.assert_array_equal(ids, [0, 2, 3 + 104521, 1])
