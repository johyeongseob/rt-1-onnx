"""Pure Python text processing for Universal Sentence Encoder Large /5.

The original TensorFlow model lower-cases ASCII letters, removes Unicode
punctuation, adds sentence markers, splits on spaces, and maps each word to an
id. Words outside the vocabulary get an id from TensorFlow's
`StringToHashBucketFast`, which is FarmHash `Fingerprint64` modulo the number
of buckets.

Punctuation follows the Unicode version of the running Python, so rare symbols
added to Unicode recently can be treated differently from TensorFlow.

The `_hash_*` functions are a Python port of `farmhashna::Hash64` from
https://github.com/google/farmhash:

Copyright (c) 2014 Google, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

from pathlib import Path
import string
import unicodedata

import numpy as np


NUM_HASH_BUCKETS = 200_000

_MASK = 0xFFFFFFFFFFFFFFFF
_K0 = 0xC3A5C85C97CB3127
_K1 = 0xB492B66FBE98F273
_K2 = 0x9AE16A3B2F90404F

# The original model only lower-cases A-Z, so `str.lower` would differ for
# letters such as "É".
_LOWERCASE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


class UseTokenizer:
  """Convert an instruction into the word ids expected by USE Large /5."""

  def __init__(self, vocabulary_path: str | Path) -> None:
    text = Path(vocabulary_path).read_bytes().decode("utf-8")
    words = text.removesuffix("\n").split("\n")
    self._ids = {word: index for index, word in enumerate(words)}
    if len(self._ids) != len(words):
      raise ValueError("The vocabulary contains duplicate words.")

  @property
  def vocabulary_size(self) -> int:
    """Return the number of known words; hashed ids start at this value."""
    return len(self._ids)

  def encode(self, text: str) -> np.ndarray:
    """Return the int64 word ids of one instruction, with shape `(words,)`."""
    return np.array(
        [self._word_id(word) for word in split_words(text)], dtype=np.int64
    )

  def _word_id(self, word: str) -> int:
    if word in self._ids:
      return self._ids[word]
    return len(self._ids) + fingerprint64(word.encode("utf-8")) % (
        NUM_HASH_BUCKETS
    )


def split_words(text: str) -> list[str]:
  """Normalize an instruction and split it into words with markers."""
  text = text.translate(_LOWERCASE)
  text = "".join(c for c in text if unicodedata.category(c)[0] != "P")
  words = [word for word in text.split(" ") if word]
  return ["<S>", *words, "</S>"] if words else ["<EMPTY>"]


def fingerprint64(data: bytes) -> int:
  """Return FarmHash `Fingerprint64` as an unsigned 64-bit integer."""
  size = len(data)
  if size <= 16:
    return _hash_0_to_16(data)
  if size <= 32:
    return _hash_17_to_32(data)
  if size <= 64:
    return _hash_33_to_64(data)
  return _hash_over_64(data)


def _fetch(data: bytes, offset: int, size: int = 8) -> int:
  return int.from_bytes(data[offset:offset + size], "little")


def _rotate(value: int, shift: int) -> int:
  value &= _MASK
  return ((value >> shift) | (value << (64 - shift))) & _MASK


def _shift_mix(value: int) -> int:
  value &= _MASK
  return value ^ (value >> 47)


def _mix(u: int, v: int, multiplier: int) -> int:
  u &= _MASK
  v &= _MASK
  a = _shift_mix((u ^ v) * multiplier)
  b = _shift_mix((v ^ a) * multiplier)
  return (b * multiplier) & _MASK


def _hash_0_to_16(data: bytes) -> int:
  size = len(data)
  multiplier = _K2 + size * 2
  if size >= 8:
    a = _fetch(data, 0) + _K2
    b = _fetch(data, size - 8)
    c = _rotate(b, 37) * multiplier + a
    d = (_rotate(a, 25) + b) * multiplier
    return _mix(c, d, multiplier)
  if size >= 4:
    a = _fetch(data, 0, 4)
    return _mix(size + (a << 3), _fetch(data, size - 4, 4), multiplier)
  if size > 0:
    y = data[0] + (data[size >> 1] << 8)
    z = size + (data[size - 1] << 2)
    return (_shift_mix((y * _K2) ^ (z * _K0)) * _K2) & _MASK
  return _K2


def _hash_17_to_32(data: bytes) -> int:
  size = len(data)
  multiplier = _K2 + size * 2
  a = _fetch(data, 0) * _K1
  b = _fetch(data, 8)
  c = _fetch(data, size - 8) * multiplier
  d = _fetch(data, size - 16) * _K2
  return _mix(
      _rotate(a + b, 43) + _rotate(c, 30) + d,
      a + _rotate(b + _K2, 18) + c,
      multiplier,
  )


def _hash_33_to_64(data: bytes) -> int:
  size = len(data)
  multiplier = _K2 + size * 2
  a = _fetch(data, 0) * _K2
  b = _fetch(data, 8)
  c = _fetch(data, size - 8) * multiplier
  d = _fetch(data, size - 16) * _K2
  y = _rotate(a + b, 43) + _rotate(c, 30) + d
  z = _mix(y, a + _rotate(b + _K2, 18) + c, multiplier)
  e = _fetch(data, 16) * multiplier
  f = _fetch(data, 24)
  g = (y + _fetch(data, size - 32)) * multiplier
  h = (z + _fetch(data, size - 24)) * multiplier
  return _mix(
      _rotate(e + f, 43) + _rotate(g, 30) + h,
      e + _rotate(f + a, 18) + g,
      multiplier,
  )


def _weak_hash(
    data: bytes, offset: int, a: int, b: int
) -> tuple[int, int]:
  w, x, y, z = (_fetch(data, offset + 8 * i) for i in range(4))
  a += w
  b = _rotate(b + a + z, 21)
  c = a
  a += x + y
  b += _rotate(a, 44)
  return (a + z) & _MASK, (b + c) & _MASK


def _hash_over_64(data: bytes) -> int:
  seed = 81
  x = seed * _K2 + _fetch(data, 0)
  y = seed * _K1 + 113
  z = _shift_mix(y * _K2 + 113) * _K2
  v = (0, 0)
  w = (0, 0)

  def mix_block(offset, x, y, z, v, w, multiplier, factor):
    x = _rotate(x + y + v[0] + _fetch(data, offset + 8), 37) * multiplier
    y = _rotate(y + v[1] + _fetch(data, offset + 48), 42) * multiplier
    x = (x & _MASK) ^ ((w[1] * factor) & _MASK)
    y += v[0] * factor + _fetch(data, offset + 40)
    z = _rotate(z + w[0], 33) * multiplier
    v = _weak_hash(data, offset, v[1] * multiplier, x + w[0])
    w = _weak_hash(
        data, offset + 32, z + w[1], y + _fetch(data, offset + 16)
    )
    return z & _MASK, y & _MASK, x, v, w

  for offset in range(0, (len(data) - 1) // 64 * 64, 64):
    x, y, z, v, w = mix_block(offset, x, y, z, v, w, _K1, 1)

  multiplier = _K1 + ((z & 0xFF) << 1)
  w = (w[0] + ((len(data) - 1) & 63), w[1])
  v = (v[0] + w[0], v[1])
  w = (w[0] + v[0], w[1])
  x, y, z, v, w = mix_block(
      len(data) - 64, x, y, z, v, w, multiplier, 9
  )
  return _mix(
      _mix(v[0], w[0], multiplier) + _shift_mix(y) * _K0 + z,
      _mix(v[1], w[1], multiplier) + x,
      multiplier,
  )
