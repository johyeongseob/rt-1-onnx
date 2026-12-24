"""Check the Transformer attention mask against the official TensorFlow mask."""

from __future__ import annotations

import hashlib

import numpy as np

from rt1_pipeline import _attention_mask


# SHA-256 of the float32 [114, 114] mask built by the official TensorFlow
# RT-1 network (validation_artifacts/episode_00001/transformer_input).
TENSORFLOW_MASK_SHA256 = (
    "a856db1ebde53b40e71aee054b21010fc32c929e233f688e9cad3b211f9ab096"
)


def test_mask_matches_tensorflow_reference():
  mask = _attention_mask()
  assert mask.shape == (114, 114)
  assert mask.dtype == np.float32
  assert hashlib.sha256(mask.tobytes()).hexdigest() == TENSORFLOW_MASK_SHA256


def test_mask_is_causal_and_hides_action_tokens():
  mask = _attention_mask()
  assert not np.triu(mask, k=1).any()
  # An action token never attends to another action token.
  action = np.array([position % 19 >= 8 for position in range(114)])
  assert not mask[np.ix_(action, action)].any()
  # Image tokens attend to every earlier image token.
  image = ~action
  image_block = mask[np.ix_(image, image)]
  np.testing.assert_array_equal(image_block, np.tril(np.ones_like(image_block)))
