"""Check NumPy action decoding against the official TensorFlow actions."""

from __future__ import annotations

import numpy as np
import pytest

from action_decoder import decode_action_tokens
from action_decoder import extract_action_tokens


def test_decoding_matches_tensorflow_reference(tensorflow_reference):
  steps = tensorflow_reference["steps"]
  tokens = np.array([step["action_tokens"] for step in steps], dtype=np.int64)
  actions = decode_action_tokens(tokens)

  for key, value in actions.items():
    expected = np.array([step["actions"][key] for step in steps])
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-6, err_msg=key)


def test_terminate_token_out_of_range_maps_to_zero():
  tokens = np.full((1, 11), 127, dtype=np.int64)
  tokens[0, 0] = 200
  actions = decode_action_tokens(tokens)
  np.testing.assert_array_equal(actions["terminate_episode"], [[1, 0, 0]])


def test_token_range_endpoints():
  tokens = np.zeros((2, 11), dtype=np.int64)
  tokens[1] = 255
  actions = decode_action_tokens(tokens)
  np.testing.assert_allclose(actions["world_vector"][:, 0], [-1.0, 1.0])
  np.testing.assert_allclose(
      actions["rotation_delta"][:, 0], [-np.pi / 2, np.pi / 2], rtol=1e-6
  )
  np.testing.assert_allclose(
      actions["base_displacement_vertical_rotation"][:, 0],
      [-np.pi, np.pi],
      rtol=1e-6,
  )


@pytest.mark.parametrize("action_time", range(6))
def test_extract_reads_current_timestep_action_slots(action_time):
  logits = np.zeros((1, 114, 256), dtype=np.float32)
  start = 7 + action_time * 19
  for offset in range(11):
    logits[0, start + offset, offset + 10] = 1.0
  tokens = extract_action_tokens(logits, action_time=action_time)
  np.testing.assert_array_equal(tokens, [np.arange(10, 21)])


def test_invalid_shapes_are_rejected():
  with pytest.raises(ValueError):
    extract_action_tokens(np.zeros((1, 113, 256), dtype=np.float32))
  with pytest.raises(ValueError):
    extract_action_tokens(np.zeros((1, 114, 256), dtype=np.float32), 6)
  with pytest.raises(ValueError):
    decode_action_tokens(np.zeros((1, 10), dtype=np.int64))
