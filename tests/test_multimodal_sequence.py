"""
Unit tests for multimodal Sequence fields (no GPU required).

B6: Sequence pickle round-trip with is_multimodal=True / False.
"""

import pickle
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_seq(token_ids=None, max_tokens=32):
    if token_ids is None:
        token_ids = [1, 2, 3, 4, 5]
    return Sequence(token_ids, SamplingParams(max_tokens=max_tokens))


# ── Text-only (no regression) ─────────────────────────────────────────────────

class TestSequenceTextOnly:
    def test_defaults_are_not_multimodal(self):
        seq = make_seq()
        assert seq.is_multimodal is False
        assert seq.inputs_embeds is None
        assert seq.image_grid_thw is None

    def test_pickle_round_trip_text_only(self):
        seq = make_seq([10, 20, 30])
        seq.num_scheduled_tokens = 3
        seq.block_table = [0, 1]
        data = pickle.dumps(seq)
        seq2 = pickle.loads(data)
        assert seq2.num_tokens == seq.num_tokens
        assert seq2.token_ids == seq.token_ids
        assert seq2.is_multimodal is False
        assert seq2.inputs_embeds is None

    def test_old_state_tuple_len6_loads_cleanly(self):
        """Simulate a checkpoint written before multimodal fields existed."""
        seq = make_seq([1, 2, 3])
        state = seq.__getstate__()
        # Strip the three new fields to simulate old format
        old_state = state[:6]
        seq2 = Sequence.__new__(Sequence)
        seq2.__setstate__(old_state)
        assert seq2.is_multimodal is False
        assert seq2.inputs_embeds is None


# ── Multimodal fields ─────────────────────────────────────────────────────────

class TestSequenceMultimodal:
    def test_set_multimodal_flag(self):
        seq = make_seq()
        seq.is_multimodal = True
        assert seq.is_multimodal is True

    def test_pickle_round_trip_multimodal_no_embeds(self):
        """is_multimodal=True but inputs_embeds=None (embeds already moved to GPU)."""
        seq = make_seq([1, 2, 3])
        seq.is_multimodal = True
        seq.inputs_embeds = None
        data = pickle.dumps(seq)
        seq2 = pickle.loads(data)
        assert seq2.is_multimodal is True
        assert seq2.inputs_embeds is None

    def test_pickle_round_trip_multimodal_with_cpu_embeds(self):
        """inputs_embeds tensor survives pickle (CPU tensor)."""
        try:
            import torch
        except ImportError:
            pytest.skip("torch not installed")
        seq = make_seq([1, 2, 3])
        seq.is_multimodal = True
        embeds = torch.randn(3, 16)  # tiny fake embeds, CPU
        seq.inputs_embeds = embeds
        data = pickle.dumps(seq)
        seq2 = pickle.loads(data)
        assert seq2.is_multimodal is True
        assert seq2.inputs_embeds is not None
        assert seq2.inputs_embeds.shape == (3, 16)
        assert torch.allclose(seq2.inputs_embeds, embeds)


# ── Sequence API sanity ───────────────────────────────────────────────────────

class TestSequenceBasics:
    def test_append_token(self):
        seq = make_seq([1, 2, 3])
        seq.append_token(99)
        assert seq.num_tokens == 4
        assert seq.last_token == 99

    def test_num_completion_tokens(self):
        seq = make_seq([1, 2, 3])
        seq.append_token(10)
        seq.append_token(11)
        assert seq.num_completion_tokens == 2

    def test_block_count(self):
        seq = make_seq(list(range(Sequence.block_size + 1)))
        assert seq.num_blocks == 2
