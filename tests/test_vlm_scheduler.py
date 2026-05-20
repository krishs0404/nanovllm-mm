"""
Tests for VisionAwareScheduler — no GPU required.

Validates the core invariant: text requests are not head-of-line blocked
behind image prefill when both arrive simultaneously.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from unittest.mock import MagicMock, patch

from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def make_config(max_batched=2048, max_seqs=256, block_size=16, num_blocks=512):
    cfg = MagicMock()
    cfg.max_num_batched_tokens = max_batched
    cfg.max_num_seqs = max_seqs
    cfg.kvcache_block_size = block_size
    cfg.num_kvcache_blocks = num_blocks
    cfg.eos = 2
    return cfg


def make_seq(n_tokens: int, multimodal: bool = False) -> Sequence:
    ids = list(range(1, n_tokens + 1))
    seq = Sequence(ids, SamplingParams(max_tokens=32))
    seq.is_multimodal = multimodal
    return seq


class TestVisionAwareSchedulerRouting:
    """Sequences are routed to the correct lane on add()."""

    def test_text_goes_to_text_lane(self):
        from nanovllm.engine.vlm_scheduler import VisionAwareScheduler
        sched = VisionAwareScheduler(make_config())
        seq = make_seq(10, multimodal=False)
        sched.add(seq)
        assert seq in sched.text_waiting
        assert seq not in sched.vision_waiting

    def test_image_goes_to_vision_lane(self):
        from nanovllm.engine.vlm_scheduler import VisionAwareScheduler
        sched = VisionAwareScheduler(make_config())
        seq = make_seq(10, multimodal=True)
        sched.add(seq)
        assert seq in sched.vision_waiting
        assert seq not in sched.text_waiting

    def test_base_waiting_stays_in_sync(self):
        from nanovllm.engine.vlm_scheduler import VisionAwareScheduler
        sched = VisionAwareScheduler(make_config())
        t = make_seq(10, multimodal=False)
        v = make_seq(10, multimodal=True)
        sched.add(t)
        sched.add(v)
        assert t in sched.waiting
        assert v in sched.waiting


class TestTextNotBlockedByVision:
    """Core invariant: text prefill is not blocked by image prefill."""

    def test_text_scheduled_when_vision_fills_budget(self):
        """
        Scenario: vision request uses 680 tokens, text request uses 15.
        With budget=2048, both fit — but text should always be admitted
        regardless of vision queue state.
        """
        from nanovllm.engine.vlm_scheduler import VisionAwareScheduler

        cfg = make_config(max_batched=2048, num_blocks=1024)
        sched = VisionAwareScheduler(cfg, vision_token_budget=512)

        text_seq = make_seq(15, multimodal=False)
        vision_seq = make_seq(680, multimodal=True)

        # Add vision first (FCFS would block text behind this)
        sched.add(vision_seq)
        sched.add(text_seq)

        with patch.object(sched.block_manager, 'can_allocate', return_value=True), \
             patch.object(sched.block_manager, 'allocate', return_value=None):
            scheduled, is_prefill = sched.schedule()

        assert is_prefill
        assert text_seq in scheduled, "text request must not be blocked by vision prefill"

    def test_text_only_load_unaffected(self):
        """Text-only workload behaves identically to base scheduler."""
        from nanovllm.engine.vlm_scheduler import VisionAwareScheduler

        cfg = make_config(max_batched=2048, num_blocks=1024)
        sched = VisionAwareScheduler(cfg)

        seqs = [make_seq(20, multimodal=False) for _ in range(5)]
        for s in seqs:
            sched.add(s)

        with patch.object(sched.block_manager, 'can_allocate', return_value=True), \
             patch.object(sched.block_manager, 'allocate', return_value=None):
            scheduled, is_prefill = sched.schedule()

        assert is_prefill
        assert all(s in scheduled for s in seqs)
