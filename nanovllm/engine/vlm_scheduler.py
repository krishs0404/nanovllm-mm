"""
Vision-aware scheduler for nano-vllm.

Observation: a single image request introduces ~680 vision tokens into the
prefill batch — 45x the token count of the same text-only prompt. The base
Scheduler (FCFS) is blind to this; it admits image requests in arrival order,
creating large prefill bubbles that stall all queued text-only requests.

This scheduler separates the waiting queue into two lanes:
  - text lane:  standard FCFS prefill, small token budget, low latency
  - vision lane: image-bearing requests, scheduled only when the text lane
                 is drained or the vision token budget is dedicated

The result: text-only requests are not head-of-line blocked behind image
prefill, and image requests are still served at full throughput in batches.
"""

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus


class VisionAwareScheduler(Scheduler):
    """
    Two-lane prefill scheduler: text requests are not blocked by image prefill.

    vision_token_budget controls how many vision tokens are admitted per
    scheduling round. Text tokens always have priority within the global
    max_num_batched_tokens limit.
    """

    def __init__(self, config: Config, vision_token_budget: int = 512):
        super().__init__(config)
        self.vision_token_budget = vision_token_budget
        self.text_waiting: deque[Sequence] = deque()
        self.vision_waiting: deque[Sequence] = deque()

    def add(self, seq: Sequence) -> None:
        if getattr(seq, "is_multimodal", False):
            self.vision_waiting.append(seq)
        else:
            self.text_waiting.append(seq)
        # keep base waiting in sync for is_finished() and preempt()
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # --- text lane: drain first, full token budget ---
        scheduled_seqs, num_batched_tokens = self._schedule_lane(
            self.text_waiting, scheduled_seqs, num_batched_tokens,
            token_cap=self.max_num_batched_tokens,
        )

        # --- vision lane: admitted only after text lane or with dedicated budget ---
        vision_cap = min(
            self.vision_token_budget,
            self.max_num_batched_tokens - num_batched_tokens,
        )
        if vision_cap > 0:
            scheduled_seqs, num_batched_tokens = self._schedule_lane(
                self.vision_waiting, scheduled_seqs, num_batched_tokens,
                token_cap=num_batched_tokens + vision_cap,
            )

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode phase — unchanged from base scheduler
        return super().schedule()

    def _schedule_lane(
        self,
        lane: deque[Sequence],
        scheduled: list[Sequence],
        used: int,
        token_cap: int,
    ) -> tuple[list[Sequence], int]:
        while lane and len(scheduled) < self.max_num_seqs:
            seq = lane[0]
            num_tokens = max(seq.num_tokens - seq.num_cached_tokens, 1)
            remaining = token_cap - used
            if remaining == 0 or (not seq.block_table and not self.block_manager.can_allocate(seq)):
                break
            if remaining < num_tokens and scheduled:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            if seq.num_scheduled_tokens == num_tokens:
                seq.status = SequenceStatus.RUNNING
                lane.popleft()
                self.waiting.remove(seq)
                self.running.append(seq)
            scheduled.append(seq)
            used += seq.num_scheduled_tokens
        return scheduled, used

    def preempt(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        # return to the correct lane
        if getattr(seq, "is_multimodal", False):
            self.vision_waiting.appendleft(seq)
        else:
            self.text_waiting.appendleft(seq)
        self.waiting.appendleft(seq)
