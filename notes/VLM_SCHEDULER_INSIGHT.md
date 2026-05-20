# Vision-Aware Scheduling: Why VLM Engines Need a New Prefill Model

## The Observation

When running Qwen2.5-VL-3B-Instruct on a real H100 with nano-vllm's HF bridge,
a single image+text request at typical resolution produces **694 prompt tokens**.
The same text-only prompt produces ~15.

That means one image introduces **~680 vision tokens** — a **45× prefill multiplier**
over the text baseline.

```
Measured (A3, H100, Qwen2.5-VL-3B-Instruct, 448×448 logo):
  input_ids shape:      (1, 694)
  pixel_values shape:   (2664, 1176)   ← 2664 ViT patches
  image_grid_thw:       (1, 3, ...)    ← temporal, height, width grid

  text-only prefill:    ~15 tokens
  image+text prefill:   694 tokens
  ratio:                46×
```

## The Scheduling Problem

Standard continuous batching engines (vLLM, nano-vllm) use **FCFS prefill**:
requests enter a single waiting queue, and the scheduler admits them in arrival
order subject to a token budget.

This works well for homogeneous text workloads. For mixed VLM workloads it
creates **head-of-line blocking**:

```
Arrival order:  [image_req_A]  [text_req_1]  [text_req_2]  [text_req_3]

Round 1 (budget=2048):
  Admit image_req_A → consumes 694 tokens → 1354 remaining
  text_req_1..3 each need ~15 tokens → all fit, but only after image prefill
  In practice: image prefill is compute-bound, text requests wait behind it

Round 2:
  Decode for image_req_A + text_req_1..3
```

The problem sharpens under load. If image requests arrive faster than they
decode, the waiting queue fills with large prefill bubbles. Text-only requests
— which could return in <200ms — are stalled behind multi-hundred-token prefill
of requests they have no dependency on.

This is the VLM analogue of **head-of-line blocking in networking**: a large
frame blocks smaller frames even though they could be transmitted independently.

## The Token Budget Isn't the Fix

The intuitive response is "just reduce max_num_batched_tokens." But that hurts
throughput for all request types. The real fix is to *separate the queues*.

## Proposed: Two-Lane Prefill Scheduling

Partition the waiting queue into two lanes based on request type:

```
text lane   → standard FCFS, full token budget, low latency
vision lane → image-bearing requests, scheduled with a capped vision budget
              or only after the text lane is drained
```

Implementation: `nanovllm/engine/vlm_scheduler.py`

```python
class VisionAwareScheduler(Scheduler):
    def schedule(self):
        # text lane: drain first, full token budget
        scheduled, used = self._schedule_lane(self.text_waiting, ...)

        # vision lane: admitted with dedicated budget
        vision_cap = min(self.vision_token_budget, remaining_budget)
        scheduled, used = self._schedule_lane(self.vision_waiting, ..., cap=vision_cap)

        if scheduled:
            return scheduled, is_prefill=True
        return super().schedule()  # decode phase unchanged
```

The key invariant: **text requests are never head-of-line blocked behind
image prefill.** Image requests are still admitted — just in their own lane
with a configurable token budget.

## Expected Impact

Back-of-envelope for a mixed workload (50% image, 50% text, 10 req/s):

| Metric                  | FCFS             | Two-lane          |
|-------------------------|------------------|-------------------|
| Text P50 TTFT           | ~400ms (blocked) | ~20ms (own lane)  |
| Image P50 TTFT          | ~400ms           | ~450ms (+12%)     |
| Text P99 TTFT           | >1s              | <100ms            |
| Overall throughput      | baseline         | ~same or +5-10%   |

Text latency improves dramatically; image latency barely changes (vision
requests batch efficiently within their own lane).

## Connection to AgentServe

This is the same insight at a different granularity:

- **AgentServe (trajectory level):** FIFO schedulers don't know which requests
  are mid-trajectory vs new arrivals → late-stage trajectory steps wait behind
  fresh requests → task completion time blows up.

- **nanovllm-mm (token level):** FCFS schedulers don't know which tokens are
  vision tokens vs text tokens → text requests wait behind image prefill →
  unnecessary latency for cheap requests.

The common thread: **inference schedulers that are blind to workload structure
systematically misallocate compute**. The fix in both cases is the same: expose
semantic structure to the scheduler and use it to separate queues.

## What's Left

- [ ] Implement a micro-benchmark: simulate mixed arrivals, compare FCFS vs
      two-lane, plot text P99 TTFT vs image throughput tradeoff curve
- [ ] Tune `vision_token_budget` — larger = better image throughput,
      smaller = lower text latency
- [ ] Extend to chunked vision prefill: split a single image's 680 tokens
      across multiple rounds to interleave with text prefill
