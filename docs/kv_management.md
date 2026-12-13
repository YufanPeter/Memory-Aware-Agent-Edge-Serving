# KV admission and request gating

The [manager](../edgeserve/kvm.py) makes two decisions at different times.
The [policy](../edgeserve/policies.py) selects which controls are active.

## Can another agent start?

Let B be the shared pool size in tokens. Admit the next FIFO task if the projected
peaks of running agents plus its own projection fit within ρ × B. The projections
come from [measured profile peaks](baseline_measurements.md). Agents can peak at different
times, so ρ can exceed one.

For B = 16,384 and ρ = 1.75, the admission limit is 28,672 projected tokens.
The server still has only 16,384 physical tokens. Raising ρ may improve utilization
or increase contention when many agents resume together.

## Can this model call run now?

Before dispatch, the manager estimates the slot size after the request and accounts
for other resident KV. Under pressure it can release finished slots, reclaim idle
contexts or reclaim contexts of requests waiting at the gate. A request that still
cannot fit waits. Compare `admit_wait` with `kv_wait` to separate the two delays.

With `base_fork`, a dedicated slot holds a system prefix. The
[fork patch](../tools/llama_patch/fork_slot.diff) shares the prefix cells with worker
slots. Accounting charges those cells once. Unreferenced prefix slots can be evicted.

## Where the estimates come from

The [cost model](../costmodel/README.md) compares predicted and measured prefill,
decode and transfer costs. The [frozen predictions](../costmodel/results) support
offline analysis. The serving loop uses constants in the manager. The pool setting
passed to the runner must match the server context budget.
