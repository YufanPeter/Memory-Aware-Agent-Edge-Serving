# How a task runs

A workload fixes the question, arrival time and retrieval profile of every task.
The [runner](../edgeserve/runner.py) replays these arrivals independently of model speed,
so a slower policy accumulates queue time. The unit of work is a completed question,
which may require several inference requests.

```mermaid
flowchart TD
    W[Frozen workload] --> R[FIFO queue]
    R --> A[ReAct agent]
    A --> G{Managed policy?}
    G -->|Yes| M[KV manager]
    G -->|No| S[llama-server]
    M -->|Request fits| S
    S --> D{Action}
    D -->|Search or lookup| T[Local HotpotQA tools]
    T -->|Append observation| A
    D -->|Finish| E[Score EM and F1]
```

## Follow one search

1. The [agent](../edgeserve/agent.py) appends a model action to the prompt. A pinned
   slot keeps the previous prefix available across calls.
2. The [tools](../edgeserve/tools.py) return an observation. A short search returns
   three sentences. A long search can include the matching paragraph and nine related
   paragraphs. While the tool runs, the slot can still occupy GPU memory.
3. The next model call sees the observation in full. [Selective KV](selective_kv.md)
   can then remove sentences from that observation. The [manager](kv_management.md)
   accounts for the remaining resident context before later calls.
4. The [evaluator](../edgeserve/eval.py) scores the answer. Compare task latency with
   individual request timings to distinguish queueing, tool waits and inference time.

## Inspect a run

Start with `summary.json`, then find the slow task in `tasks.jsonl`. Match the task and
slot in `events.jsonl` to identify admission delays and memory waits. The
[Grafana dashboards](../tools/observability/README.md) reconstruct the timeline from
these files. See [runtime measurements](llama_cpp_internals.md) for the llama.cpp build used.
