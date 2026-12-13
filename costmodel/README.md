# Cost model and microbenchmarks

Goal: predict, before measuring, when KV memory (not compute) limits agent-serving
throughput, then calibrate those predictions with microbenchmarks on each machine.
The calibrated numbers are in `docs/baseline_measurements.md` §4; runtime constants in
`edgeserve/kvm.py` come from there.

- `costmodel/cost_model.py`: first-principles predictions. `--save` freezes them to `costmodel/results/`.
- `costmodel/calibrated.py`: refits the same quantities from `results/microbench/`
  (`uv run python -m costmodel.calibrated`), writes `results/calibration/calibrated_a10g.json`.
- `bench/run_microbench.sh`: prefill vs length, decode vs depth, batched decode vs batch.
- `bench/slot_offload_bench.py`: real cost of llama-server slot save/restore vs re-prefill.

## Predictions (spec numbers, uncalibrated, frozen 2026-10-29)

| setting | KV/agent | max resident agents | decode ridge batch | idle in tools | ideal-offload headroom | re-prefill | offload round trip |
|---|---|---|---|---|---|---|---|
| A10G, 7B, f16, react_short | 131 MB | 148 | 95 | 64% | 1.21x | ~0.96 s | ~11 ms |
| A10G, 7B, f16, react_long | 459 MB | 42 | never | 63% | 1.32x | ~3.6 s | ~37 ms |
| A10G, 7B, q8_0, react_short | 70 MB | 279 | 43 | 64% | 1.00x | ~0.96 s | ~6 ms |
| A10G, 7B, q8_0, react_long | 244 MB | 79 | never | 64% | 1.34x | ~3.6 s | ~19 ms |
| M1 Pro, 7B, f16, react_short | 131 MB | 43 | 7 | 33% | 1.00x | slow | no separate host tier |

"Headroom" = decode throughput if every resident agent were decoding, divided by
always-retain throughput at full KV capacity. It is an upper bound for any
retain/offload/drop policy at that operating point.

What these predict:

1. **react_short on A10G needs ~150 concurrent agents before KV binds**, and q8_0 KV
   removes the headroom entirely. Phase 2 should be evaluated on react_long, or with
   `-c` capped to model a smaller device (state this explicitly in the report).
2. **At long context, decode never becomes compute-bound**: per-sequence KV reads
   exceed per-sequence FLOPs (GQA, 8k tokens). Freeing idle KV still helps, ~1.3x.
3. **Offload is ~100x cheaper than re-prefill** if the transfer path runs near PCIe
   speed. If `slot_offload_bench.py` confirms this, always-offload is the policy to
   beat and retain-vs-drop is not the interesting question. If save/restore turns
   out slow or blocking, the trade-off is real.
4. **The M1 Pro saturates compute at batch ~7**, so it cannot reproduce the
   memory-bound regime at all. Never draw performance conclusions from local runs.

## Calibrate from local measurements

Use the [setup guide](../docs/running.md) and the same Qwen 7B model and f16 KV
as the baseline. Set `LLAMA_BIN` and `MODEL` before running the microbenchmarks.
Run the slot benchmark against a server with slot saving enabled on port 8091.

```bash
NPL=1,2,4,8,16,32,64 bench/run_microbench.sh a10g
uv run python bench/slot_offload_bench.py --url http://127.0.0.1:8091 --tag a10g-shm
uv run python -m costmodel.calibrated --tag a10g
```

For another device, replace both tag prefixes and supply `--gpu-mib` and
`--server-fixed-mib` to the calibration command. Measure the latter as the server
footprint minus the allocated KV bytes. The model reserves an additional 512 MiB.
Calibration selects the latest timestamp for each matching input and writes
`results/calibration/calibrated_<tag>.json`. The [reference snapshots](results)
remain unchanged. Baseline figures use the original A10G measurements.
