# Selective KV trimming

A long search may return ten paragraphs. The agent reads the full observation before
the selector considers any deletion. This preserves the first opportunity to extract
evidence while reducing the cost of keeping the observation for later steps.

## Choosing sentences

The [selector](../edgeserve/selection.py) scores sentences within each eligible
observation using BM25 against the question and the model's accumulated reasoning.
The main configuration targets 30% retention and sets `--sel-keep-last 0`. The
system prefix, question, generated actions and framing remain intact. Supporting
fact labels are used only by the oracle comparison.

## Keeping client and server aligned

1. The [trim planner](../edgeserve/kvtrim.py) maps sentence byte offsets to token
   boundaries. A leading space can belong to the first token of the sentence.
2. It tokenizes the proposed remaining text again. Joining two fragments can change
   tokenization, so the planner excludes unsafe ranges and retries.
3. The [trim patch](../tools/llama_patch/trim_slot.diff) removes accepted token ranges
   and shifts later positions. If the server rejects the operation, the client keeps
   the text. A marker prevents repeated selection on the same observation.

For example, removing a sentence between two retained spans can join two words into
a different token. Skipping that deletion costs a few extra tokens but avoids a
prefix mismatch on the next call. Matching token IDs does not imply identical
hidden states to a fresh prefill. Answer quality is measured separately.

## Testing the tradeoff

Use [the quality sweep](../experiments/ablation/selection_quality.yaml) to compare scoring
rules with ample memory. The text baseline edits the prompt and lets the server
recompute from the first change. The [capacity sweep](../experiments/selective_kv/peak_capacity_16k.yaml)
tests whether avoiding this recomputation improves end-to-end goodput under pressure.
See [evaluation](evaluation.md) for the measured limits of this comparison.
