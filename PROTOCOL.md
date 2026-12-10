# Evaluation protocol

Does an instruction about product attributes improve exact-match ranking and change the attention received by the same query and title words at the point where a local model chooses its answer?

## Inputs and comparison

- Use titles and judgments from the pinned Wayfair WANDS revision `3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5`. Verify the SHA-256 of all three files. Select 24 eligible queries with Python's seeded sampler (seed 73) from sorted query IDs. An eligible query has Exact, Partial and Irrelevant judgments. Choose one Exact and one Partial by seeded sampling. Choose one title with the Irrelevant label that has maximum query-word overlap, breaking ties by product ID.
- Evaluate each query and candidate title independently. The baseline asks for an exact match and defines A and B. The comparison inserts one instruction to check product type, brand, model, size, material and quantity. Keep the two inputs and the answer prefix identical. Use the same frozen Qwen3-0.6B checkpoint, chat template with thinking disabled, eager backend and bfloat16 CUDA inference for both conditions.
- From the final position of the shared `Verdict:` prefix, record the next-token logits for single-token continuations ` A` and ` B`. Rank candidates by the A-minus-B logit margin. A positive margin predicts Exact. A null margin is assigned to B. The UI also reports the top unconstrained next token.

## Metrics and decision

- Measure mean reciprocal rank of the one Exact candidate per query. Average over all possible orders within a tied score group. Count Exact candidates missed and non-Exact candidates scored as Exact, with Partial and high-overlap Irrelevant reported separately. Use the attribute instruction as the recommended preset if MRR improves by at least 0.03 and the total count of false Exact predictions does not increase.
- At the same decision position, measure total attention assigned to query text and candidate title, averaging heads and full-attention layers uniformly. Report the paired mean change in percentage points over all 72 pairs. Show attention by layer and head for individual cases. Keep inserted text visible and calculate token or word deltas on aligned units only. Normalize the color scale across the two raw views, keeping a centered scale for the signed difference.
- Record per-candidate margins, attention mass, labels and prompt text. Keep a representative ranking error in the report. The chosen candidate subset is a diagnostic sample. WANDS judgments were made with more catalog information than the title alone.

Prompt edits change token positions and the softmax denominator. Attention weights describe routing in the forward pass. Use the logits and ranking metrics to evaluate behavior. A causal attribution experiment would require an intervention on the model itself. [Attention backends](https://huggingface.co/docs/transformers/main/attention_interface) · [Interpreting attention weights](https://aclanthology.org/P19-1282/) · [WANDS](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5)
