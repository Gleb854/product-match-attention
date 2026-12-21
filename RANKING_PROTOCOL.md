# Fifty-candidate ranking protocol

Does a general instruction to prioritize RAM capacity and screen resolution change a local model’s recommendations across 50 similar laptops?

- Generate 50 synthetic laptops from five RAM levels, five display resolutions and two variants per combination. Keep all 50 in one prompt. Use the same generated specifications and labels in both prompt variants for any one candidate order.
- Compare a general overall recommendation instruction with a general instruction that prioritizes higher RAM capacity and display resolution. The query stays fixed. Use the pinned Qwen3-1.7B checkpoint. Rank all candidates by next-token logits for their single-token IDs at the same answer prefix. Break tied logits in input order.
- Run five candidate permutations using a deterministic seed. Report the average and individual paired changes in nDCG@10, mean top-10 RAM in GB and mean top-10 screen megapixels. The synthetic relevance gain is the sum of the RAM and resolution level indices, giving the two criteria equal weight. Treat a mean nDCG gain of at least 0.02 with improvements in four of five orders as a consistent gain in this pilot.
- Measure verdict-position attention on the RAM and display values, together and separately. Report their mass across the entire prompt and their share among all catalog specification values. Average over layers and heads. Use a forward hook to keep just the verdict row from each eager attention layer. The browser shows a single list order for direct comparison and lets the reader inspect individual candidates.

[PyTorch forward hook reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module#torch.nn.Module.register_forward_hook)

## Readout correction

The first run read the logits of ` AA`, ` AB` and the other IDs after `Best candidate:`. The candidates are written as `[AA]`, so the model's next token at that point is almost always ` [`, and the scored IDs held a negligible share of the probability. The rerun ends the answer prefix with `[` and reads the IDs written without a leading space. The report now lists the probability on valid IDs and the rank correlation between the logits and list position. The catalog, orders, instructions and thresholds are unchanged.
