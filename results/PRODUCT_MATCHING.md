# Match a reference laptop across 50 candidates

Each run puts 50 laptop cards and one reference card in a single prompt and ranks the candidates. The model is Qwen/Qwen3-1.7B. The settings were fixed on 3 development references and then run once on 22 held-out references with 5 candidate orders each. [Protocol](../MATCHING_PROTOCOL.md)

- Overall instruction · Find the candidates most similar to the reference product overall. Consider all listed specifications.
- Focused instruction · Find the candidates most similar to the reference product. Give the most weight to matching its RAM capacity and screen resolution.

## Held-out references (110 runs)

| Ranking | nDCG@10 · overall instruction | nDCG@10 · focused instruction | Both fields exact in top 10 | Correlation with list position |
| --- | ---: | ---: | ---: | ---: |
| Answer logits · first release | 0.678 | 0.681 | 0.62 | +0.78 |
| Answer logits · repaired | 0.715 | 0.718 | 0.77 | +0.66 |
| Reference attention · all five fields | 0.757 | 0.752 | 0.96 | +0.28 |
| Reference attention · RAM and display | 0.823 | 0.826 | 1.57 | +0.15 |
| Equal-weight spec distance | 0.861 | 0.861 | 1.27 | — |
| Random order (expected) | 0.660 | 0.660 | — | 0 |

Exact matches and the position correlation use the focused instruction. A positive correlation means that candidates near the top of the list are ranked higher.

The repaired readout puts 99.9% of the next-token probability on valid candidate IDs. The first-release readout put 0.0005% there, because the model's next token was almost always the opening bracket of a label such as `[AA]`.

| Comparison on held-out runs | Mean nDCG@10 change | Runs improved | Decision rule |
| --- | ---: | ---: | --- |
| Reference attention (RAM and display) vs repaired answer logits, focused instruction | +0.108 | 100/110 | meets |
| RAM and display vs all five fields, overall instruction | +0.066 | 107/110 | meets |
| RAM and display vs all five fields, focused instruction | +0.073 | 106/110 | meets |
| Focused vs overall instruction · answer logits · first release | +0.003 | 64/110 | does not meet |
| Focused vs overall instruction · answer logits · repaired | +0.002 | 55/110 | does not meet |
| Focused vs overall instruction · reference attention · all five fields | -0.005 | 41/110 | does not meet |
| Focused vs overall instruction · reference attention · RAM and display | +0.003 | 57/110 | does not meet |

The decision rule asks for a mean gain of at least 0.02 and an improvement in at least 80% of runs.

## Development references (15 runs)

| Ranking | nDCG@10 · overall instruction | nDCG@10 · focused instruction | Both fields exact in top 10 | Correlation with list position |
| --- | ---: | ---: | ---: | ---: |
| Answer logits · first release | 0.693 | 0.704 | 0.80 | +0.78 |
| Answer logits · repaired | 0.747 | 0.745 | 1.00 | +0.74 |
| Reference attention · all five fields | 0.779 | 0.773 | 1.20 | +0.30 |
| Reference attention · RAM and display | 0.824 | 0.830 | 1.53 | +0.17 |
| Equal-weight spec distance | 0.919 | 0.919 | 1.67 | — |
| Random order (expected) | 0.669 | 0.669 | — | 0 |

## Explorer example

The explorer opens **Arden 14 Reference 01 | RAM=32GB | Display=2560x1600 | SSD=1024GB | Weight=1.36kg | Battery=60Wh** in candidate order 1. With the focused instruction, the repaired answer logits rank **Arden 14 992** first and reference attention on RAM and display ranks **Arden 14 425** first.

The catalog has two laptops that match both target fields. **Arden 14 425** is at rank 1 by attention and 6 by answer logits. **Arden 14 992** is at rank 2 by attention and 1 by answer logits.

The benchmark uses known, structured specifications and a synthetic relevance rule. Attention is used here as a ranking signal and is judged only by the ranking metrics.

[All runs, scores and verdict attention](product_matching.json)
