# One prompt, fifty laptops

Compared two general instructions on 50 synthetic laptops in each of 5 candidate permutations with Qwen3-1.7B. [Evaluation protocol](../RANKING_PROTOCOL.md)

- Before · Recommend the best overall laptop for the shopper. Balance the listed specifications.
- After · Give the most weight to higher RAM capacity and higher screen resolution when recommending a laptop.

| Mean across candidate orders | Before | After |
| --- | ---: | ---: |
| nDCG@10 | 0.678 | 0.647 |
| Top-10 RAM | 33.8 GB | 33.4 GB |
| Top-10 display resolution | 4.36 MP | 4.18 MP |
| Attention on RAM values | 0.19% | 0.22% |
| Attention on display values | 0.81% | 0.76% |
| Attention on RAM and display values | 1.01% | 0.98% |
| RAM and display share among spec values | 38.77% | 39.44% |

nDCG changed by **-0.031** and increased in **1/5** orders. The pilot fell short of its consistency threshold.

| Candidate order | Before nDCG@10 | After nDCG@10 |
| --- | ---: | ---: |
| 1 | 0.629 | 0.630 |
| 2 | 0.599 | 0.542 |
| 3 | 0.629 | 0.569 |
| 4 | 0.760 | 0.752 |
| 5 | 0.771 | 0.741 |

Both prompts in order 1 ranked **Arden 14 360** first (64 GB, 2560×1440). One 64 GB, 4K candidate, **Arden 14 562**, had ranks 19 and 21. The explorer opens this order.

Attention is measured at the position that scores the candidate IDs. The rendering keeps one decision row per layer and head. The rank comparison uses raw logits for the valid IDs.

[Per-order rankings and metrics](ranking.json)
