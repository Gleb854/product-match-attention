# One prompt, fifty laptops

Compared two general instructions on 50 synthetic laptops in each of 5 candidate permutations with Qwen3-1.7B. [Evaluation protocol](../RANKING_PROTOCOL.md)

- Before · Recommend the best overall laptop for the shopper. Balance the listed specifications.
- After · Give the most weight to higher RAM capacity and higher screen resolution when recommending a laptop.

| Mean across candidate orders | Before | After |
| --- | ---: | ---: |
| nDCG@10 | 0.691 | 0.721 |
| Top-10 RAM | 35.5 GB | 37.8 GB |
| Top-10 display resolution | 4.40 MP | 4.36 MP |
| Attention on RAM values | 0.35% | 0.45% |
| Attention on display values | 1.23% | 1.17% |
| Attention on RAM and display values | 1.58% | 1.63% |
| RAM and display share among spec values | 37.97% | 42.00% |
| Probability on valid candidate IDs | 100.0% | 100.0% |
| Rank correlation with list position | +0.69 | +0.73 |

nDCG changed by **+0.029** and increased in **4/5** orders. The pilot met its consistency threshold.

| Candidate order | Before nDCG@10 | After nDCG@10 |
| --- | ---: | ---: |
| 1 | 0.641 | 0.718 |
| 2 | 0.612 | 0.643 |
| 3 | 0.682 | 0.710 |
| 4 | 0.734 | 0.710 |
| 5 | 0.787 | 0.822 |

Both prompts in order 1 ranked **Arden 14 887** first (64 GB, 1920×1080). One 64 GB, 4K candidate, **Arden 14 562**, had ranks 36 and 36. The explorer opens this order.

Attention is measured at the position that scores the candidate IDs. The rendering keeps one decision row per layer and head. The rank comparison uses raw logits for the valid IDs.

[Per-order rankings and metrics](ranking.json)
