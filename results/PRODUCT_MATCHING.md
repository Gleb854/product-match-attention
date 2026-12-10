# Match a reference laptop across 50 candidates

Compared two general instructions on 3 reference products. Each one used 5 orders of the same 50 candidates. [Protocol](../MATCHING_PROTOCOL.md)

- Overall similarity · Find the candidates most similar to the reference product overall. Consider all listed specifications.
- RAM and display match · Find the candidates most similar to the reference product. Give the most weight to matching its RAM capacity and screen resolution.

| Mean across pairs | Overall similarity | RAM and display match | Equal-weight spec distance |
| --- | ---: | ---: | ---: |
| nDCG@10 for RAM and display | 0.693 | 0.704 | 0.919 |
| Exact RAM in top 10 | 2.00 | 2.27 | 4.33 |
| Exact display in top 10 | 2.33 | 2.53 | 4.33 |
| Both fields exact in top 10 | 0.60 | 0.80 | 1.67 |

Focused instructions changed nDCG by **+0.011**, improving **8/15** runs. The pilot fell short of its consistency threshold.

| Attention mass over the prompt | Overall similarity | RAM and display match |
| --- | ---: | ---: |
| Reference RAM values | 0.038% | 0.050% |
| Reference display values | 0.043% | 0.044% |
| Candidates RAM values | 0.166% | 0.200% |
| Candidates display values | 0.688% | 0.709% |

The explorer opens **Arden 14 Reference 01 | RAM=32GB | Display=2560x1600 | SSD=1024GB | Weight=1.36kg | Battery=60Wh**. In that run the overall-similarity prompt ranked **Arden 14 425** first. The focused prompt ranked **Arden 14 425** first.

**Arden 14 992** matches both target fields and moved from rank **11** to **9** in that order.

| Reference | Overall similarity nDCG | Focused nDCG | Spec distance nDCG |
| --- | ---: | ---: | ---: |
| 01 | 0.727 | 0.761 | 0.919 |
| 02 | 0.638 | 0.629 | 0.901 |
| 03 | 0.714 | 0.722 | 0.936 |

The benchmark uses known, structured specifications and a synthetic relevance rule. The attention measurements and the rank metrics are separate observations from the same prompt edits.

[All rankings and attention measurements](product_matching.json)
