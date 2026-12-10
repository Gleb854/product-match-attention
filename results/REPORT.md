# WANDS pilot results

**Recommended preset** · baseline. The attribute instruction changed MRR by +0.006 against the predeclared +0.03 requirement. False Exact predictions changed from 45 to 48 of 48 non-Exact pairs.

Measured on 72 pairs across 24 queries using Qwen/Qwen3-0.6B with bfloat16 on NVIDIA GeForce RTX 5070. [Evaluation protocol](../PROTOCOL.md)

| Prompt | MRR | Exact missed | Partial scored Exact | Irrelevant scored Exact |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.806 | 0/24 | 23/24 | 22/24 |
| With attributes | 0.811 | 0/24 | 24/24 | 24/24 |

## Attention at the verdict position

| Prompt section | Baseline mass | With attributes | Change |
| --- | ---: | ---: | ---: |
| Query | 0.36% | 0.31% | -0.05 pp |
| Title | 0.81% | 0.67% | -0.15 pp |
| Instruction | 0.00% | 3.49% | +3.49 pp |

Each row averages the section's attention mass over heads, layers and the same query-title pairs. The extra instruction competes for attention with all existing prompt positions.

## Example to inspect

WANDS query 291 is “front door cabinet with doors” and product 16088 is “kids electric ride on car 12v powered boys girls motorized vehicles with 2.4g bluetooth remote control double door horn led front lights mp3 music ( blue )”. WANDS labels it **Irrelevant**. The baseline chose B (-0.50 logit margin). The attribute prompt chose A (+0.62). Title attention moved from 1.63% to 1.33%.

The benchmark gives the model the title alone. A follow-up should compare these decisions against the same candidates with structured catalog attributes exposed. That would test whether the instruction can use explicit product evidence when it is available.

[Per-pair scores and run metadata](metrics.json)
