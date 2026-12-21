# Recommendation with eight attributes per listing

Evaluated 24 synthetic pairs using Qwen/Qwen3-1.7B. Each pair has two policies with opposite reference winners. Both candidate orders are scored. [Protocol](../COMPOUND_PROTOCOL.md)

The table compares three readouts. The generated label is the first A or B in a greedy response. The label probability adds ` A` to `**` followed by `A`, and the same for B, because the model usually opens its answer in bold. The order-balanced choice averages a listing's margin over the two candidate orders, which cancels a fixed preference for the first slot and leaves one decision per policy.

| Prompt | Readout | Correct decisions | A choices | Mandatory violations | Correct with the mandatory filter |
| --- | --- | ---: | ---: | ---: | ---: |
| Rules | Generated label | 48/96 | 92/96 | 32/96 | 80/96 |
| Rules | Label probability | 48/96 | 92/96 | 32/96 | 80/96 |
| Rules | Order-balanced | 24/48 | | 16/48 | 40/48 |
| Checklist | Generated label | 48/96 | 90/96 | 32/96 | 80/96 |
| Checklist | Label probability | 48/96 | 88/96 | 32/96 | 80/96 |
| Checklist | Order-balanced | 24/48 | | 16/48 | 40/48 |

The reference winner is A in half of the decisions. Probability on ` A` and ` B` after the answer prefix averaged under 0.1% with the rules prompt. Counting the bold form raised it to 100.0%. Every generated response opened with a label.

The two policies in each pair have opposite reference winners. The order-balanced choice picked the same listing under both policies in 24/24 pairs with the rules and 24/24 with the checklist.

| Challenge | Rules, generated | Rules, order-balanced | Checklist, generated | Checklist, order-balanced |
| --- | ---: | ---: | ---: | ---: |
| Mandatory limit | 16/32 | 8/16 | 16/32 | 8/16 |
| Unknown value | 16/32 | 8/16 | 16/32 | 8/16 |
| Late preference | 16/32 | 8/16 | 16/32 | 8/16 |

The mean attention change on the decisive field's two title values was **-0.012 pp** of all prompt attention and **-0.81 pp** within the sixteen candidate values.

Changing which constraints or preferences applied raised the decisive field's attention share in **66/96** rules-only comparisons. The mean change was **+0.34 pp** among the sixteen values.

The deterministic filter overrode **32** generated choices. The resulting pipeline made **80/96** correct decisions with zero mandatory violations. When two candidates passed all mandatory checks, the filter left the model's choice in place. Applied to the order-balanced choice, the same filter made **40/48** correct decisions.

The explorer opens the travel laptop case. Switching the mandatory limit from weight to battery capacity changes which listing survives the filter. The score cards show the generated and filtered choices.

The checklist comparison preset uses **hiking backpack / unknown value**. Its deciding field is **capacity**.

| Order | Reference | Rules | Checklist |
| --- | --- | --- | --- |
| Ridge → Harbor | A | A | A |
| Harbor → Ridge | B | A | B |

The checklist still admitted a mandatory violation. One run selected A when B was the only eligible listing. The deciding field was weight.

[Full decision and attention data](compound.json)
