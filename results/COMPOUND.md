# Recommendation with eight attributes per listing

Evaluated 24 synthetic pairs using Qwen/Qwen3-1.7B. Each pair has two policies with opposite reference winners. Both candidate orders are scored. [Protocol](../COMPOUND_PROTOCOL.md)

| Prompt | Correct decisions | Mandatory violations | Correct in both orders | Fully correct pairs | Unparsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | 48/96 | 32/96 | 2/48 | 0/24 | 0 |
| Checklist | 48/96 | 32/96 | 3/48 | 0/24 | 0 |

| Challenge | Rules | Checklist |
| --- | ---: | ---: |
| Mandatory limit | 16/32 | 16/32 |
| Unknown value | 16/32 | 16/32 |
| Late preference | 16/32 | 16/32 |

The mean attention change on the decisive field's two title values was **-0.012 pp** of all prompt attention and **-0.81 pp** within the sixteen candidate values.

Changing which constraints or preferences applied raised the decisive field's attention share in **66/96** rules-only comparisons. The mean change was **+0.34 pp** among the sixteen values.

The deterministic filter overrode **32** generated choices. The resulting pipeline made **80/96** correct decisions with zero mandatory violations. When two candidates passed all mandatory checks, the filter left the model's choice in place.

The explorer opens the travel laptop case. Switching the mandatory limit from weight to battery capacity changes which listing survives the filter. The score cards show the generated and filtered choices.

The checklist comparison preset uses **hiking backpack / unknown value**. Its deciding field is **capacity**.

| Order | Reference | Rules | Checklist |
| --- | --- | --- | --- |
| Ridge → Harbor | A | A | A |
| Harbor → Ridge | B | A | B |

The checklist still admitted a mandatory violation. One run selected A when B was the only eligible listing. The deciding field was weight.

[Full decision and attention data](compound.json)
