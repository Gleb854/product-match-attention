# Can a priority word switch a product recommendation?

Each query names two desirable attributes. One title matches the first, and the other matches the second. One word in the prompt changes which attribute is mandatory. Each pair is evaluated in both candidate orders. [Protocol](../STEERING_PROTOCOL.md)

| Model | Correct choices | Correct switches | Robust switches in both orders | Mean evidence-share change | Mean evidence-mass change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-0.6B | 48/96 | 0/48 | 0/24 | +3.30 pp | +0.012 pp |
| Qwen/Qwen3-1.7B | 47/96 | 0/48 | 0/24 | +7.75 pp | +0.041 pp |

Evidence share uses only the four attribute value spans as its denominator. Evidence mass uses all positions in the rendered prompt as its denominator. Both measures average decision-token attention over layers and heads. The larger checkpoint had a positive shift toward the prioritized attribute in 48/48 candidate orders. It produced 0 correct switches by A/B margin.
The priority edits kept the same token count in both prompts for 48/48 orders on the larger model.

## Example in the explorer

For **dog harness**, changing the priority from **size** to **color** moved the A − B margin from +1.750 to +2.250. The choices were A and A. The shift in relative evidence attention was +14.91 pp in the original order and +12.67 pp with the candidates swapped.

## Where the edit failed

For **cable ties**, prioritizing length and then quantity produced A → A in candidate order [0, 1]. The expected choices were A → B.

## Generated-answer audit and explicit-value control

We parsed the opening label of each greedy response. The explicit-value control repeats the required value from the query and asks for that value in the candidate title.

| Model | Policy | Correct generated choices | Correct generated switches | Generated switches in both orders | Unparsed |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-0.6B | priority word | 48/96 | 0/48 | 0/24 | 0 |
| Qwen/Qwen3-0.6B | explicit value | 48/96 | 0/48 | 0/24 | 0 |
| Qwen/Qwen3-1.7B | priority word | 46/96 | 0/48 | 0/24 | 0 |
| Qwen/Qwen3-1.7B | explicit value | 68/96 | 20/48 | 2/24 | 0 |

The larger model generated A 94/96 times with the priority word. The explicit-value control generated A 76/96 times.

The explorer's explicit-value example uses **hiking backpack**. It generated choices **A → B** in the original order and **B → A** in the reversed order as the required attribute changed from capacity to color.

The fixtures measure instruction following in explicit tradeoffs. The WANDS pilot measures performance on human relevance judgments, where both the candidate set and the scoring task differ. [WANDS pilot](REPORT.md) · [Per-case scores and attention](steering.json)
