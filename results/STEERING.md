# Can a priority word switch a product recommendation?

Each query names two desirable attributes. One title matches the first, and the other matches the second. One word in the prompt changes which attribute is mandatory. Each pair is evaluated in both candidate orders. [Protocol](../STEERING_PROTOCOL.md)

A choice is the more probable answer label. Qwen3-1.7B usually opens its answer with `**`, so each label counts in either form: ` A`, or `**` followed by `A`. The order-balanced choice averages a listing's margin over the two candidate orders, which cancels a fixed preference for the first slot.

| Model | Policy | Probability on ` A` and ` B` | Probability on A and B in either form | Correct choices | A choices | Correct order-balanced choices | Order-balanced switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-0.6B | priority word | 96.6% | 100.0% | 48/96 | 96/96 | 20/48 | 2/24 |
| Qwen/Qwen3-0.6B | explicit value | 93.3% | 100.0% | 48/96 | 96/96 | 44/48 | 20/24 |
| Qwen/Qwen3-1.7B | priority word | 0.3% | 100.0% | 47/96 | 95/96 | 16/48 | 0/24 |
| Qwen/Qwen3-1.7B | explicit value | 0.5% | 100.0% | 70/96 | 74/96 | 43/48 | 19/24 |

The correct label is A in half of the comparisons. The larger model chose A in 95/96 priority-word comparisons and 74/96 explicit-value comparisons. With the slot preference averaged out, the explicit value picked the listing with the required value in 43/48 decisions. The priority word did so in 16/48.

The next measure was added after these results were in. For each case, it compares the balanced margin under the two priorities and checks whether it moves toward the listing with the prioritized attribute. Qwen/Qwen3-0.6B: priority word 9/24, explicit value 24/24. Qwen/Qwen3-1.7B: priority word 1/24, explicit value 24/24. On the larger model, attention to the prioritized values rose in 48/48 priority-word orders, while the balanced margin moved toward that listing in 1/24 cases.

## Attention to the attribute values

| Model | Orders with a shift toward the prioritized attribute | Mean evidence-share change | Mean evidence-mass change |
| --- | ---: | ---: | ---: |
| Qwen/Qwen3-0.6B | 46/48 | +3.30 pp | +0.012 pp |
| Qwen/Qwen3-1.7B | 48/48 | +7.75 pp | +0.041 pp |

These rows use the priority-word prompts. Evidence share uses only the four attribute value spans as its denominator. Evidence mass uses all positions in the rendered prompt as its denominator. Both measures average decision-token attention over layers and heads. The larger model made 0/48 correct switches by label probability. The priority edits kept the same token count in both prompts for 48/48 orders on the larger model.

## Example in the explorer

For **dog harness**, changing the priority from **size** to **color** moved the A − B margin from +3.249 to +2.500. The choices were A and A. The shift in relative evidence attention was +14.91 pp in the original order and +12.67 pp with the candidates swapped.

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
