# Attribute-priority experiment

Can a one-word change in the priority instruction switch the chosen recommendation between two plausible titles? Do verdict-position attention weights move toward the requested attribute values in the titles?

- Use the 24 synthetic fixtures in [steering.py](steering.py). Each query requests two attributes. One candidate satisfies the first, and the other satisfies the second. Both preserve the product type. The labels follow directly from the stated priority and the authored fixture values.
- Keep the query, titles, answer prefix and instruction template fixed. Swap the single attribute name in the priority instruction. Render both candidate orders to control position and answer-letter preference. Each model sees 96 comparisons. Score A and B using the same single-token logit margin as the WANDS pilot.
- Evaluate the pinned Qwen3-0.6B and Qwen3-1.7B instruction checkpoints using eager attention on the GPU. Report correct choices over all comparisons, correct switches between the two policies for the same order, and cases that switch correctly in both orders. Treat a case as a robust switch only when all four choices agree with their priorities.
- Compare the decision token's attention on the two competing attributes. For each attribute, sum the attention on its two value spans across the candidates and average over heads and layers. Report the change in raw attention mass and in its share of the combined mass on the four spans. Use the same spans in either policy. Count correct switches with and without a rise in attention share toward the prioritized attribute.
- For the browser, show the first robust switch with the largest average increase in relative evidence attention on the larger model. Keep the full set in the saved results. Report an example of a failed or order-sensitive switch. This experiment evaluates controlled instruction following with synthetic titles. The separate WANDS run measures exact-match ranking on judged catalog titles.

## Follow-up after the initial run

The larger model's unconstrained next token often introduces bold Markdown. Audit the label in the first six greedy output tokens and record parsing failures. Keep the original A/B margin and report both readouts. Apply the same audit to an explicit-value control that repeats the required value from the query and asks the model to pick the title containing it. This control uses the same fixtures and both orders. It tests a clearer, easier instruction on known examples.

The explorer opens an explicit-value example that switched correctly in both orders, when available. Choose the qualifying fixture with the largest evidence-share shift in the original order. Keep the priority-word example directly below it in the preset menu.

## Follow-up: answer readout and position bias

A check of the saved runs found two problems. Qwen3-1.7B starts almost every answer with ` **`, the opening of a bold label, so the ` A` and ` B` tokens read after `Verdict:` held under 1% of its next-token probability. Qwen3-0.6B puts most of its probability on them. Both models also choose A far more often than B, whichever title is in that slot.

- Read the answer in both formats. The probability of A is P(` A`) + P(` **`) × P(`A` after ` **`), and the same for B. The margin is the difference of their logarithms. Report the probability on the two labels under the old and the new readout. Keep the old margin in the saved results.
- Balance the candidate order. Each fixture is scored in both orders, so average a listing's margin over the two orders, counting it as A in one and as B in the other. A constant preference for the A slot cancels in that average. The balanced choice is the same in both orders, so a correct balanced choice under both priorities is a robust switch.
- For each model and policy, report the correct choices under the new readout, how often it picks A, and the correct balanced choices and switches. Fixtures, prompts, orders, attention measures and the generated-answer audit are unchanged. This rerun has no new decision threshold.
