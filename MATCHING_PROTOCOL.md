# Product-to-product matching protocol

Does a broad instruction to prioritize RAM and display resolution retrieve laptops with specifications closer to a reference product?

- Use the 50 synthetic laptops from [the catalog generator](ranking.py) and three fixed reference laptop cards from [the matching benchmark](product_matching.py). The reference has the same five specifications as each candidate. The references span different RAM and display levels, including levels below the catalog maximum.
- Put the reference card and all 50 candidates in the same prompt. Compare an overall similarity instruction with an instruction to prioritize matching the reference's RAM and screen resolution. Both instructions refer to the attributes by name.
- Hold the candidate order and two-letter IDs fixed across each prompt pair. Evaluate five seeded candidate orders per reference, for 15 paired comparisons. Rank by the logits of the allowed IDs. Break ties in input order. Include a deterministic reference baseline that averages distances over all five specifications.
- Evaluate nDCG@10 using a gain that subtracts the RAM and display ordinal distances from eight. Each field contributes equally and each distance ranges from zero to four. Also report the mean count of exact matches for RAM, for display resolution and for both among the top ten. Treat a mean nDCG gain of at least 0.02 and a gain in at least 12 of 15 pairs as consistent in this synthetic pilot.
- Measure verdict-position attention on the RAM and display values of the reference card separately from the same fields in the candidate cards. Also retain attention on the other specification values. Sum the value-token weights and average over layers and heads.

Readers can reproduce the rankings, target gains and attention comparisons with the pinned checkpoint, generated catalog and saved instructions.

## Follow-up: answer readout and reference attention

The first run gained 0.011 nDCG@10 from the focused instruction, and both prompts stayed far below the spec-distance baseline. A check of that run on the first reference found two problems with the readout. The prompt labels candidates as `[AA]`, so after `Best candidate:` the model puts 95% of its next-token probability on ` [`. The ` AA` to ` CA` tokens that the ranking read held almost none of it. Their logits had a Spearman correlation of 0.87 with the logits for the same prompt after replacing every candidate with `N/A`, and −0.19 with the target gain. Ending the answer prefix with `[` moves the probability onto the IDs. The ranking below the first few places still followed list position (ρ ≈ 0.8 against input order).

The follow-up keeps the catalog, orders, instructions, gain and thresholds. It changes the readout and adds a second scorer.

- Put the reference card after the candidate list, so its tokens can attend to every candidate. End the answer prefix with `Best candidate: [` and read the logits of the IDs written without a leading space. Report the probability on valid IDs. The as-published readout is scored on the same runs for comparison.
- Score each candidate by the attention that the reference's value tokens give it. For a chosen set of reference fields, average the attention from each field's value tokens to all tokens of the candidate, then average over fields, heads and all layers. Subtract the same score from a pass where each reference value is replaced by `N/A`. This removes the share that a candidate receives because of its position in the list. The overall reading uses all five fields. The focused reading uses RAM and display.
- These settings were fixed on the three original references: all layers, equal weight per field and the `N/A` card for calibration. They are not tuned further.
- Confirm on held-out references. The catalog has 25 RAM and display combinations. Excluding the three used for development leaves 22 reference cards, numbered 04 to 25. Their SSD, weight and battery values come from a seeded draw over the catalog's own values. With five orders each, that gives 110 held-out runs.
- Report each scorer under each instruction: nDCG@10, exact matches in the top ten, and the Spearman correlation between the score and input position. Include the spec-distance baseline and the expected nDCG@10 of a random order.
- Decision rules for the held-out runs. Use reference attention as the explorer's default ranking if its focused reading beats the repaired answer logits under the focused instruction by at least 0.02 nDCG@10 and in at least 80% of runs. Apply the same threshold to the instruction comparison within each scorer, and to the focused field reading against all five fields under the same instruction.

Attention is still a description of routing inside the forward pass. Here it is used as a ranking signal and judged only by the ranking metrics. [In-context re-ranking with attention](https://arxiv.org/abs/2410.02642) · [Calibrating a content-free input](https://arxiv.org/abs/2102.09690)
