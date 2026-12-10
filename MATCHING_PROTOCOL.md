# Product-to-product matching protocol

Does a broad instruction to prioritize RAM and display resolution retrieve laptops with specifications closer to a reference product?

- Use the 50 synthetic laptops from [the catalog generator](ranking.py) and three fixed reference laptop cards from [the matching benchmark](product_matching.py). The reference has the same five specifications as each candidate. The references span different RAM and display levels, including levels below the catalog maximum.
- Put the reference card and all 50 candidates in the same prompt. Compare an overall similarity instruction with an instruction to prioritize matching the reference's RAM and screen resolution. Both instructions refer to the attributes by name.
- Hold the candidate order and two-letter IDs fixed across each prompt pair. Evaluate five seeded candidate orders per reference, for 15 paired comparisons. Rank by the logits of the allowed IDs. Break ties in input order. Include a deterministic reference baseline that averages distances over all five specifications.
- Evaluate nDCG@10 using a gain that subtracts the RAM and display ordinal distances from eight. Each field contributes equally and each distance ranges from zero to four. Also report the mean count of exact matches for RAM, for display resolution and for both among the top ten. Treat a mean nDCG gain of at least 0.02 and a gain in at least 12 of 15 pairs as consistent in this synthetic pilot.
- Measure verdict-position attention on the RAM and display values of the reference card separately from the same fields in the candidate cards. Also retain attention on the other specification values. Sum the value-token weights and average over layers and heads.

Readers can reproduce the rankings, target gains and attention comparisons with the pinned checkpoint, generated catalog and saved instructions. The default browser example shows the first order of the first reference.
