# Eight-attribute matching protocol

Can the same local model apply a rule with several mandatory checks and ordered preferences? Does supplying verified, per-attribute checks help it choose the right listing?

- Use the 24 synthetic pairs in [compound.py](compound.py). Each candidate has eight fields. Test eight product types under three challenge types: a mandatory limit conflicts with many optional matches, a mandatory value is unknown, or both candidates qualify and the first two optional checks tie. Use exact equality for categories and inclusive comparisons for numeric limits. Treat unknown as a failed check.
- Compute the reference decision before inference. Filter candidates by every mandatory condition and then prefer the candidate that passes the first differing optional check. Each profile has a unique winner. Use two profiles per pair that require different winners, and test both listing orders per profile.
- Run Qwen3-1.7B on CUDA with the same model, rendered listings, query, rule and answer readout in both treatments. The baseline uses rules and raw listing values. The checklist treatment adds the checks passed by each listing (an omitted field fails). It supplies no eligibility verdict, score or recommended listing. Include both the raw choice margin and the parsed first label of a six-token greedy response.
- For each of the 96 decisions per treatment, record correctness, whether the chosen listing violates a mandatory condition, and whether the same item wins when the order is reversed. Count pairs where both profiles are correct in both orders. Count an unparsed response as wrong and record it separately.
- For each profile and order, measure attention at the verdict position on the two title values of the field that decides the reference result. Average over layers and heads. Report the mean change in raw attention mass and in its share of attention on the sixteen field values. Checklist text is outside this denominator.
- Highlight one preset where the checklist corrects the baseline in both orders if available. Use a fixed case order to break ties. Keep all runs and failure cases in the report. This comparison tests decomposition with verified structured data.

## Follow-up after the initial run

The checklist still allowed mandatory violations. Apply a deterministic mandatory-eligibility filter to the rules-only choices. When exactly one listing qualifies, use it. When both qualify, keep the generated choice. This follow-up uses verified fixture fields and measures the hybrid pipeline's decisions. Compare its violation rate and accuracy on the same orders. Also compare the two policy prompts within each order and report how often the rules-only prompt raises the decisive field's attention share under its own policy.

## Follow-up: answer readout and position bias

The first run decided from the first label of a greedy response. Qwen3-1.7B wrote `**A**` in 92 of 96 rules-only decisions, while the reference winner sat in slot A half the time. Its next-token probability on ` A` and ` B` after `Verdict:` was close to zero, because the response opens with ` **`.

- Add a readout that covers both answer formats. The probability of A is P(` A`) + P(` **`) × P(`A` after ` **`), and the same for B.
- Add an order-balanced choice. For each profile and treatment, average a listing's margin over the two listing orders, counting it as A in one and as B in the other. Apply the mandatory filter to the balanced choice as well.
- Report correct decisions, the share of A choices and mandatory violations for the generated label, the new readout and the balanced choice, with and without the filter. Pairs, profiles, prompts and attention measures are unchanged.
