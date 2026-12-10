"""Benchmark reference-product matching with a 50-laptop candidate list."""

import argparse
import json
from math import log2
from pathlib import Path
from statistics import mean

from attention_lab import STEERING_MODEL_ID, Matcher, mean_decision_attention
from ranking import (
    DISPLAY_LEVELS, FIELD_PATTERN, ORDERS, RAM_LEVELS, TOP_K, catalog_spans, compare, laptop_catalog,
    ordered_indices, ranking_rows, sample_orders, specification_spans,
)


ROOT = Path(__file__).resolve().parent
BEFORE = "Find the candidates most similar to the reference product overall. Consider all listed specifications."
AFTER = "Find the candidates most similar to the reference product. Give the most weight to matching its RAM capacity and screen resolution."
REFERENCES = (
    "Arden 14 Reference 01 | RAM=32GB | Display=2560x1600 | SSD=1024GB | Weight=1.36kg | Battery=60Wh",
    "Arden 14 Reference 02 | RAM=16GB | Display=1920x1080 | SSD=512GB | Weight=1.27kg | Battery=52Wh",
    "Arden 14 Reference 03 | RAM=24GB | Display=3840x2160 | SSD=512GB | Weight=1.46kg | Battery=56Wh",
)


def examples():
    titles = [item["title"] for item in next(sample_orders(laptop_catalog()))]
    return [
        {"name": f"50 laptops · match reference {index:02}", "mode": "product_matching",
         "query": reference, "candidates": titles, "before": BEFORE, "after": AFTER}
        for index, reference in enumerate(REFERENCES, 1)
    ]


def parse_specs(title):
    fields = {match[1].strip().casefold(): match[2].strip() for match in FIELD_PATTERN.finditer(title)}
    return {
        "ram": int(fields["ram"].removesuffix("GB")),
        "display": tuple(map(int, fields["display"].split("x"))),
        "ssd": int(fields["ssd"].removesuffix("GB")),
        "weight": round(float(fields["weight"].removesuffix("kg")) * 100),
        "battery": int(fields["battery"].removesuffix("Wh")),
    }


def target_distance(specs, reference):
    return (
        abs(RAM_LEVELS.index(specs["ram"]) - RAM_LEVELS.index(reference["ram"])),
        abs(DISPLAY_LEVELS.index(specs["display"]) - DISPLAY_LEVELS.index(reference["display"])),
    )


def reference_ranking(candidates, reference):
    """Rank by equally weighted, normalized distances on the five observed fields."""
    def distance(candidate):
        memory, display = target_distance(candidate, reference)
        return (memory / (len(RAM_LEVELS) - 1) + display / (len(DISPLAY_LEVELS) - 1)
                + int(candidate["ssd"] != reference["ssd"]) + abs(candidate["weight"] - reference["weight"]) / 25
                + abs(candidate["battery"] - reference["battery"]) / 12)

    return sorted(range(len(candidates)), key=lambda index: (distance(candidates[index]), index))


def top_metrics(order, candidates, reference):
    distances = [target_distance(candidate, reference) for candidate in candidates]
    gains = [8 - sum(distance) for distance in distances]
    top = order[:TOP_K]

    def dcg(values):
        return sum(gain / log2(index + 2) for index, gain in enumerate(values))

    return {
        "ndcg_at_10": dcg(gains[index] for index in top) / dcg(sorted(gains, reverse=True)[:TOP_K]),
        "exact_ram": sum(distances[index][0] == 0 for index in top),
        "exact_display": sum(distances[index][1] == 0 for index in top),
        "exact_both": sum(distances[index] == (0, 0) for index in top),
    }


def trace_metrics(reference, titles, trace):
    specs = [parse_specs(title) for title in titles]
    result = top_metrics(ordered_indices(trace.scores["logits"]), specs, parse_specs(reference))
    weights = mean_decision_attention(trace)
    for side, fields in (("reference", specification_spans(trace, {"query": reference})),
                         ("candidates", catalog_spans(trace, titles))):
        result[side + "_attention"] = {field: sum(weights[index] for index in indices)
                                      for field, indices in fields.items()}
    return result


def run(matcher, progress=print):
    rows = []
    for number, reference in enumerate(REFERENCES, 1):
        for order, laptops in enumerate(sample_orders(laptop_catalog()), 1):
            titles = [item["title"] for item in laptops]
            codes, a, b = compare(matcher, reference, titles, BEFORE, AFTER, reference=True)
            specs = [parse_specs(title) for title in titles]
            query = parse_specs(reference)
            rows.append({
                "reference": number, "order": order, "reference_product": reference,
                "before": trace_metrics(reference, titles, a), "after": trace_metrics(reference, titles, b),
                "spec_distance": top_metrics(reference_ranking(specs, query), specs, query),
                "ranks": ranking_rows(codes, titles, a, b),
            })
        progress(f"Scored {number}/{len(REFERENCES)} reference products, {ORDERS} candidate orders each")
    metric_names = ("ndcg_at_10", "exact_ram", "exact_display", "exact_both")
    summary = {variant: {name: mean(row[variant][name] for row in rows) for name in metric_names}
               for variant in ("before", "after", "spec_distance")}
    for variant in ("before", "after"):
        for side in ("reference", "candidates"):
            field = side + "_attention"
            summary[variant][field] = {
                name: mean(row[variant][field][name] for row in rows)
                for name in rows[0][variant][field]
            }
    differences = [row["after"]["ndcg_at_10"] - row["before"]["ndcg_at_10"] for row in rows]
    return {
        "model": matcher.info, "candidate_count": len(titles), "reference_count": len(REFERENCES), "orders": ORDERS,
        "before_instruction": BEFORE, "after_instruction": AFTER, "runs": rows, "summary": summary,
        "ndcg_gain": mean(differences), "improved_runs": sum(gain > 0 for gain in differences),
        "consistent_gain": mean(differences) >= 0.02 and sum(gain > 0 for gain in differences) >= 12,
    }


def render_report(result):
    a, b, d = (result["summary"][variant] for variant in ("before", "after", "spec_distance"))
    lines = [
        "# Match a reference laptop across 50 candidates",
        "",
        f"Compared two general instructions on {result['reference_count']} reference products. Each one used "
        f"{result['orders']} orders of the same {result['candidate_count']} candidates. [Protocol](../MATCHING_PROTOCOL.md)",
        "",
        f"- Overall similarity · {result['before_instruction']}",
        f"- RAM and display match · {result['after_instruction']}",
        "",
        "| Mean across pairs | Overall similarity | RAM and display match | Equal-weight spec distance |",
        "| --- | ---: | ---: | ---: |",
        f"| nDCG@10 for RAM and display | {a['ndcg_at_10']:.3f} | {b['ndcg_at_10']:.3f} | {d['ndcg_at_10']:.3f} |",
    ]
    for metric, label in (("exact_ram", "Exact RAM in top 10"), ("exact_display", "Exact display in top 10"),
                          ("exact_both", "Both fields exact in top 10")):
        lines.append(f"| {label} | {a[metric]:.2f} | {b[metric]:.2f} | {d[metric]:.2f} |")
    lines.extend([
        "",
        f"Focused instructions changed nDCG by **{result['ndcg_gain']:+.3f}**, improving "
        f"**{result['improved_runs']}/{len(result['runs'])}** runs. "
        + ("The pilot met its consistency threshold." if result["consistent_gain"]
           else "The pilot fell short of its consistency threshold."),
        "",
        "| Attention mass over the prompt | Overall similarity | RAM and display match |",
        "| --- | ---: | ---: |",
    ])
    for side, label in (("reference", "Reference"), ("candidates", "Candidates")):
        for field in ("ram", "display"):
            key = side + "_attention"
            lines.append(f"| {label} {field.upper() if field == 'ram' else field} values | {a[key][field]:.3%} | {b[key][field]:.3%} |")
    first = result["runs"][0]
    best_before = next(item for item in first["ranks"] if item["before_rank"] == 1)
    best_after = first["ranks"][0]
    query = parse_specs(first["reference_product"])
    example = max((item for item in first["ranks"] if target_distance(parse_specs(item["title"]), query) == (0, 0)),
                  key=lambda item: item["change"])
    lines.extend([
        "",
        f"The explorer opens **{first['reference_product']}**. In that run the overall-similarity prompt ranked "
        f"**{best_before['title'].split('|')[0].strip()}** first. The focused prompt ranked "
        f"**{best_after['title'].split('|')[0].strip()}** first.",
        "",
        f"**{example['title'].split('|')[0].strip()}** matches both target fields and moved from rank "
        f"**{example['before_rank']}** to **{example['after_rank']}** in that order.",
        "",
        "| Reference | Overall similarity nDCG | Focused nDCG | Spec distance nDCG |",
        "| --- | ---: | ---: | ---: |",
    ])
    for number in range(1, result["reference_count"] + 1):
        runs = [row for row in result["runs"] if row["reference"] == number]
        averages = [mean(row[variant]["ndcg_at_10"] for row in runs)
                    for variant in ("before", "after", "spec_distance")]
        lines.append(f"| {number:02} | " + " | ".join(f"{value:.3f}" for value in averages) + " |")
    lines.extend([
        "",
        "The benchmark uses known, structured specifications and a synthetic relevance rule. "
        "The attention measurements and the rank metrics are separate observations from the same prompt edits.",
        "",
        "[All rankings and attention measurements](product_matching.json)",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "hf" / "hub")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    matcher = Matcher(STEERING_MODEL_ID, args.device, args.local_only, args.cache_dir)
    result = run(matcher)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "product_matching.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "PRODUCT_MATCHING.md").write_text(render_report(result), encoding="utf-8")


if __name__ == "__main__":
    main()
