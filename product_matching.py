"""Benchmark reference-product matching with a 50-laptop candidate list."""

import argparse
import json
import random
from itertools import product
from math import log2
from pathlib import Path
from statistics import mean

from attention_lab import STEERING_MODEL_ID, Matcher, mean_decision_attention, render_segments
from ranking import (
    DISPLAY_LEVELS, FIELD_PATTERN, ORDERS, RAM_LEVELS, SEED, TOP_K, attention_scores, candidate_section,
    catalog_spans, compare, laptop_catalog, ordered_indices, position_correlation, ranking_rows,
    sample_orders, specification_spans,
)


ROOT = Path(__file__).resolve().parent
BEFORE = "Find the candidates most similar to the reference product overall. Consider all listed specifications."
AFTER = "Find the candidates most similar to the reference product. Give the most weight to matching its RAM capacity and screen resolution."
REFERENCES = (
    "Arden 14 Reference 01 | RAM=32GB | Display=2560x1600 | SSD=1024GB | Weight=1.36kg | Battery=60Wh",
    "Arden 14 Reference 02 | RAM=16GB | Display=1920x1080 | SSD=512GB | Weight=1.27kg | Battery=52Wh",
    "Arden 14 Reference 03 | RAM=24GB | Display=3840x2160 | SSD=512GB | Weight=1.46kg | Battery=56Wh",
)
ALL_FIELDS = ("ram", "display", "ssd", "weight", "battery")
FOCUS_FIELDS = ("ram", "display")
SCORERS = {
    "published": "Answer logits · first release",
    "answer": "Answer logits · repaired",
    "attention_all": "Reference attention · all five fields",
    "attention_focus": "Reference attention · RAM and display",
}
PUBLISHED_TASK = "Compare the catalog candidates with the reference product and matching instruction. Reply with the best candidate's two-letter ID."
MIN_GAIN = 0.02
MIN_WIN_SHARE = 0.8


def heldout_references():
    """One card for each RAM and display combination that the development references do not use."""
    rng = random.Random(SEED + 2)
    used = {(specs["ram"], specs["display"]) for specs in map(parse_specs, REFERENCES)}
    cards = []
    for ram, display in product(RAM_LEVELS, DISPLAY_LEVELS):
        storage, weight, battery = rng.choice((512, 1024)), rng.randrange(125, 151), rng.choice((52, 56, 60, 64))
        if (ram, display) in used:
            continue
        number = len(REFERENCES) + len(cards) + 1
        cards.append(f"Arden 14 Reference {number:02} | RAM={ram}GB | Display={display[0]}x{display[1]} | "
                     f"SSD={storage}GB | Weight={weight / 100:.2f}kg | Battery={battery}Wh")
    return tuple(cards)


def examples():
    titles = [item["title"] for item in next(sample_orders(laptop_catalog()))]
    return [
        {"name": f"50 laptops · match reference {index:02}", "mode": "product_matching",
         "query": reference, "candidates": titles, "before": BEFORE, "after": AFTER, "fields": "RAM, Display"}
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


def gains(candidates, reference):
    return [8 - sum(target_distance(candidate, reference)) for candidate in candidates]


def dcg(values):
    return sum(gain / log2(index + 2) for index, gain in enumerate(values))


def top_metrics(order, candidates, reference):
    distances = [target_distance(candidate, reference) for candidate in candidates]
    values = gains(candidates, reference)
    top = order[:TOP_K]
    return {
        "ndcg_at_10": dcg(values[index] for index in top) / dcg(sorted(values, reverse=True)[:TOP_K]),
        "exact_ram": sum(distances[index][0] == 0 for index in top),
        "exact_display": sum(distances[index][1] == 0 for index in top),
        "exact_both": sum(distances[index] == (0, 0) for index in top),
    }


def random_ndcg(candidates, reference):
    """Expected nDCG@10 of a uniformly random order."""
    values = gains(candidates, reference)
    return mean(values) * dcg([1] * TOP_K) / dcg(sorted(values, reverse=True)[:TOP_K])


def score_metrics(scores, candidates, reference):
    order = ordered_indices(scores)
    return {**top_metrics(order, candidates, reference), "position_rho": position_correlation(scores),
            "top10": order[:TOP_K]}


def trace_metrics(reference, titles, trace, scores):
    """Ranking metrics for one prompt, plus verdict attention on the reference and candidate values."""
    specs = [parse_specs(title) for title in titles]
    result = score_metrics(scores, specs, parse_specs(reference))
    weights = mean_decision_attention(trace)
    for side, fields in (("reference", specification_spans(trace, {"query": reference})),
                         ("candidates", catalog_spans(trace, titles))):
        result[side + "_attention"] = {field: sum(weights[index] for index in indices)
                                      for field, indices in fields.items()}
    return result


def published_readout(matcher, reference, titles, instruction):
    """Repeat the first release's readout: reference before the list and IDs read after 'Best candidate:'."""
    tokenizer, torch = matcher.tokenizer, matcher.torch
    codes = []
    for first, second in product("ABCDEFGHIJKLMNOPQRSTUVWXYZ", repeat=2):
        if len(tokenizer.encode(" " + first + second, add_special_tokens=False)) == 1:
            codes.append(first + second)
    fields = [("task", PUBLISHED_TASK), ("chat", "\n\nInstruction: "), ("instruction", instruction),
              ("chat", "\nReference product: "), ("query", reference)]
    for index, (code, title) in enumerate(zip(codes, titles)):
        fields.extend([("chat", f"\n[{code}] "), (candidate_section(index), title)])
    text, _ = render_segments(tokenizer, fields, "Best candidate:")
    ids = tokenizer(text, add_special_tokens=False).input_ids
    labels = [tokenizer.encode(text + " " + code, add_special_tokens=False)[-1] for code in codes[:len(titles)]]
    with torch.inference_mode():
        logits = matcher.model(input_ids=torch.tensor([ids], device=matcher.device), logits_to_keep=1).logits[0, -1].float()
    return {"logits": logits[labels].cpu().tolist(), "answer_mass": float(logits.softmax(dim=-1)[labels].sum())}


def evaluate(matcher, reference, laptops):
    titles = [item["title"] for item in laptops]
    specs = [parse_specs(title) for title in titles]
    query = parse_specs(reference)
    codes, a, b = compare(matcher, reference, titles, BEFORE, AFTER, reference=True)
    row = {"reference_product": reference, "random_ndcg": random_ndcg(specs, query),
           "spec_distance": top_metrics(reference_ranking(specs, query), specs, query)}
    scores = {}
    for side, trace, instruction in (("before", a, BEFORE), ("after", b, AFTER)):
        published = published_readout(matcher, reference, titles, instruction)
        scores[side] = {
            "published": published["logits"], "answer": trace.scores["logits"],
            "attention_all": attention_scores(trace, ALL_FIELDS), "attention_focus": attention_scores(trace, FOCUS_FIELDS),
        }
        row[side] = {name: score_metrics(values, specs, query) for name, values in scores[side].items()}
        row[side]["published"]["answer_mass"] = published["answer_mass"]
        row[side]["answer"]["answer_mass"] = trace.scores["answer_mass"]
        attention = trace_metrics(reference, titles, trace, trace.scores["logits"])
        row[side]["verdict_attention"] = {key: attention[key] for key in ("reference_attention", "candidates_attention")}
    return row, codes, titles, scores


def paired(rows, left, right):
    """Mean gain of right over left in nDCG@10 and the number of runs where right is higher."""
    differences = [right(row)["ndcg_at_10"] - left(row)["ndcg_at_10"] for row in rows]
    wins = sum(difference > 0 for difference in differences)
    return {"gain": mean(differences), "wins": wins, "runs": len(rows),
            "consistent": mean(differences) >= MIN_GAIN and wins >= MIN_WIN_SHARE * len(rows)}


def summarize(rows):
    metrics = ("ndcg_at_10", "exact_ram", "exact_display", "exact_both", "position_rho")
    summary = {side: {name: {metric: mean(row[side][name][metric] for row in rows) for metric in metrics}
                      for name in SCORERS} for side in ("before", "after")}
    for side in ("before", "after"):
        for name in ("published", "answer"):
            summary[side][name]["answer_mass"] = mean(row[side][name]["answer_mass"] for row in rows)
    summary["spec_distance"] = {metric: mean(row["spec_distance"][metric] for row in rows) for metric in metrics[:4]}
    summary["random_ndcg"] = mean(row["random_ndcg"] for row in rows)
    tests = {
        "instruction": {name: paired(rows, lambda row, n=name: row["before"][n], lambda row, n=name: row["after"][n])
                        for name in SCORERS},
        "attention_vs_answer": paired(rows, lambda row: row["after"]["answer"], lambda row: row["after"]["attention_focus"]),
        "focus_vs_all_fields": {side: paired(rows, lambda row, s=side: row[s]["attention_all"],
                                             lambda row, s=side: row[s]["attention_focus"])
                                for side in ("before", "after")},
        "repair": {side: paired(rows, lambda row, s=side: row[s]["published"], lambda row, s=side: row[s]["answer"])
                   for side in ("before", "after")},
    }
    return {"runs": len(rows), "summary": summary, "tests": tests}


def run(matcher, progress=print):
    splits = {"development": REFERENCES, "heldout": heldout_references()}
    rows = {split: [] for split in splits}
    example = None
    for split, references in splits.items():
        for number, reference in enumerate(references, 1):
            for order, laptops in enumerate(sample_orders(laptop_catalog()), 1):
                row, codes, titles, scores = evaluate(matcher, reference, laptops)
                rows[split].append({"reference": reference.split("|")[0].strip(), "order": order, **row})
                if example is None:
                    example = {
                        "reference_product": reference, "order": order,
                        "ranks": {name: ranking_rows(codes, titles, scores["before"][name], scores["after"][name])
                                  for name in ("answer", "attention_focus")},
                    }
            progress(f"Scored {split} reference {number}/{len(references)}, {ORDERS} candidate orders each")
    return {
        "model": matcher.info, "candidate_count": len(laptop_catalog()), "orders": ORDERS,
        "before_instruction": BEFORE, "after_instruction": AFTER, "scorers": SCORERS,
        "all_fields": ALL_FIELDS, "focus_fields": FOCUS_FIELDS, "thresholds": {"gain": MIN_GAIN, "win_share": MIN_WIN_SHARE},
        "references": {split: len(references) for split, references in splits.items()},
        "splits": {split: summarize(values) for split, values in rows.items()},
        "example": example, "runs": rows,
    }


def name_of(title):
    return title.split("|")[0].strip()


def scorer_table(split):
    s = split["summary"]
    lines = [
        "| Ranking | nDCG@10 · overall instruction | nDCG@10 · focused instruction | Both fields exact in top 10 | Correlation with list position |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, label in SCORERS.items():
        a, b = s["before"][name], s["after"][name]
        lines.append(f"| {label} | {a['ndcg_at_10']:.3f} | {b['ndcg_at_10']:.3f} | {b['exact_both']:.2f} | "
                     f"{b['position_rho']:+.2f} |")
    d = s["spec_distance"]
    lines.append(f"| Equal-weight spec distance | {d['ndcg_at_10']:.3f} | {d['ndcg_at_10']:.3f} | {d['exact_both']:.2f} | — |")
    lines.append(f"| Random order (expected) | {s['random_ndcg']:.3f} | {s['random_ndcg']:.3f} | — | 0 |")
    return lines


def verdict(test):
    return "meets" if test["consistent"] else "does not meet"


def render_report(result):
    held, dev = result["splits"]["heldout"], result["splits"]["development"]
    tests = held["tests"]
    s = held["summary"]
    lines = [
        "# Match a reference laptop across 50 candidates",
        "",
        f"Each run puts {result['candidate_count']} laptop cards and one reference card in a single prompt and ranks the "
        f"candidates. The model is {result['model']['model']}. The settings were fixed on {result['references']['development']} "
        f"development references and then run once on {result['references']['heldout']} held-out references with "
        f"{result['orders']} candidate orders each. [Protocol](../MATCHING_PROTOCOL.md)",
        "",
        f"- Overall instruction · {result['before_instruction']}",
        f"- Focused instruction · {result['after_instruction']}",
        "",
        f"## Held-out references ({held['runs']} runs)",
        "",
        *scorer_table(held),
        "",
        "Exact matches and the position correlation use the focused instruction. A positive correlation means "
        "that candidates near the top of the list are ranked higher.",
        "",
        f"The repaired readout puts {s['after']['answer']['answer_mass']:.1%} of the next-token probability on valid "
        f"candidate IDs. The first-release readout put {s['after']['published']['answer_mass']:.4%} there, because "
        "the model's next token was almost always the opening bracket of a label such as `[AA]`.",
        "",
        "| Comparison on held-out runs | Mean nDCG@10 change | Runs improved | Decision rule |",
        "| --- | ---: | ---: | --- |",
    ]
    rows = [
        ("Reference attention (RAM and display) vs repaired answer logits, focused instruction",
         tests["attention_vs_answer"]),
        ("RAM and display vs all five fields, overall instruction", tests["focus_vs_all_fields"]["before"]),
        ("RAM and display vs all five fields, focused instruction", tests["focus_vs_all_fields"]["after"]),
        *((f"Focused vs overall instruction · {SCORERS[name][0].lower() + SCORERS[name][1:]}", tests["instruction"][name])
          for name in SCORERS),
    ]
    for label, test in rows:
        lines.append(f"| {label} | {test['gain']:+.3f} | {test['wins']}/{test['runs']} | {verdict(test)} |")
    lines.extend([
        "",
        f"The decision rule asks for a mean gain of at least {MIN_GAIN} and an improvement in at least "
        f"{MIN_WIN_SHARE:.0%} of runs.",
        "",
        f"## Development references ({dev['runs']} runs)",
        "",
        *scorer_table(dev),
        "",
    ])
    example = result["example"]
    answer = example["ranks"]["answer"]
    attention = example["ranks"]["attention_focus"]
    query = parse_specs(example["reference_product"])
    exact = [item for item in attention if target_distance(parse_specs(item["title"]), query) == (0, 0)]
    answer_ranks = {item["index"]: item["after_rank"] for item in answer}
    lines.extend([
        "## Explorer example",
        "",
        f"The explorer opens **{example['reference_product']}** in candidate order {example['order']}. With the "
        f"focused instruction, the repaired answer logits rank **{name_of(answer[0]['title'])}** first and reference "
        f"attention on RAM and display ranks **{name_of(attention[0]['title'])}** first.",
        "",
        "The catalog has two laptops that match both target fields. "
        + " ".join(f"**{name_of(item['title'])}** is at rank {item['after_rank']} by attention and "
                   f"{answer_ranks[item['index']]} by answer logits." for item in exact),
        "",
        "The benchmark uses known, structured specifications and a synthetic relevance rule. Attention is used here "
        "as a ranking signal and is judged only by the ranking metrics.",
        "",
        "[All runs, scores and verdict attention](product_matching.json)",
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
