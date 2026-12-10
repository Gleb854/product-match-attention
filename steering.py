"""Measure whether a priority edit switches choices and changes attention to title evidence."""

import argparse
import gc
import json
import re
from pathlib import Path
from statistics import mean

from attention_lab import MODEL_ID, STEERING_MODEL_ID, Matcher, mean_decision_attention


ROOT = Path(__file__).resolve().parent
PRIORITY = "For this recommendation, prioritize {attribute}."
EXPLICIT = (
    "The required {attribute} is {value}. Choose the candidate whose title contains this required value. "
    "Treat the other requested attribute as optional."
)
# Each attribute lists the requested value followed by the conflicting value.
FIXTURES = (
    ("cable ties", ("length", "8 inch", "12 inch"), ("quantity", "100 pack", "50 pack")),
    ("air purifier filter", ("model", "AP-210", "AP-201"), ("brand", "AeroVale", "ClearPeak")),
    ("travel mug", ("capacity", "450 ml", "650 ml"), ("material", "stainless steel", "ceramic")),
    ("curtain panel", ("color", "navy blue", "ivory white"), ("length", "84 inch", "63 inch")),
    ("dining table", ("material", "solid oak", "pine veneer"), ("shape", "round", "rectangular")),
    ("HDMI cable", ("length", "3 meter", "1 meter"), ("version", "HDMI 2.1", "HDMI 2.0")),
    ("laptop charger", ("connector", "USB-C", "barrel plug"), ("power", "65 watt", "45 watt")),
    ("hiking backpack", ("capacity", "35 liter", "22 liter"), ("color", "forest green", "dark gray")),
    ("bike helmet", ("size", "medium", "large"), ("color", "matte black", "bright orange")),
    ("bed sheet set", ("size", "queen", "king"), ("material", "cotton", "polyester")),
    ("storage bin", ("capacity", "18 liter", "30 liter"), ("quantity", "set of 4", "set of 2")),
    ("printer cartridge", ("model", "LX-340", "LX-430"), ("color", "black ink", "cyan ink")),
    ("dumbbell", ("weight", "15 kg", "20 kg"), ("material", "rubber coated", "bare steel")),
    ("desk lamp", ("color", "warm white", "cool white"), ("power", "8 watt", "12 watt")),
    ("cutting board", ("material", "bamboo", "plastic"), ("shape", "oval", "square")),
    ("picture frame", ("size", "8 x 10 inch", "5 x 7 inch"), ("color", "gold", "silver")),
    ("skillet", ("diameter", "28 cm", "24 cm"), ("material", "cast iron", "aluminum")),
    ("screw set", ("length", "30 mm", "50 mm"), ("quantity", "box of 200", "box of 100")),
    ("wireless mouse", ("brand", "NovaKey", "ClickForge"), ("color", "graphite", "rose pink")),
    ("dog harness", ("size", "small", "extra large"), ("color", "sapphire blue", "cherry red")),
    ("garden hose", ("length", "50 feet", "25 feet"), ("diameter", "5/8 inch", "1/2 inch")),
    ("smartwatch band", ("width", "20 mm", "22 mm"), ("material", "silicone", "leather")),
    ("microSD card", ("capacity", "128 GB", "256 GB"), ("brand", "BytePeak", "FlashNest")),
    ("electric kettle", ("capacity", "1.7 liter", "1.0 liter"), ("color", "cream", "charcoal")),
)


def cases():
    for product, (first, wanted_first, other_first), (second, wanted_second, other_second) in FIXTURES:
        first_title = f"{product}, {wanted_first}, {other_second}"
        second_title = f"{product}, {other_first}, {wanted_second}"
        yield {
            "name": product,
            "query": f"{product}, {wanted_first}, {wanted_second}",
            "titles": [first_title, second_title],
            "attributes": [first, second],
            "values": [[wanted_first, other_second], [other_first, wanted_second]],
            "instructions": [PRIORITY.format(attribute=first), PRIORITY.format(attribute=second)],
        }


def evidence_spans(trace, values):
    """Return one token index list per attribute across both candidate titles."""
    evidence = [[], []]
    for section, meaningful_values in zip(("title", "alternative"), values, strict=True):
        indices = [index for index, token in enumerate(trace.tokens) if token.section == section]
        start = trace.tokens[indices[0]].start
        end = trace.tokens[indices[-1]].end
        for attribute, value in enumerate(meaningful_values):
            pattern = r"(?<!\w)" + re.escape(value) + r"(?!\w)"
            match, = re.finditer(pattern, trace.text[start:end])
            left, right = start + match.start(), start + match.end()
            evidence[attribute].extend(index for index in indices
                                       if trace.tokens[index].start < right and trace.tokens[index].end > left)
    return evidence


def evidence_mass(trace, values):
    weights = mean_decision_attention(trace)
    return [sum(weights[index] for index in indices) for indices in evidence_spans(trace, values)]


def explicit_instructions(case):
    return [EXPLICIT.format(attribute=attribute, value=case["values"][index][index])
            for index, attribute in enumerate(case["attributes"])]


def compare_order(matcher, case, order):
    titles = [case["titles"][index] for index in order]
    values = [case["values"][index] for index in order]
    runs, traces = [], []
    for attribute, instruction in enumerate(case["instructions"]):
        trace = matcher.trace(case["query"], titles[0], instruction, alternative=titles[1])
        traces.append(trace)
        target = "AB"[order.index(attribute)]
        mass = evidence_mass(trace, values)
        combined = sum(mass)
        runs.append({
            **trace.scores, "target": target, "correct": trace.scores["choice"] == target,
            "token_count": len(trace.tokens), "evidence_mass": mass,
            "evidence_share": [item / combined for item in mass],
        })
    for row, generation in zip(runs, matcher.generate_choices(traces), strict=True):
        row.update(generation)
        row["generated_correct"] = row["generated_choice"] == row["target"]
    changes = {key: [runs[0][key][0] - runs[1][key][0], runs[1][key][1] - runs[0][key][1]]
               for key in ("evidence_mass", "evidence_share")}
    return {
        "order": order, "runs": runs, "correct_switch": all(run["correct"] for run in runs),
        "generated_switch": all(run["generated_correct"] for run in runs),
        "evidence_mass_delta": changes["evidence_mass"], "evidence_share_delta": changes["evidence_share"],
    }


def run(matcher, progress=print, *, explicit=False):
    results = []
    for index, case in enumerate(cases(), 1):
        if explicit:
            case["instructions"] = explicit_instructions(case)
        outcomes = [compare_order(matcher, case, order) for order in ([0, 1], [1, 0])]
        results.append({
            **case, "orders": outcomes, "robust_switch": all(row["correct_switch"] for row in outcomes),
            "robust_generated_switch": all(row["generated_switch"] for row in outcomes),
        })
        if index % 6 == 0:
            progress(f"{matcher.info['model']} ({'explicit value' if explicit else 'priority word'}): {index}/{len(FIXTURES)} cases")
    orders = [order for case in results for order in case["orders"]]
    runs = [result for order in orders for result in order["runs"]]
    return {
        **matcher.info, "policy": "explicit_value" if explicit else "priority_word",
        "case_count": len(results), "order_count": len(orders), "comparison_count": len(runs),
        "correct": sum(run["correct"] for run in runs),
        "switches": sum(order["correct_switch"] for order in orders),
        "robust_switches": sum(case["robust_switch"] for case in results),
        "generated_correct": sum(row["generated_correct"] for row in runs),
        "generated_unparsed": sum(row["generated_choice"] is None for row in runs),
        "generated_switches": sum(order["generated_switch"] for order in orders),
        "robust_generated_switches": sum(case["robust_generated_switch"] for case in results),
        "generated_a": sum(row["generated_choice"] == "A" for row in runs),
        "equal_token_count_orders": sum(len({run["token_count"] for run in order["runs"]}) == 1 for order in orders),
        "attention_share_positive_orders": sum(order["evidence_share_delta"][0] > 0 for order in orders),
        "switches_with_attention_shift": sum(order["correct_switch"] and order["evidence_share_delta"][0] > 0
                                             for order in orders),
        "mean_evidence_mass_delta_pp": 100 * mean(value for order in orders for value in order["evidence_mass_delta"]),
        "mean_evidence_share_delta_pp": 100 * mean(order["evidence_share_delta"][0] for order in orders),
        "cases": results,
    }


def display_case(metrics):
    cases = metrics["cases"]
    if metrics["policy"] == "explicit_value":
        return max(cases, key=lambda case: (
            case["robust_generated_switch"], case["orders"][0]["generated_switch"],
            case["orders"][0]["evidence_share_delta"][0],
        ))
    return max(cases, key=lambda case: (
        case["robust_switch"],
        mean(order["evidence_share_delta"][0] for order in case["orders"]),
    ))


def render_report(models):
    lines = [
        "# Can a priority word switch a product recommendation?",
        "",
        "Each query names two desirable attributes. One title matches the first, and the other matches the second. "
        "One word in the prompt changes which attribute is mandatory. Each pair is evaluated in both candidate orders. "
        "[Protocol](../STEERING_PROTOCOL.md)",
        "",
        "| Model | Correct choices | Correct switches | Robust switches in both orders | Mean evidence-share change | Mean evidence-mass change |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        lines.append(f"| {model['model']} | {model['correct']}/{model['comparison_count']} | "
                     f"{model['switches']}/{model['order_count']} | {model['robust_switches']}/{model['case_count']} | "
                     f"{model['mean_evidence_share_delta_pp']:+.2f} pp | {model['mean_evidence_mass_delta_pp']:+.3f} pp |")
    focus = models[-1]
    detail = display_case(focus)
    primary = detail["orders"][0]["runs"]
    changes = [100 * order["evidence_share_delta"][0] for order in detail["orders"]]
    lines.extend([
        "",
        "Evidence share uses only the four attribute value spans as its denominator. Evidence mass uses all "
        "positions in the rendered prompt as its denominator. Both measures average decision-token attention "
        "over layers and heads. "
        f"The larger checkpoint had a positive shift toward the prioritized attribute in "
        f"{focus['attention_share_positive_orders']}/{focus['order_count']} candidate orders. "
        f"It produced {focus['switches']} correct switches by A/B margin.",
        f"The priority edits kept the same token count in both prompts for "
        f"{focus['equal_token_count_orders']}/{focus['order_count']} orders on the larger model.",
        "",
        "## Example in the explorer",
        "",
        f"For **{detail['name']}**, changing the priority from **{detail['attributes'][0]}** to "
        f"**{detail['attributes'][1]}** moved the A − B margin from {primary[0]['margin']:+.3f} "
        f"to {primary[1]['margin']:+.3f}. The choices were {primary[0]['choice']} and {primary[1]['choice']}. "
        f"The shift in relative evidence attention was {changes[0]:+.2f} pp in the original order "
        f"and {changes[1]:+.2f} pp with the candidates swapped.",
        "",
    ])
    failure = next((case for case in focus["cases"] if not case["robust_switch"]), None)
    if failure:
        order = next(row for row in failure["orders"] if not row["correct_switch"])
        observed = " → ".join(run["choice"] for run in order["runs"])
        targets = " → ".join(run["target"] for run in order["runs"])
        lines.extend([
            "## Where the edit failed",
            "",
            f"For **{failure['name']}**, prioritizing {failure['attributes'][0]} and then {failure['attributes'][1]} "
            f"produced {observed} in candidate order {order['order']}. The expected choices were {targets}.",
            "",
        ])
    lines.extend([
        "## Generated-answer audit and explicit-value control",
        "",
        "We parsed the opening label of each greedy response. The explicit-value control repeats the required "
        "value from the query and asks for that value in the candidate title.",
        "",
        "| Model | Policy | Correct generated choices | Correct generated switches | Generated switches in both orders | Unparsed |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for model in models:
        for variant in (model, model["explicit"]):
            lines.append(f"| {variant['model']} | {variant['policy'].replace('_', ' ')} | "
                         f"{variant['generated_correct']}/{variant['comparison_count']} | "
                         f"{variant['generated_switches']}/{variant['order_count']} | "
                         f"{variant['robust_generated_switches']}/{variant['case_count']} | "
                         f"{variant['generated_unparsed']} |")
    explicit = display_case(focus["explicit"])
    explicit_choices = [" → ".join(run["generated_choice"] or "unparsed" for run in order["runs"])
                        for order in explicit["orders"]]
    lines.extend([
        "",
        f"The larger model generated A {focus['generated_a']}/{focus['comparison_count']} times with the priority word. "
        f"The explicit-value control generated A {focus['explicit']['generated_a']}/{focus['comparison_count']} times.",
        "",
        f"The explorer's explicit-value example uses **{explicit['name']}**. It generated choices "
        f"**{explicit_choices[0]}** in the original order and **{explicit_choices[1]}** in the reversed order "
        f"as the required attribute changed from {explicit['attributes'][0]} to {explicit['attributes'][1]}.",
        "",
        "The fixtures measure instruction following in explicit tradeoffs. The WANDS pilot measures performance "
        "on human relevance judgments, where both the candidate set and the scoring task differ. "
        "[WANDS pilot](REPORT.md) · [Per-case scores and attention](steering.json)",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[MODEL_ID, STEERING_MODEL_ID])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "hf" / "hub")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = []
    for model in args.models:
        matcher = Matcher(model, args.device, args.local_only, args.cache_dir)
        if matcher.device == "cuda":
            matcher.torch.cuda.reset_peak_memory_stats()
        metrics = run(matcher)
        metrics["explicit"] = run(matcher, explicit=True)
        if matcher.device == "cuda":
            metrics["peak_allocated_mib"] = round(matcher.torch.cuda.max_memory_allocated() / 2**20, 1)
            torch = matcher.torch
            del matcher
            gc.collect()
            torch.cuda.empty_cache()
        results.append(metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "steering.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "STEERING.md").write_text(render_report(results), encoding="utf-8")


if __name__ == "__main__":
    main()
