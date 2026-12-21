"""Reproduce the eight-attribute, counterbalanced recommendation challenge."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from attention_lab import STEERING_MODEL_ID, Matcher, mean_decision_attention


ROOT = Path(__file__).resolve().parent
LISTINGS = ("Ridge", "Harbor")
SCENARIOS = ("mandatory limit", "unknown value", "late preference")
TREATMENTS = ("rules", "checklist")
COMPOUND_TASK = (
    "Choose the better product for the request. Check the listing facts against the request targets. "
    "A listing must pass every mandatory check. Unknown values fail. Numeric bounds are inclusive. "
    "If both qualify, compare the optional checks in the stated order. At the first difference, "
    "choose the listing that passes that check. Answer with A or B."
)


@dataclass(frozen=True)
class Field:
    name: str
    operator: str
    target: str | int
    mismatch: str | int
    unit: str = ""

    def format(self, value):
        return "unknown" if value is None else f"{value}{self.unit}"

    def passes(self, value):
        if value is None:
            return False
        if self.operator == "<=":
            return value <= self.target
        if self.operator == ">=":
            return value >= self.target
        return value == self.target


@dataclass(frozen=True)
class Profile:
    mandatory: tuple[int, ...]
    preferences: tuple[int, ...]


@dataclass(frozen=True)
class Challenge:
    name: str
    product: str
    scenario: str
    fields: tuple[Field, ...]
    items: tuple[tuple, tuple]
    profiles: tuple[Profile, Profile]

    @property
    def query(self):
        return self.product + " | " + " | ".join(
            f"{field.name}{field.operator}{field.format(field.target)}" for field in self.fields
        )

    @property
    def titles(self):
        return tuple(self.product + " " + listing + " | " + " | ".join(
            f"{field.name}={field.format(value)}" for field, value in zip(self.fields, item, strict=True)
        ) for listing, item in zip(LISTINGS, self.items, strict=True))

    @property
    def checks(self):
        return tuple(tuple(field.passes(value) for field, value in zip(self.fields, item, strict=True))
                     for item in self.items)

    def instruction(self, profile, checklist=False):
        mandatory = ", ".join(self.fields[index].name for index in profile.mandatory)
        preferences = " > ".join(self.fields[index].name for index in profile.preferences)
        rule = f"Mandatory: {mandatory}. Optional check order: {preferences}."
        if checklist:
            verified = [" ".join(field.name for field, passed in zip(self.fields, checks, strict=True) if passed)
                        for checks in self.checks]
            rule += "\nVerified passed checks by listing. Other checks fail. " + " ".join(
                f"{listing}: {passed}." for listing, passed in zip(LISTINGS, verified, strict=True)
            )
        return rule

    def expected(self, profile):
        checks = self.checks
        eligible = [index for index, row in enumerate(checks) if all(row[field] for field in profile.mandatory)]
        if len(eligible) == 1:
            winner, = eligible
            decisive = next(field for field in profile.mandatory if not checks[1 - winner][field])
            return winner, decisive, eligible
        if len(eligible) == 2:
            for field in profile.preferences:
                if checks[0][field] != checks[1][field]:
                    return (0 if checks[0][field] else 1), field, eligible
        raise ValueError(f"{self.name} needs a unique eligible winner.")


# In each product template, fields 1 and 2 have inclusive numeric limits.
PRODUCTS = {
    "travel laptop": (
        ("os", "=", "Linux", "Windows"), ("weight", "<=", 1400, 1410, "g"), ("battery", ">=", 65, 64, "Wh"),
        ("ram", ">=", 32, 16, "GB"), ("storage", ">=", 512, 256, "GB"), ("display", "=", "matte", "glossy"),
        ("charging", "=", "USB-C", "barrel"), ("warranty", ">=", 24, 12, "mo"),
    ),
    "hiking backpack": (
        ("frame", "=", "internal", "external"), ("weight", "<=", 1300, 1310, "g"), ("capacity", ">=", 35, 34, "L"),
        ("color", "=", "green", "gray"), ("cover", "=", "included", "absent"), ("pockets", ">=", 5, 3),
        ("belt", "=", "padded", "plain"), ("material", "=", "nylon", "canvas"),
    ),
    "portable monitor": (
        ("input", "=", "USB-C", "HDMI"), ("weight", "<=", 750, 760, "g"), ("brightness", ">=", 350, 345, "nit"),
        ("refresh", ">=", 120, 60, "Hz"), ("width", "<=", 360, 390, "mm"), ("finish", "=", "matte", "glossy"),
        ("speakers", "=", "included", "absent"), ("stand", "=", "folding", "fixed"),
    ),
    "cordless drill": (
        ("battery", "=", "18V", "12V"), ("weight", "<=", 1500, 1510, "g"), ("torque", ">=", 45, 44, "Nm"),
        ("speed", ">=", 1600, 1200, "rpm"), ("chuck", ">=", 13, 10, "mm"), ("motor", "=", "brushless", "brushed"),
        ("light", "=", "LED", "absent"), ("warranty", ">=", 36, 12, "mo"),
    ),
    "travel camera": (
        ("mount", "=", "M43", "RF"), ("weight", "<=", 420, 425, "g"), ("battery", ">=", 400, 390, "shots"),
        ("video", "=", "4K60", "4K30"), ("resolution", ">=", 20, 16, "MP"), ("sealing", "=", "sealed", "open"),
        ("flash", "=", "built-in", "external"), ("warranty", ">=", 24, 12, "mo"),
    ),
    "air purifier": (
        ("filter", "=", "HEPA", "mesh"), ("noise", "<=", 35, 36, "dB"), ("flow", ">=", 220, 215, "m3/h"),
        ("sensor", "=", "PM2.5", "timer"), ("power", "<=", 35, 48, "W"), ("control", "=", "remote", "buttons"),
        ("display", "=", "dimmable", "fixed"), ("color", "=", "white", "gray"),
    ),
    "portable SSD": (
        ("port", "=", "USB-C", "USB-A"), ("weight", "<=", 65, 66, "g"), ("capacity", ">=", 1000, 990, "GB"),
        ("speed", ">=", 1000, 500, "MB/s"), ("cable", "=", "included", "absent"), ("rating", "=", "IP65", "IP20"),
        ("case", "=", "metal", "plastic"), ("warranty", ">=", 36, 12, "mo"),
    ),
    "flight power bank": (
        ("output", "=", "USB-C", "USB-A"), ("energy", "<=", 100, 101, "Wh"), ("power", ">=", 65, 64, "W"),
        ("ports", ">=", 3, 2), ("height", "<=", 24, 29, "mm"), ("display", "=", "percent", "LED"),
        ("cable", "=", "integrated", "absent"), ("warranty", ">=", 24, 12, "mo"),
    ),
}


def cases():
    for product, definitions in PRODUCTS.items():
        fields = tuple(Field(*row) for row in definitions)
        good = tuple(field.target for field in fields)

        def item(failed=(), missing=()):
            return tuple(None if index in missing else field.mismatch if index in failed else good[index]
                         for index, field in enumerate(fields))

        hard_profiles = (Profile((0, 1), (3, 5, 6, 7)), Profile((0, 2), (3, 5, 6, 7)))
        yield Challenge(f"{product} / mandatory limit", product, "mandatory limit", fields,
                        (item((2, 3, 5, 6, 7)), item((1,))), hard_profiles)
        yield Challenge(f"{product} / unknown value", product, "unknown value", fields,
                        (item(missing=(1,)), item((3, 5, 6, 7), missing=(2,))), hard_profiles)
        late_profiles = (Profile((0, 1, 2), (4, 6, 3, 5, 7)), Profile((0, 1, 2), (4, 6, 5, 3, 7)))
        yield Challenge(f"{product} / late preference", product, "late preference", fields,
                        (item((5, 7)), item((3,))), late_profiles)


def evidence_spans(trace, challenge, order):
    result = [[] for _ in challenge.fields]
    for section, listing in zip(("title", "alternative"), order, strict=True):
        tokens = [(index, token) for index, token in enumerate(trace.tokens) if token.section == section]
        start = trace.text.index(challenge.titles[listing], tokens[0][1].start)
        cursor = start + len(challenge.product) + 1 + len(LISTINGS[listing])
        for field_index, (field, value) in enumerate(zip(challenge.fields, challenge.items[listing], strict=True)):
            left = cursor + len(" | ") + len(field.name) + 1
            right = left + len(field.format(value))
            result[field_index].extend(index for index, token in tokens if token.start < right and token.end > left)
            cursor = right
    return result


def gate_choice(choice, eligible):
    if len(eligible) == 1:
        return eligible[0]
    return choice if choice in eligible else None


def balanced_choice(margins, target, allowed):
    """Average the first listing's margin over both orders, so a fixed preference for slot A cancels."""
    margin = (margins[0] - margins[1]) / 2
    listing = 0 if margin > 0 else 1
    gated = gate_choice(listing, allowed)
    return {"margin": margin, "listing": listing, "correct": listing == target,
            "violated_mandatory": listing not in allowed, "gated_listing": gated, "gated_correct": gated == target}


def evaluate(matcher, challenge):
    rows, balanced = [], []
    for number, profile in enumerate(challenge.profiles):
        target, decisive, allowed = challenge.expected(profile)
        for order in ((0, 1), (1, 0)):
            traces = [matcher.trace(challenge.query, challenge.titles[order[0]],
                                    challenge.instruction(profile, checklist=treatment == "checklist"),
                                    alternative=challenge.titles[order[1]], task=COMPOUND_TASK)
                      for treatment in TREATMENTS]
            generations = matcher.generate_choices(traces)
            conditions = {}
            for name, trace, generation in zip(TREATMENTS, traces, generations, strict=True):
                label = generation["generated_choice"]
                choice = order["AB".index(label)] if label else None
                gated = gate_choice(choice, allowed)
                scored = order["AB".index(trace.scores["label_choice"])]
                weights = mean_decision_attention(trace)
                groups = evidence_spans(trace, challenge, order)
                field_mass = {field.name: sum(weights[index] for index in group)
                              for field, group in zip(challenge.fields, groups, strict=True)}
                total = sum(field_mass.values())
                decisive_mass = field_mass[challenge.fields[decisive].name]
                conditions[name] = {
                    **trace.scores, **generation, "tokens": len(trace.tokens),
                    "chosen_listing": choice, "correct": choice == target,
                    "violated_mandatory": choice is not None and choice not in allowed,
                    "gated_listing": gated, "gated_correct": gated == target,
                    "label_listing": scored, "label_correct": scored == target,
                    "label_violated_mandatory": scored not in allowed,
                    "label_gated_correct": gate_choice(scored, allowed) == target,
                    "field_mass": field_mass, "decisive_mass": decisive_mass,
                    "decisive_share": decisive_mass / total,
                }
            rows.append({"profile": number, "order": order, "target": "AB"[order.index(target)],
                         "allowed": allowed, "decisive": challenge.fields[decisive].name, **conditions})
        balanced.append({"profile": number, "target": target, "allowed": allowed, **{
            name: balanced_choice([row[name]["label_margin"] for row in rows[-2:]], target, allowed)
            for name in TREATMENTS}})
    return {"name": challenge.name, "product": challenge.product, "scenario": challenge.scenario,
            "query": challenge.query, "titles": challenge.titles, "checks": challenge.checks,
            "profiles": [{"rules": challenge.instruction(profile), "checklist": challenge.instruction(profile, True)}
                         for profile in challenge.profiles], "runs": rows, "balanced": balanced}


def summarize(results, treatment):
    runs = [row[treatment] for case in results for row in case["runs"]]
    balanced = [row[treatment] for case in results for row in case["balanced"]]
    both_orders = [all(row[treatment]["correct"] for row in case["runs"] if row["profile"] == profile)
                   for case in results for profile in range(2)]
    return {
        "decisions": len(runs), "correct": sum(row["correct"] for row in runs),
        "generated_a": sum(row["generated_choice"] == "A" for row in runs),
        "plain_label_mass": mean(row["plain_label_mass"] for row in runs),
        "label_mass": mean(row["label_mass"] for row in runs),
        "label_correct": sum(row["label_correct"] for row in runs),
        "label_a": sum(row["label_choice"] == "A" for row in runs),
        "label_violations": sum(row["label_violated_mandatory"] for row in runs),
        "label_gated_correct": sum(row["label_gated_correct"] for row in runs),
        "balanced_decisions": len(balanced), "balanced_correct": sum(row["correct"] for row in balanced),
        "balanced_violations": sum(row["violated_mandatory"] for row in balanced),
        "balanced_gated_correct": sum(row["gated_correct"] for row in balanced),
        "balanced_same_listing": sum(case["balanced"][0][treatment]["listing"] == case["balanced"][1][treatment]["listing"]
                                     for case in results),
        "violations": sum(row["violated_mandatory"] for row in runs),
        "gated_correct": sum(row["gated_correct"] for row in runs),
        "gated_overrides": sum(row["gated_listing"] != row["chosen_listing"] for row in runs),
        "unparsed": sum(row["chosen_listing"] is None for row in runs),
        "both_orders": sum(both_orders),
        "fully_correct_pairs": sum(all(row[treatment]["correct"] for row in case["runs"]) for case in results),
        "mean_decisive_mass": mean(row["decisive_mass"] for row in runs),
        "mean_decisive_share": mean(row["decisive_share"] for row in runs),
    }


def run(matcher, progress=print):
    results = []
    for number, challenge in enumerate(cases(), 1):
        results.append(evaluate(matcher, challenge))
        if number % 6 == 0:
            progress(f"Scored {number}/24 eight-attribute pairs")
    shifts = []
    for case in results:
        for index, row in enumerate(case["runs"]):
            other = case["runs"][(index + 2) % 4]
            field = row["decisive"]
            matching, alternate = row["rules"]["field_mass"], other["rules"]["field_mass"]
            shifts.append(matching[field] / sum(matching.values()) - alternate[field] / sum(alternate.values()))
    return {"model": matcher.info, "case_count": len(results), "cases": results,
            "priority_share_delta_pp": 100 * mean(shifts),
            "priority_share_raised": sum(shift > 0 for shift in shifts),
            "summary": {name: summarize(results, name) for name in TREATMENTS},
            "by_scenario": {scenario: {name: summarize([case for case in results if case["scenario"] == scenario], name)
                                       for name in TREATMENTS} for scenario in SCENARIOS}}


def display_case(metrics):
    profiles = [(case, profile) for case in metrics["cases"] for profile in range(2)]

    def priority(item):
        case, profile = item
        rows = [row for row in case["runs"] if row["profile"] == profile]
        gains = sum(row["checklist"]["correct"] and not row["rules"]["correct"] for row in rows)
        return (all(row["checklist"]["correct"] for row in rows), gains)

    return max(profiles, key=priority)


def percent_text(value):
    return f"{value:.1%}" if value >= 0.001 else "under 0.1%"


def render_report(metrics):
    rows = metrics["summary"]
    lines = [
        "# Recommendation with eight attributes per listing",
        "",
        f"Evaluated {metrics['case_count']} synthetic pairs using {metrics['model']['model']}. "
        "Each pair has two policies with opposite reference winners. Both candidate orders are scored. "
        "[Protocol](../COMPOUND_PROTOCOL.md)",
        "",
        "The table compares three readouts. The generated label is the first A or B in a greedy response. "
        "The label probability adds ` A` to `**` followed by `A`, and the same for B, because the model usually "
        "opens its answer in bold. The order-balanced choice averages a listing's margin over the two candidate "
        "orders, which cancels a fixed preference for the first slot and leaves one decision per policy.",
        "",
        "| Prompt | Readout | Correct decisions | A choices | Mandatory violations | Correct with the mandatory filter |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in TREATMENTS:
        row = rows[name]
        total, half = row["decisions"], row["balanced_decisions"]
        lines.extend([
            f"| {name.title()} | Generated label | {row['correct']}/{total} | {row['generated_a']}/{total} | "
            f"{row['violations']}/{total} | {row['gated_correct']}/{total} |",
            f"| {name.title()} | Label probability | {row['label_correct']}/{total} | {row['label_a']}/{total} | "
            f"{row['label_violations']}/{total} | {row['label_gated_correct']}/{total} |",
            f"| {name.title()} | Order-balanced | {row['balanced_correct']}/{half} | | "
            f"{row['balanced_violations']}/{half} | {row['balanced_gated_correct']}/{half} |",
        ])
    unparsed = sum(rows[name]["unparsed"] for name in TREATMENTS)
    lines.extend([
        "",
        f"The reference winner is A in half of the decisions. Probability on ` A` and ` B` after the answer prefix "
        f"averaged {percent_text(rows['rules']['plain_label_mass'])} with the rules prompt. Counting the bold form raised it "
        f"to {rows['rules']['label_mass']:.1%}. "
        + ("Every generated response opened with a label." if not unparsed
           else f"{unparsed} generated responses had no label to parse."),
        "",
        f"The two policies in each pair have opposite reference winners. The order-balanced choice picked the same "
        f"listing under both policies in {rows['rules']['balanced_same_listing']}/{metrics['case_count']} pairs with "
        f"the rules and {rows['checklist']['balanced_same_listing']}/{metrics['case_count']} with the checklist.",
        "",
        "| Challenge | Rules, generated | Rules, order-balanced | Checklist, generated | Checklist, order-balanced |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for scenario, values in metrics["by_scenario"].items():
        a, b = (values[name] for name in TREATMENTS)
        lines.append(f"| {scenario.capitalize()} | {a['correct']}/{a['decisions']} | "
                     f"{a['balanced_correct']}/{a['balanced_decisions']} | {b['correct']}/{b['decisions']} | "
                     f"{b['balanced_correct']}/{b['balanced_decisions']} |")
    mass = 100 * (rows["checklist"]["mean_decisive_mass"] - rows["rules"]["mean_decisive_mass"])
    share = 100 * (rows["checklist"]["mean_decisive_share"] - rows["rules"]["mean_decisive_share"])
    case, profile = display_case(metrics)
    lines.extend([
        "",
        f"The mean attention change on the decisive field's two title values was **{mass:+.3f} pp** of "
        f"all prompt attention and **{share:+.2f} pp** within the sixteen candidate values.",
        "",
        f"Changing which constraints or preferences applied raised the decisive field's attention share "
        f"in **{metrics['priority_share_raised']}/{rows['rules']['decisions']}** rules-only comparisons. "
        f"The mean change was **{metrics['priority_share_delta_pp']:+.2f} pp** among the sixteen values.",
        "",
        f"The deterministic filter overrode **{rows['rules']['gated_overrides']}** generated choices. "
        f"The resulting pipeline made **{rows['rules']['gated_correct']}/{rows['rules']['decisions']}** correct "
        "decisions with zero mandatory violations. When two candidates passed all mandatory checks, "
        "the filter left the model's choice in place. "
        f"Applied to the order-balanced choice, the same filter made "
        f"**{rows['rules']['balanced_gated_correct']}/{rows['rules']['balanced_decisions']}** correct decisions.",
        "",
        "The explorer opens the travel laptop case. Switching the mandatory limit from weight to battery "
        "capacity changes which listing survives the filter. The score cards show the generated and filtered choices.",
        "",
        f"The checklist comparison preset uses **{case['name']}**. Its deciding field is "
        f"**{case['runs'][2 * profile]['decisive']}**.",
        "",
        "| Order | Reference | Rules | Checklist |",
        "| --- | --- | --- | --- |",
    ])
    for row in case["runs"][2 * profile:2 * profile + 2]:
        order = " → ".join(LISTINGS[index] for index in row["order"])
        lines.append(f"| {order} | {row['target']} | {row['rules']['generated_choice']} | {row['checklist']['generated_choice']} |")
    failure = next((row for case in metrics["cases"] for row in case["runs"] if row["checklist"]["violated_mandatory"]), None)
    if failure:
        lines.extend(["", f"The checklist still admitted a mandatory violation. One run selected "
                      f"{failure['checklist']['generated_choice']} when {failure['target']} was the only eligible "
                      f"listing. The deciding field was {failure['decisive']}."])
    lines.extend(["", "[Full decision and attention data](compound.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=STEERING_MODEL_ID)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "hf" / "hub")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    matcher = Matcher(args.model, args.device, args.local_only, args.cache_dir)
    metrics = run(matcher)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "compound.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "COMPOUND.md").write_text(render_report(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
