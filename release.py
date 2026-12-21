"""Rebuild the benchmark outputs and the standalone Kaggle notebook."""

import ast
import json
from pathlib import Path
import sys
from textwrap import indent

import benchmark


ROOT = Path(__file__).resolve().parent


def cell(kind, source):
    body = {"cell_type": kind, "metadata": {}, "source": source.strip().splitlines(keepends=True)}
    if kind == "code":
        body.update(execution_count=None, outputs=[])
    return body


def build_notebook():
    lab_source = (ROOT / "attention_lab.py").read_text(encoding="utf-8")
    bench_source = (ROOT / "benchmark.py").read_text(encoding="utf-8").split("\ndef main():", 1)[0]
    bench_source = bench_source.replace(
        "from attention_lab import ATTRIBUTES, BASELINE, MODEL_ID, TASK, Matcher, attention_mass", ""
    ).replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")
    steer_source = (ROOT / "steering.py").read_text(encoding="utf-8").split("\ndef main():", 1)[0]
    steer_source = steer_source.replace(
        "from attention_lab import MODEL_ID, STEERING_MODEL_ID, Matcher, mean_decision_attention", ""
    ).replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")
    compound_source = (ROOT / "compound.py").read_text(encoding="utf-8").split("\ndef main():", 1)[0]
    compound_source = compound_source.replace(
        "from attention_lab import STEERING_MODEL_ID, Matcher, mean_decision_attention", ""
    ).replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")
    compound_cell = (
        "def load_compound_experiment():\n"
        + indent(compound_source.rstrip(), "    ")
        + "\n    return run, render_report, display_case, cases, evidence_spans, COMPOUND_TASK\n\n"
        + "(run_compound, compound_report, compound_example, compound_cases,\n"
        + " compound_spans, COMPOUND_TASK) = load_compound_experiment()"
    )
    ranking_source = (ROOT / "ranking.py").read_text(encoding="utf-8").split("\ndef main():", 1)[0]
    ranking_source = ranking_source.replace(
        "from attention_lab import STEERING_MODEL_ID, Matcher, Trace, encode_prompt, mean_decision_attention, render_segments", ""
    ).replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")
    ranking_cell = (
        "def load_ranking_experiment():\n"
        + indent(ranking_source.rstrip(), "    ")
        + "\n    return run, render_report, default_example, compare\n\n"
        + "run_ranking, ranking_report, ranking_example, compare_catalog = load_ranking_experiment()"
    )
    cells = [
        cell("markdown", """
# Product Match Attention Lab

Reproduce the WANDS exact-match pilot, two controlled product-matching experiments and
the listwise benchmark with 50 laptops. Compare attention alongside model choices and rankings.
Enable Internet for the pinned dataset and weights and select a GPU accelerator.

[GitHub project](https://github.com/Gleb854/product-match-attention) · [Earlier experiment reports](https://github.com/Gleb854/product-match-attention/tree/main/results)
"""),
        cell("code", """
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

try:
    installed = importlib.metadata.version("transformers")
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != "4.57.6":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers==4.57.6"])

data_dir = Path(os.environ.get("ATTENTION_LAB_WANDS", "data/wands"))
cache_dir = Path(os.environ.get("ATTENTION_LAB_CACHE", ".cache/hf/hub"))
local_only = os.environ.get("ATTENTION_LAB_OFFLINE", "0") == "1"
"""),
        cell("markdown", """
## Evaluation

Sample 24 WANDS queries with seed 73. Score one Exact, Partial and high-overlap Irrelevant
title per query for each prompt. Rank the three titles by the A − B logit margin. The
attribute instruction needs at least +0.03 MRR and a false-Exact count no greater than the baseline.
The decision-position attention follows the same answer prefix in both variants.
"""),
        cell("code", lab_source),
        cell("code", bench_source + "\n\nrun_wands = run\nrender_wands_report = render_report"),
        cell("code", """
from IPython.display import HTML, Markdown, display

checked_inputs(data_dir, download=not local_only)
matcher = Matcher(device="auto", local_only=local_only, cache_dir=cache_dir)
metrics = run_wands(matcher, data_dir)
Path("attention_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
display(Markdown(render_wands_report(metrics).split("[Per-pair scores")[0].replace(
    "[Evaluation protocol](../PROTOCOL.md)", "")))
"""),
        cell("markdown", """
## Inspect the decision position

Change the example, layer, head or text grouping and rerun the comparison cell. The two
attention views share a scale. Difference colors apply to aligned words or tokens.
"""),
        cell("code", """
from html import escape

case = report_example(metrics)
layer = -1  # -1 selects the last available attention layer
head = None  # None averages the heads
granularity = "word"
baseline = matcher.trace(case["query"], case["title"], BASELINE)
with_attributes = matcher.trace(case["query"], case["title"], ATTRIBUTES)
selected_layer = list(baseline.weights)[layer] if layer == -1 else layer
view = attention_view(baseline, with_attributes, selected_layer, head, granularity=granularity)
rows = {key: [item for item in view[key] if item["section"] in ("query", "title")]
        for key in ("before", "after", "delta")}
raw_max = max(item["weight"] for item in rows["before"] + rows["after"])

def render_row(name, items, scale, difference=False):
    chips = []
    for item in items:
        value = item["weight"]
        color = "40,99,170" if difference and value >= 0 else "167,84,33" if difference else "0,127,119"
        alpha = abs(value) / scale if scale else 0
        weight = f"{100 * value:+.2f} pp" if difference else f"{100 * value:.2f}%"
        ink = "#fff" if alpha >= 0.75 else "#102f38"
        chips.append(f'<span title="{escape(weight)}" style="display:inline-block;margin:2px;'
                     f'padding:4px;border-radius:4px;color:{ink};background:rgba({color},{alpha})">'
                     f'{escape(item["text"])}</span>')
    return "<h4>" + name + "</h4>" + " ".join(chips)

delta_max = max((abs(item["weight"]) for item in rows["delta"]), default=0)
display(HTML(
    f"<p>Layer {selected_layer}. WANDS judgment <b>{escape(case['label'])}</b>.</p>"
    + render_row("Baseline", rows["before"], raw_max)
    + render_row("With attributes", rows["after"], raw_max)
    + render_row("After − before", rows["delta"], delta_max, difference=True)
))
"""),
        cell("markdown", """
## Test one-word priority edits in both candidate orders

Each synthetic query names two desirable attributes. Each candidate matches one of them.
The first condition changes one priority word. The explicit-value control repeats the required
value from the query. A choice is the more probable answer label, counting both ` A` and a bold
`**A`. The order-balanced choice averages a listing's margin over both candidate orders.
The per-case outputs also keep the first generated label.
"""),
        cell("code", steer_source),
        cell("code", """
import gc

def steering_suite(current_model):
    results = run(current_model)
    results["explicit"] = run(current_model, explicit=True)
    return results

priority_results = [steering_suite(matcher)]
torch = matcher.torch
del matcher
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

matcher = Matcher(STEERING_MODEL_ID, device="auto", local_only=local_only, cache_dir=cache_dir)
priority_results.append(steering_suite(matcher))
Path("steering_metrics.json").write_text(json.dumps(priority_results, ensure_ascii=False, indent=2), encoding="utf-8")
display(Markdown(render_report(priority_results).replace("[Protocol](../STEERING_PROTOCOL.md)", "").split(
    "[WANDS pilot]")[0]))
"""),
        cell("code", """
example = display_case(priority_results[-1])
left, right = [
    matcher.trace(example["query"], example["titles"][0], instruction, alternative=example["titles"][1])
    for instruction in example["instructions"]
]
focus_view = attention_view(left, right, None, granularity="word")
evidence = {
    side: set(index for span in evidence_spans(trace, example["values"]) for index in span)
    for side, trace in (("before", left), ("after", right))
}
highlight = {
    side: [unit for unit in focus_view[side] if evidence[side].intersection(unit["indices"])]
    for side in ("before", "after")
}
highlight["delta"] = [unit for unit in focus_view["delta"]
                      if evidence["before"].intersection(focus_view["before"][unit["before_index"]]["indices"])]
focus_max = max(unit["weight"] for unit in highlight["before"] + highlight["after"])
focus_delta = max((abs(unit["weight"]) for unit in highlight["delta"]), default=0.0)
choices = matcher.generate_choices([left, right])
display(HTML(
    f"<p><b>{escape(example['query'])}</b> · Generated {choices[0]['generated_choice']} → "
    f"{choices[1]['generated_choice']} · Expected A → B</p>"
    + render_row("Before", highlight["before"], focus_max)
    + render_row("After", highlight["after"], focus_max)
    + render_row("After − before", highlight["delta"], focus_delta, difference=True)
))
"""),
        cell("markdown", """
## Eight-attribute challenge

The reference policy rejects listings that fail a mandatory check. For equally eligible
listings, it resolves the first difference in an ordered list of optional checks.
Compare how the model handles the rules and a verified checklist, then apply the mandatory
filter to the rules-only choices. The report scores the generated label, the label probability
and an order-balanced choice.
"""),
        cell("code", compound_cell),
        cell("code", """
compound_metrics = run_compound(matcher)
Path("compound_metrics.json").write_text(json.dumps(compound_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
display(Markdown(compound_report(compound_metrics).replace("[Protocol](../COMPOUND_PROTOCOL.md)", "").split(
    "[Full decision")[0]))
"""),
        cell("code", """
example, profile_index = compound_example(compound_metrics)
challenge = next(case for case in compound_cases() if case.name == example["name"])
profile = challenge.profiles[profile_index]
winner, decisive, qualifying = challenge.expected(profile)
compound_traces = [
    matcher.trace(challenge.query, challenge.titles[0], challenge.instruction(profile, checklist),
                  alternative=challenge.titles[1], task=COMPOUND_TASK)
    for checklist in (False, True)
]
compound_view = attention_view(*compound_traces, None, granularity="word")
indices = {side: set(compound_spans(trace, challenge, (0, 1))[decisive])
           for side, trace in zip(("before", "after"), compound_traces, strict=True)}
selected = {side: [unit for unit in compound_view[side] if indices[side].intersection(unit["indices"])]
            for side in ("before", "after")}
selected["delta"] = [unit for unit in compound_view["delta"]
                     if indices["before"].intersection(compound_view["before"][unit["before_index"]]["indices"])]
raw_scale = max(unit["weight"] for unit in selected["before"] + selected["after"])
delta_scale = max((abs(unit["weight"]) for unit in selected["delta"]), default=0.0)
display(HTML(
    f"<p><b>{escape(challenge.name)}</b> · Deciding attribute {escape(challenge.fields[decisive].name)}"
    f" · Reference candidate {'AB'[winner]}</p>"
    + render_row("Rules", selected["before"], raw_scale)
    + render_row("Verified checklist", selected["after"], raw_scale)
    + render_row("After − before", selected["delta"], delta_scale, difference=True)
))
"""),
        cell("markdown", """
## Rank 50 laptops in one prompt

The same candidates appear in both prompts. The second instruction prioritizes higher RAM
capacity and screen resolution. Repeat the comparisons over five orders and compare
the next-token ranking and attention at the verdict position.
"""),
        cell("code", ranking_cell),
        cell("code", """
import json
from html import escape
from IPython.display import HTML, Markdown, display

ranking_metrics = run_ranking(matcher)
Path("ranking_metrics.json").write_text(json.dumps(ranking_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
display(Markdown(ranking_report(ranking_metrics).replace("[Evaluation protocol](../RANKING_PROTOCOL.md)", "").split(
    "[Per-order rankings")[0]))
"""),
        cell("code", """
catalog_case = ranking_example()
codes, left, right = compare_catalog(matcher, catalog_case["query"], catalog_case["candidates"],
                                    catalog_case["before"], catalog_case["after"])
first_order = ranking_metrics["orders"][0]["ranks"]
highlight_index = first_order[0]["index"]
catalog_view = attention_view(left, right, None, granularity="word")
section = f"candidate-{highlight_index}"
catalog_rows = {side: [unit for unit in catalog_view[side] if unit["section"] == section]
                for side in ("before", "after", "delta")}
catalog_max = max(unit["weight"] for unit in catalog_rows["before"] + catalog_rows["after"])
catalog_delta = max((abs(unit["weight"]) for unit in catalog_rows["delta"]), default=0.0)
display(HTML(
    f"<p>Candidate <b>{escape(codes[highlight_index])}</b> · Before rank {first_order[0]['before_rank']}"
    f" · After rank {first_order[0]['after_rank']}</p>"
    + render_row("Before", catalog_rows["before"], catalog_max)
    + render_row("After", catalog_rows["after"], catalog_max)
    + render_row("After − before", catalog_rows["delta"], catalog_delta, difference=True)
))
"""),
    ]
    return write_notebook("product_match_attention.ipynb", cells)


def notebook_source(name, embedded_modules):
    source = (ROOT / name).read_text(encoding="utf-8").split("\ndef main():", 1)[0]
    removed_lines = {
        line for node in ast.parse(source).body
        if isinstance(node, ast.ImportFrom) and node.module in embedded_modules
        for line in range(node.lineno, node.end_lineno + 1)
    }
    return "\n".join(line for number, line in enumerate(source.splitlines(), 1) if number not in removed_lines
                     ).replace("ROOT = Path(__file__).resolve().parent", "ROOT = Path.cwd()")


def build_matching_notebook():
    cells = [
        cell("markdown", """
# Product-to-product matching with reference attention

Rank 50 laptop cards against a reference card with the pinned Qwen3-1.7B checkpoint.
Compare the answer logits for the candidate IDs with a ranking by the attention that the
reference card's values give each candidate. Enable a GPU accelerator and Internet on
the first run for the weights.

[GitHub project](https://github.com/Gleb854/product-match-attention) · [Benchmark report](https://github.com/Gleb854/product-match-attention/blob/main/results/PRODUCT_MATCHING.md)
"""),
        cell("code", """
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from IPython.display import HTML, Markdown, display

try:
    installed = importlib.metadata.version("transformers")
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != "4.57.6":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers==4.57.6"])

cache_dir = Path(os.environ.get("ATTENTION_LAB_CACHE", ".cache/hf/hub"))
local_only = os.environ.get("ATTENTION_LAB_OFFLINE", "0") == "1"
"""),
        cell("code", (ROOT / "attention_lab.py").read_text(encoding="utf-8")),
        cell("code", notebook_source("ranking.py", {"attention_lab"})),
        cell("code", notebook_source("product_matching.py", {"attention_lab", "ranking"})),
        cell("markdown", """
## Measure matching quality

Three development references fixed the settings. The 22 held-out references cover the
other RAM and display combinations in the catalog. Each reference is run in five
candidate orders under both instructions. nDCG@10 gives RAM and display distance
equal weight. The full run takes a few minutes on a single GPU.
"""),
        cell("code", """
matcher = Matcher(STEERING_MODEL_ID, device="auto", local_only=local_only, cache_dir=cache_dir)
metrics = run(matcher)
Path("product_matching_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
display(Markdown(render_report(metrics).replace("[Protocol](../MATCHING_PROTOCOL.md)", "").split(
    "[All runs")[0]))
"""),
        cell("markdown", """
## Inspect one candidate alongside the reference

The rows below show where the reference's RAM and display values send their attention
on one candidate card. These are the rows behind the attention ranking. Change the layer
or head to inspect one distribution. The two views share their color scale. The difference
uses aligned words.
"""),
        cell("code", """
from html import escape

from dataclasses import replace

example = examples()[0]
layer = None
head = None
codes, before, after = compare(matcher, example["query"], example["candidates"],
                               example["before"], example["after"], reference=True)
rows = metrics["example"]["ranks"]["attention_focus"]
query_specs = parse_specs(example["query"])
candidate = min((row for row in rows if target_distance(parse_specs(row["title"]), query_specs) == (0, 0)),
                key=lambda row: row["after_rank"])

def from_fields(trace, fields=FOCUS_FIELDS):
    weights = {layer: sum(trace.sources[field][layer] for field in fields) / len(fields) for layer in trace.weights}
    return replace(trace, weights=weights)

view = attention_view(from_fields(before), from_fields(after), layer, head, granularity="word")
sections = {f"candidate-{candidate['index']}": "Candidate " + candidate["code"]}
units = {side: [unit for unit in view[side] if unit["section"] in sections]
         for side in ("before", "after", "delta")}
raw_scale = max(unit["weight"] for unit in units["before"] + units["after"])
delta_scale = max(abs(unit["weight"]) for unit in units["delta"])

def chips(side, scale):
    blocks = []
    for section, label in sections.items():
        items = []
        for unit in units[side]:
            if unit["section"] != section:
                continue
            weight = unit["weight"]
            opacity = abs(weight) / scale if scale else 0
            rgb = ("40,99,170" if weight >= 0 else "167,84,33") if side == "delta" else "0,127,119"
            ink = "#fff" if opacity > .74 else "#132d35"
            value = f"{100 * weight:+.3f} pp" if side == "delta" else f"{100 * weight:.3f}%"
            items.append(f'<span title="{value}" style="display:inline-block;margin:2px;padding:4px;'
                         f'border-radius:4px;color:{ink};background:rgba({rgb},{opacity})">'
                         f'{escape(unit["text"])}</span>')
        blocks.append("<p><strong>" + label + "</strong> " + " ".join(items) + "</p>")
    return "".join(blocks)

display(HTML(
    f"<p>Candidate <b>{escape(candidate['code'])}</b> · Rank {candidate['before_rank']} → {candidate['after_rank']}</p>"
    + "<h4>Before</h4>" + chips("before", raw_scale)
    + "<h4>After</h4>" + chips("after", raw_scale)
    + "<h4>Difference</h4>" + chips("delta", delta_scale)
))
"""),
    ]
    return write_notebook("product_to_product.ipynb", cells)


def write_notebook(filename, cells):
    for index, item in enumerate(cells):
        item["id"] = f"attention-lab-{index}"
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destination = ROOT / "notebooks" / filename
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    if sys.argv[1:] == ["--matching-notebook-only"]:
        print(build_matching_notebook())
    else:
        if sys.argv[1:] != ["--notebook-only"]:
            benchmark.main()
        print(build_notebook())
