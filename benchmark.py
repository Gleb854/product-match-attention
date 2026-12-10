"""Reproduce the WANDS pilot with a frozen checkpoint and paired prompts."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

from attention_lab import ATTRIBUTES, BASELINE, MODEL_ID, TASK, Matcher, attention_mass


ROOT = Path(__file__).resolve().parent
WANDS_REVISION = "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5"
WANDS_FILES = {
    "product.csv": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
    "query.csv": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "label.csv": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
}
LABELS = ("Exact", "Partial", "Irrelevant")
QUERY_COUNT = 24
SEED = 73
MIN_MRR_GAIN = 0.03


def checked_inputs(directory, download=False):
    for name, checksum in WANDS_FILES.items():
        path = directory / name
        if not path.exists() and download:
            directory.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/wayfair/WANDS/{WANDS_REVISION}/dataset/{name}"
            with NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                urlretrieve(url, temporary)
                verify(temporary, checksum)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Pass --download or point --data to your WANDS files.")
        verify(path, checksum)


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}. Use the pinned WANDS files.")


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def sample_pairs(directory):
    queries = {int(row["query_id"]): row["query"] for row in read_table(directory / "query.csv")}
    titles = {int(row["product_id"]): row["product_name"]
              for row in read_table(directory / "product.csv") if row["product_name"].strip()}
    judgments = defaultdict(lambda: defaultdict(set))
    for row in read_table(directory / "label.csv"):
        product = int(row["product_id"])
        if product in titles:
            judgments[int(row["query_id"])][row["label"]].add(product)
    eligible = sorted(query for query, by_label in judgments.items() if all(by_label[label] for label in LABELS))
    rng = random.Random(SEED)
    for query_id in sorted(rng.sample(eligible, QUERY_COUNT)):
        text = queries[query_id]
        terms = words(text)
        by_label = judgments[query_id]
        exact = rng.choice(sorted(by_label["Exact"]))
        partial = rng.choice(sorted(by_label["Partial"]))
        irrelevant = min(by_label["Irrelevant"], key=lambda product: (-len(terms & words(titles[product])), product))
        for label, product in zip(LABELS, (exact, partial, irrelevant), strict=True):
            yield {"query_id": query_id, "query": text, "product_id": product,
                   "title": titles[product], "label": label}


def reciprocal_rank(margins, exact):
    ahead = sum(margin > exact for margin in margins)
    tied = sum(margin == exact for margin in margins)
    return mean(1 / rank for rank in range(ahead + 1, ahead + tied + 1))


def summarize(rows, variant):
    by_query = defaultdict(list)
    positives = dict.fromkeys(LABELS, 0)
    for row in rows:
        by_query[row["query_id"]].append(row)
        positives[row["label"]] += row[variant]["margin"] > 0
    rr = {}
    for query, group in by_query.items():
        scores = {row["label"]: row[variant]["margin"] for row in group}
        rr[query] = reciprocal_rank(scores.values(), scores["Exact"])
    return {
        "mrr": mean(rr.values()), "rr_by_query": rr, "exact_missed": len(rr) - positives["Exact"],
        "false_exact": positives["Partial"] + positives["Irrelevant"], "positive_counts": positives,
        "mean_attention_pct": {
            part: 100 * mean(row[variant]["attention"][part] for row in rows)
            for part in ("query", "title", "instruction")
        },
    }


def run(matcher, directory, progress=print):
    rows = []
    for row in sample_pairs(directory):
        for variant, instruction in (("baseline", BASELINE), ("attributes", ATTRIBUTES)):
            trace = matcher.trace(row["query"], row["title"], instruction)
            row[variant] = {**trace.scores, "attention": attention_mass(trace)}
        if row["label"] == "Irrelevant":
            progress(f"Scored {len(rows) // 3 + 1}/{QUERY_COUNT} queries")
        rows.append(row)
    baseline = summarize(rows, "baseline")
    attributes = summarize(rows, "attributes")
    gain = attributes["mrr"] - baseline["mrr"]
    keep = gain >= MIN_MRR_GAIN and attributes["false_exact"] <= baseline["false_exact"]
    return {
        **matcher.info, "wands_revision": WANDS_REVISION, "query_count": QUERY_COUNT,
        "pair_count": len(rows), "seed": SEED, "task": TASK, "added_instruction": ATTRIBUTES,
        "baseline": baseline, "attributes": attributes, "mrr_gain": gain, "min_mrr_gain": MIN_MRR_GAIN,
        "decision": "attributes" if keep else "baseline", "pairs": rows,
    }


def report_example(metrics):
    rows = metrics["pairs"]
    candidates = [row for row in rows if row["label"] != "Exact"]
    regressions = [row for row in candidates if row["baseline"]["choice"] == "B" and row["attributes"]["choice"] == "A"]
    remaining = [row for row in candidates if row["attributes"]["choice"] == "A"]
    return max(regressions or remaining or rows, key=lambda row: row["attributes"]["margin"])


def render_report(metrics):
    a, b = metrics["baseline"], metrics["attributes"]
    count = metrics["query_count"]
    example = report_example(metrics)
    first, second = example["baseline"], example["attributes"]
    summary = [
        "# WANDS pilot results",
        "",
        f"**Recommended preset** · {metrics['decision']}. The attribute instruction changed MRR by "
        f"{metrics['mrr_gain']:+.3f} against the predeclared +{metrics['min_mrr_gain']:.2f} requirement. "
        f"False Exact predictions changed from {a['false_exact']} to {b['false_exact']} of {2 * count} non-Exact pairs.",
        "",
        f"Measured on {metrics['pair_count']} pairs across {count} queries using {metrics['model']} "
        f"with {metrics['dtype']} on {metrics['device']}. [Evaluation protocol](../PROTOCOL.md)",
        "",
        "| Prompt | MRR | Exact missed | Partial scored Exact | Irrelevant scored Exact |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, results in (("Baseline", a), ("With attributes", b)):
        hits = results["positive_counts"]
        summary.append(f"| {name} | {results['mrr']:.3f} | {results['exact_missed']}/{count} | "
                       f"{hits['Partial']}/{count} | {hits['Irrelevant']}/{count} |")
    summary.extend([
        "",
        "## Attention at the verdict position",
        "",
        "| Prompt section | Baseline mass | With attributes | Change |",
        "| --- | ---: | ---: | ---: |",
    ])
    for part in ("query", "title", "instruction"):
        before, after = a["mean_attention_pct"][part], b["mean_attention_pct"][part]
        summary.append(f"| {part.capitalize()} | {before:.2f}% | {after:.2f}% | {after - before:+.2f} pp |")
    summary.extend([
        "",
        "Each row averages the section's attention mass over heads, layers and the same query-title pairs. "
        "The extra instruction competes for attention with all existing prompt positions.",
        "",
        "## Example to inspect",
        "",
        f"WANDS query {example['query_id']} is “{example['query']}” and product {example['product_id']} is "
        f"“{example['title']}”. WANDS labels it **{example['label']}**. The baseline chose {first['choice']} "
        f"({first['margin']:+.2f} logit margin). The attribute prompt chose {second['choice']} "
        f"({second['margin']:+.2f}). Title attention moved from {first['attention']['title']:.2%} "
        f"to {second['attention']['title']:.2%}.",
        "",
        "The benchmark gives the model the title alone. A follow-up should compare these decisions against "
        "the same candidates with structured catalog attributes exposed. That would test whether the instruction "
        "can use explicit product evidence when it is available.",
        "",
        "[Per-pair scores and run metadata](metrics.json)",
        "",
    ])
    return "\n".join(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "wands")
    parser.add_argument("--download", action="store_true", help="Download and check the pinned WANDS inputs.")
    parser.add_argument("--model", default=MODEL_ID, help="HF model ID or local Transformers checkpoint.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "hf" / "hub")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    checked_inputs(args.data, args.download)
    matcher = Matcher(args.model, args.device, args.local_only, args.cache_dir)
    if matcher.device == "cuda":
        matcher.torch.cuda.reset_peak_memory_stats()
    metrics = run(matcher, args.data)
    if matcher.device == "cuda":
        metrics["peak_allocated_mib"] = round(matcher.torch.cuda.max_memory_allocated() / 2**20, 1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "REPORT.md").write_text(render_report(metrics), encoding="utf-8")
    print(f"Recommended preset: {metrics['decision']}, MRR change {metrics['mrr_gain']:+.3f}")


if __name__ == "__main__":
    main()
