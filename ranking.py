"""Listwise ranking and verdict attention for a pool of catalog candidates."""

import argparse
import json
import random
import re
from functools import partial
from itertools import product
from math import log2
from pathlib import Path
from statistics import mean
from string import ascii_uppercase
from time import perf_counter

from attention_lab import STEERING_MODEL_ID, Matcher, Trace, encode_prompt, mean_decision_attention, render_segments


ROOT = Path(__file__).resolve().parent
MIN_CANDIDATES = 3
MAX_CANDIDATES = 100
RANKING_TOKENS = 4096
RANKING_TASK = "Compare the catalog candidates with the shopping request and recommendation instruction. Reply with the best candidate's two-letter ID."
REFERENCE_TASK = (
    "Compare the catalog candidates with the reference product and matching instruction. "
    "The reference product follows the candidate list. Reply with the best candidate's two-letter ID."
)
# Candidates are labelled [AA], [AB], ... so the answer starts with "[" and the ID follows without a space.
ANSWER_PREFIX = "Best candidate: ["
NULL_VALUE = "N/A"
QUERY = "Recommend a laptop for everyday work and study."
BASE_INSTRUCTION = "Recommend the best overall laptop for the shopper. Balance the listed specifications."
FOCUS_INSTRUCTION = "Give the most weight to higher RAM capacity and higher screen resolution when recommending a laptop."
RAM_LEVELS = (8, 16, 24, 32, 64)
DISPLAY_LEVELS = ((1920, 1080), (1920, 1200), (2560, 1440), (2560, 1600), (3840, 2160))
ORDERS = 5
TOP_K = 10
SEED = 139
FIELD_PATTERN = re.compile(r"(?:^|\|)\s*([^|=:\n]+?)\s*[:=]\s*([^|\n]+)")


def laptop_catalog():
    rng = random.Random(SEED)
    serials = rng.sample(range(100, 999), 50)
    laptops = []
    for serial, (ram_level, screen_level, _) in zip(
        serials, product(range(len(RAM_LEVELS)), range(len(DISPLAY_LEVELS)), range(2)), strict=True
    ):
        ram = RAM_LEVELS[ram_level]
        width, height = DISPLAY_LEVELS[screen_level]
        storage = rng.choice((512, 1024))
        weight = rng.randrange(125, 151)
        battery = rng.choice((52, 56, 60, 64))
        name = f"Arden 14 {serial}"
        title = f"{name} | RAM={ram}GB | Display={width}x{height} | SSD={storage}GB | Weight={weight / 100:.2f}kg | Battery={battery}Wh"
        laptops.append({"title": title, "name": name, "ram_gb": ram, "resolution": f"{width}×{height}",
                        "screen_mp": width * height / 1_000_000, "gain": ram_level + screen_level})
    return laptops


def sample_orders(laptops):
    rng = random.Random(SEED + 1)
    for _ in range(ORDERS):
        order = laptops.copy()
        rng.shuffle(order)
        yield order


def default_example():
    return {"name": "50 laptops · favor RAM and resolution", "mode": "ranking", "query": QUERY,
            "candidates": [item["title"] for item in next(sample_orders(laptop_catalog()))],
            "before": BASE_INSTRUCTION, "after": FOCUS_INSTRUCTION}


def candidate_ids(tokenizer, count):
    codes = []
    for first, second in product(ascii_uppercase, repeat=2):
        code = first + second
        if len(tokenizer.encode(code, add_special_tokens=False)) == 1:
            codes.append(code)
        if len(codes) == count:
            return codes
    raise ValueError("This tokenizer lacks enough single-token candidate IDs.")


def candidate_section(index):
    return f"candidate-{index}"


def ranking_prompt(tokenizer, query, candidates, codes, instruction, *, reference=False):
    fields = [("task", REFERENCE_TASK if reference else RANKING_TASK), ("chat", "\n\nInstruction: "),
              ("instruction", instruction)]
    if reference:
        # The reference comes last so that its tokens can attend to every candidate.
        fields.append(("chat", "\nCandidates:"))
    else:
        fields.extend([("chat", "\nRequest: "), ("query", query)])
    for index, (code, candidate) in enumerate(zip(codes, candidates, strict=True)):
        fields.extend([("chat", f"\n[{code}] "), (candidate_section(index), candidate)])
    if reference:
        fields.extend([("chat", "\nReference product: "), ("query", query)])
    return render_segments(tokenizer, fields, ANSWER_PREFIX)


def null_card(card):
    """Replace each labelled value with N/A and keep the field names and separators."""
    def blank(match):
        value = match[2]
        return match[0][:match.start(2) - match.start()] + NULL_VALUE + value[len(value.rstrip()):]

    blanked = FIELD_PATTERN.sub(blank, card)
    return blanked if blanked != card else NULL_VALUE


def reference_rows(trace, query):
    """Token rows of the reference card that drive the attention score, grouped by field."""
    rows = specification_spans(trace, {"query": query})
    if rows:
        return rows
    return {"reference": [index for index, token in enumerate(trace.tokens) if token.section == "query"]}


def ranking_trace(matcher, query, candidates, codes, instruction, *, reference=False):
    if not MIN_CANDIDATES <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError(f"Enter {MIN_CANDIDATES} to {MAX_CANDIDATES} catalog candidates.")
    text, spans = ranking_prompt(matcher.tokenizer, query, candidates, codes, instruction, reference=reference)
    ids, tokens = encode_prompt(matcher.tokenizer, text, spans, RANKING_TOKENS)
    label_ids = []
    for code in codes:
        continuation = matcher.tokenizer.encode(text + code, add_special_tokens=False)
        if continuation[:-1] != ids:
            raise ValueError("Candidate IDs must each be a single continuation token.")
        label_ids.append(continuation[-1])
    if len(set(label_ids)) != len(label_ids):
        raise ValueError("Candidate IDs must map to distinct answer tokens.")
    rows = reference_rows(Trace(text, tokens, {}, {}, 0, False), query) if reference else {}

    weights = {}
    sources = {}
    handles = []
    torch = matcher.torch

    def save_row(index, module, args, output):
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            matrix = output[1][0]
            weights[index] = matrix[:, -1].to(device="cpu", dtype=torch.float32, copy=True)
            if rows:
                sources[index] = torch.stack([matrix[:, group].float().mean(dim=1) for group in rows.values()]).cpu()

    layers = getattr(matcher.model.base_model, "layers", ())
    started = perf_counter()
    try:
        for index, layer in enumerate(layers):
            attention = getattr(layer, "self_attn", None)
            if attention is not None:
                handles.append(attention.register_forward_hook(partial(save_row, index)))
        if not handles:
            raise ValueError("List comparison needs a decoder checkpoint with eager self-attention layers.")
        inputs = torch.tensor([ids], device=matcher.device)
        with torch.inference_mode():
            result = matcher.model(input_ids=inputs, use_cache=False, output_attentions=False, logits_to_keep=1)
            vocabulary = result.logits[0, -1].float()
            logits = vocabulary[label_ids].cpu().tolist()
            answer_mass = float(vocabulary.softmax(dim=-1)[label_ids].sum())
    finally:
        for handle in handles:
            handle.remove()
    if not weights:
        raise RuntimeError("The checkpoint did not expose eager attention for list comparison.")
    trace = Trace(text, tokens, weights, {"logits": logits, "answer_mass": answer_mass},
                  (perf_counter() - started) * 1000, False)
    if rows:
        trace.sources = {field: {layer: tensor[position] for layer, tensor in sources.items()}
                         for position, field in enumerate(rows)}
        trace.scores["field_attention"] = field_attention(trace, len(candidates))
    return trace


def field_attention(trace, count):
    """Mean attention from each reference field's value tokens to every token of each candidate."""
    import torch

    owner = torch.zeros(len(trace.tokens), count)
    for index, token in enumerate(trace.tokens):
        if token.section.startswith("candidate-"):
            owner[index, int(token.section.removeprefix("candidate-"))] = 1
    return {field: (torch.stack(list(layers.values())).mean(dim=(0, 1)) @ owner).tolist()
            for field, layers in trace.sources.items()}


def reference_trace(matcher, query, candidates, codes, instruction):
    """Score candidates by reference attention, calibrated against the same card with N/A values."""
    trace = ranking_trace(matcher, query, candidates, codes, instruction, reference=True)
    null = ranking_trace(matcher, null_card(query), candidates, codes, instruction, reference=True)
    real, empty = trace.scores["field_attention"], null.scores["field_attention"]
    if real.keys() != empty.keys():
        raise ValueError("The N/A card must keep the reference fields.")
    trace.scores["field_scores"] = {field: [a - b for a, b in zip(real[field], empty[field], strict=True)]
                                    for field in real}
    trace.elapsed_ms += null.elapsed_ms
    return trace


def compare(matcher, query, candidates, before, after, *, reference=False):
    if not MIN_CANDIDATES <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError(f"Enter {MIN_CANDIDATES} to {MAX_CANDIDATES} catalog candidates.")
    codes = candidate_ids(matcher.tokenizer, len(candidates))
    if reference:
        return codes, *(reference_trace(matcher, query, candidates, codes, side) for side in (before, after))
    a = ranking_trace(matcher, query, candidates, codes, before)
    b = ranking_trace(matcher, query, candidates, codes, after)
    return codes, a, b


def attention_scores(trace, fields=None):
    """Average the calibrated field scores over the selected reference fields (all fields by default)."""
    available = trace.scores["field_scores"]
    selected = list(available) if not fields else [field.casefold() for field in fields]
    missing = [field for field in selected if field not in available]
    if missing:
        raise ValueError("The reference card has no field named " + ", ".join(missing) + ".")
    return [mean(values) for values in zip(*(available[field] for field in selected), strict=True)]


def ordered_indices(logits):
    return sorted(range(len(logits)), key=lambda index: (-logits[index], index))


def position_correlation(scores):
    """Spearman correlation between a score and earlier list position."""
    ranks = [0.0] * len(scores)
    for rank, index in enumerate(sorted(range(len(scores)), key=lambda index: scores[index])):
        ranks[index] = rank
    count = len(scores)
    positions = [count - 1 - index for index in range(count)]
    centre = (count - 1) / 2
    numerator = sum((a - centre) * (b - centre) for a, b in zip(ranks, positions))
    return numerator / sum((value - centre) ** 2 for value in positions)


def ranking_rows(codes, candidates, before, after):
    """Compare two candidate score lists, such as logits or attention scores."""
    old_ranks = {index: rank for rank, index in enumerate(ordered_indices(before), 1)}
    new_ranks = {index: rank for rank, index in enumerate(ordered_indices(after), 1)}
    return [
        {"index": index, "code": codes[index], "title": candidates[index], "before_rank": old_ranks[index],
         "after_rank": new_ranks[index], "change": old_ranks[index] - new_ranks[index]}
        for index in sorted(new_ranks, key=new_ranks.get)
    ]


def catalog_spans(trace, candidates):
    """Find the value tokens for labelled fields in pipe-separated candidate text."""
    return specification_spans(trace, {candidate_section(index): candidate for index, candidate in enumerate(candidates)})


def specification_spans(trace, cards):
    """Find labelled specification values in the requested prompt sections."""
    by_section = {}
    for index, token in enumerate(trace.tokens):
        if token.section in cards:
            by_section.setdefault(token.section, []).append((index, token))
    results = {}
    for section, card in cards.items():
        tokens = by_section.get(section)
        if tokens is None:
            continue
        start = trace.text.index(card, tokens[0][1].start)
        for match in FIELD_PATTERN.finditer(card):
            field = match[1].strip().casefold()
            left, right = match.span(2)
            right -= len(match[2]) - len(match[2].rstrip())
            if left == right or not field:
                continue
            selected = {i for i, token in tokens if token.start < start + right and token.end > start + left}
            results.setdefault(field, set()).update(selected)
    return {field: sorted(indices) for field, indices in results.items()}


def ranking_metrics(laptops, trace):
    order = ordered_indices(trace.scores["logits"])[:TOP_K]
    top = [laptops[index] for index in order]
    ideal = sorted((item["gain"] for item in laptops), reverse=True)[:TOP_K]

    def dcg(gains):
        return sum(gain / log2(index + 2) for index, gain in enumerate(gains))

    fields = catalog_spans(trace, [item["title"] for item in laptops])
    weights = mean_decision_attention(trace)
    field_mass = {field: sum(weights[index] for index in indices) for field, indices in fields.items()}
    total = sum(weights[index] for index in {index for values in fields.values() for index in values})
    focus = field_mass["ram"] + field_mass["display"]
    return {
        "ndcg_at_10": dcg(item["gain"] for item in top) / dcg(ideal),
        "mean_top10_ram_gb": mean(item["ram_gb"] for item in top),
        "mean_top10_screen_mp": mean(item["screen_mp"] for item in top),
        "field_mass": field_mass,
        "focus_mass": focus, "focus_share": focus / total,
        "winner": top[0], "top10": [item["name"] for item in top],
        "answer_mass": trace.scores["answer_mass"], "position_rho": position_correlation(trace.scores["logits"]),
        "tokens": len(trace.tokens),
    }


def run(matcher, progress=print):
    rows = []
    for number, laptops in enumerate(sample_orders(laptop_catalog()), 1):
        titles = [item["title"] for item in laptops]
        codes, before, after = compare(matcher, QUERY, titles, BASE_INSTRUCTION, FOCUS_INSTRUCTION)
        rows.append({"order": number, "before": ranking_metrics(laptops, before), "after": ranking_metrics(laptops, after),
                     "ranks": ranking_rows(codes, titles, before.scores["logits"], after.scores["logits"])})
        progress(f"Scored {number}/{ORDERS} candidate orders ({len(titles)} laptops each)")
    fields = ("ndcg_at_10", "mean_top10_ram_gb", "mean_top10_screen_mp", "focus_mass", "focus_share",
              "answer_mass", "position_rho")
    summary = {side: {field: mean(row[side][field] for row in rows) for field in fields} for side in ("before", "after")}
    gain = summary["after"]["ndcg_at_10"] - summary["before"]["ndcg_at_10"]
    improved = sum(row["after"]["ndcg_at_10"] > row["before"]["ndcg_at_10"] for row in rows)
    return {"model": matcher.info, "candidate_count": len(titles), "query": QUERY,
            "before_instruction": BASE_INSTRUCTION, "after_instruction": FOCUS_INSTRUCTION,
            "orders": rows, "summary": summary, "improved_orders": improved, "ndcg_gain": gain,
            "consistent_gain": gain >= 0.02 and improved >= 4}


def render_report(result):
    a, b = result["summary"]["before"], result["summary"]["after"]
    def mean_mass(side, field):
        return mean(row[side]["field_mass"][field] for row in result["orders"])

    lines = [
        "# One prompt, fifty laptops",
        "",
        f"Compared two general instructions on {result['candidate_count']} synthetic laptops in each of "
        f"{len(result['orders'])} candidate permutations with Qwen3-1.7B. [Evaluation protocol](../RANKING_PROTOCOL.md)",
        "",
        f"- Before · {result['before_instruction']}",
        f"- After · {result['after_instruction']}",
        "",
        "| Mean across candidate orders | Before | After |",
        "| --- | ---: | ---: |",
        f"| nDCG@10 | {a['ndcg_at_10']:.3f} | {b['ndcg_at_10']:.3f} |",
        f"| Top-10 RAM | {a['mean_top10_ram_gb']:.1f} GB | {b['mean_top10_ram_gb']:.1f} GB |",
        f"| Top-10 display resolution | {a['mean_top10_screen_mp']:.2f} MP | {b['mean_top10_screen_mp']:.2f} MP |",
        f"| Attention on RAM values | {mean_mass('before', 'ram'):.2%} | {mean_mass('after', 'ram'):.2%} |",
        f"| Attention on display values | {mean_mass('before', 'display'):.2%} | {mean_mass('after', 'display'):.2%} |",
        f"| Attention on RAM and display values | {a['focus_mass']:.2%} | {b['focus_mass']:.2%} |",
        f"| RAM and display share among spec values | {a['focus_share']:.2%} | {b['focus_share']:.2%} |",
        f"| Probability on valid candidate IDs | {a['answer_mass']:.1%} | {b['answer_mass']:.1%} |",
        f"| Rank correlation with list position | {a['position_rho']:+.2f} | {b['position_rho']:+.2f} |",
        "",
        f"nDCG changed by **{result['ndcg_gain']:+.3f}** and increased in "
        f"**{result['improved_orders']}/{len(result['orders'])}** orders. "
        + ("The pilot met its consistency threshold." if result["consistent_gain"]
           else "The pilot fell short of its consistency threshold."),
        "",
        "| Candidate order | Before nDCG@10 | After nDCG@10 |",
        "| --- | ---: | ---: |",
    ]
    for row in result["orders"]:
        lines.append(f"| {row['order']} | {row['before']['ndcg_at_10']:.3f} | {row['after']['ndcg_at_10']:.3f} |")
    first = result["orders"][0]
    before_winner, after_winner = first["before"]["winner"], first["after"]["winner"]
    first_rank = (
        f"Both prompts in order 1 ranked **{before_winner['name']}** first "
        f"({before_winner['ram_gb']} GB, {before_winner['resolution']})."
        if before_winner == after_winner else
        f"In order 1, **{before_winner['name']}** ({before_winner['ram_gb']} GB, {before_winner['resolution']}) ranked "
        f"first before the change and **{after_winner['name']}** ({after_winner['ram_gb']} GB, "
        f"{after_winner['resolution']}) ranked first after it."
    )
    targets = {item["title"] for item in laptop_catalog() if item["gain"] == 8}
    example = min((item for item in first["ranks"] if item["title"] in targets), key=lambda item: item["change"])
    lines.extend([
        "",
        first_rank + f" One 64 GB, 4K candidate, **{example['title'].split('|')[0].strip()}**, had ranks "
        f"{example['before_rank']} and {example['after_rank']}. The explorer opens this order.",
        "",
        "Attention is measured at the position that scores the candidate IDs. The rendering keeps one "
        "decision row per layer and head. The rank comparison uses raw logits for the valid IDs.",
        "",
        "[Per-order rankings and metrics](ranking.json)",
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
    results = run(matcher)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ranking.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "RANKING.md").write_text(render_report(results), encoding="utf-8")


if __name__ == "__main__":
    main()
