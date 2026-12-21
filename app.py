"""Serve a local attention explorer with a single lazily loaded model."""

import argparse
import json
import secrets
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from attention_lab import (
    ATTRIBUTES, BASELINE, EXAMPLES, STEERING_MODEL_ID, Matcher, align_units,
    attention_row, attention_view, grouped_units,
)
from benchmark import report_example
from case_import import MAX_FILE_BYTES, MAX_INPUT_CHARS, parse_file
import compound
import product_matching
import ranking
from steering import cases, display_case, evidence_spans, explicit_instructions


ROOT = Path(__file__).resolve().parent
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}
SECTIONS = ("query", "title", "alternative", "instruction")


def overview(a, b, anchor, evidence):
    source_a, source_b = (a.decision, b.decision) if anchor is None else anchor
    title_indices = [[index for index, token in enumerate(trace.tokens)
                      if token.section in ("title", "alternative") or token.section.startswith("candidate-")]
                     for trace in (a, b)]

    def layer_value(trace, source, layer, side):
        tensor = trace.weights[layer]
        row = tensor[:, source] if trace.full else tensor
        if evidence is None:
            return row[:, title_indices[side]].sum(-1)
        groups = evidence[side + 1]
        first_mass = row[:, groups[0]].sum(-1)
        total = row[:, sorted({index for group in groups for index in group})].sum(-1)
        return first_mass / total.clamp_min(1e-12)

    return [
        {"layer": layer, "delta": (layer_value(b, source_b, layer, 1) - layer_value(a, source_a, layer, 0)).tolist()}
        for layer in a.weights if layer in b.weights
    ]


def section_weights(view):
    return {
        side: {
            **{section: sum(cell["weight"] for cell in view[side] if cell["section"] == section)
               for section in SECTIONS},
            "candidates": sum(cell["weight"] for cell in view[side] if cell["section"].startswith("candidate-")),
        }
        for side in ("before", "after")
    }


def projected_view(a, b, layer, head, anchor, granularity, evidence):
    view = attention_view(a, b, layer, head, anchor=anchor, granularity=granularity)
    result = {"view": view, "overview": overview(a, b, anchor, evidence), "mass": section_weights(view)}
    if evidence is not None:
        attributes, left, right = evidence
        index_a, index_b = (a.decision, b.decision) if anchor is None else anchor
        features = {}
        for side, trace, index, spans in (("before", a, index_a, left), ("after", b, index_b, right)):
            row = attention_row(trace, layer, head, index)
            masses = [sum(row[token] for token in span) for span in spans]
            total = sum(masses)
            features[side] = [{"indices": span, "weight": mass, "share": mass / total if total else None}
                              for span, mass in zip(spans, masses, strict=True)]
        result["evidence"] = {"attributes": attributes, **features}
    return result


def field_source(trace, fields):
    """A copy of a trace whose attention rows come from the selected reference values."""
    weights = {layer: sum(trace.sources[field][layer] for field in fields) / len(fields) for layer in trace.weights}
    return replace(trace, weights=weights)


def compound_examples(model):
    examples = [(case, 0) for case in compound.cases()]
    path = ROOT / "results" / "compound.json"
    if path.is_file():
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["model"]["model"] == model:
            featured, profile = compound.display_case(metrics)
            examples.sort(key=lambda result: result[0].name != featured["name"])
            examples[0] = (examples[0][0], profile)
    choices = [
        {"name": f"8 attributes · {case.name}", "mode": "compound", "query": case.query,
         "title": case.titles[0], "alternative": case.titles[1],
         "before": case.instruction(case.profiles[profile]), "after": case.instruction(case.profiles[profile], True)}
        for case, profile in examples
    ]
    demo = next(compound.cases())
    return [{"name": "8 attributes · switch mandatory limit", "mode": "compound", "query": demo.query,
             "title": demo.titles[0], "alternative": demo.titles[1],
             "before": demo.instruction(demo.profiles[0]), "after": demo.instruction(demo.profiles[1])}] + choices


def compound_details(fixture, a, b, title, before, after):
    order = (0, 1) if title == fixture.titles[0] else (1, 0)
    known = [
        next((profile for profile in fixture.profiles
              if instruction in (fixture.instruction(profile), fixture.instruction(profile, True))), None)
        for instruction in (before, after)
    ]
    target, decisive = [], []
    for profile, trace in zip(known, (a, b), strict=True):
        if profile is None:
            target.append(None)
            decisive.append(None)
            continue
        winner, field, eligible = fixture.expected(profile)
        label = trace.scores["generated_choice"]
        picked = order["AB".index(label)] if label else None
        gated = compound.gate_choice(picked, eligible)
        trace.scores["gated_choice"] = "AB"[order.index(gated)] if gated is not None else None
        trace.scores["gate_eligible"] = len(eligible)
        target.append("AB"[order.index(winner)])
        decisive.append(field)
    indices = sorted(range(len(fixture.fields)), key=lambda index: index not in decisive)
    before_spans = compound.evidence_spans(a, fixture, order)
    after_spans = compound.evidence_spans(b, fixture, order)
    evidence = ([fixture.fields[index].name for index in indices],
                [before_spans[index] for index in indices], [after_spans[index] for index in indices])
    checks = [
        {"attribute": field.name, "goal": field.operator + " " + field.format(field.target),
         "required": [index in profile.mandatory if profile is not None else None for profile in known],
         "decisive": [index == field for field in decisive],
         "candidates": [{"value": field.format(fixture.items[listing][index]),
                         "pass": fixture.checks[listing][index]} for listing in order]}
        for index, field in enumerate(fixture.fields)
    ]
    return evidence, target if all(target) else None, checks


class Lab:
    def __init__(self, args):
        self.args = args
        self.lock = Lock()
        self.matcher = None
        self.comparison = None

    def presets(self):
        examples = list(EXAMPLES)
        path = ROOT / "results" / "metrics.json"
        if path.is_file():
            case = report_example(json.loads(path.read_text(encoding="utf-8")))
            examples.insert(0, {"name": f"WANDS case {case['query_id']}", "query": case["query"],
                                "title": case["title"], "label": case["label"]})
        examples = [{**example, "before": BASELINE, "after": ATTRIBUTES} for example in examples]
        fixtures = list(cases())
        steering_results = ROOT / "results" / "steering.json"
        champion = None
        explicit_case = None
        if steering_results.is_file():
            models = json.loads(steering_results.read_text(encoding="utf-8"))
            model = next((model for model in models if model["model"] == self.args.model), None)
            if model is not None:
                champion = display_case(model)["name"]
                if "explicit" in model:
                    explicit_case = display_case(model["explicit"])
        if champion is not None:
            fixtures.sort(key=lambda case: case["name"] != champion)
        priority_examples = [
            {"name": f"{case['name'].capitalize()} · {' vs '.join(case['attributes'])}",
             "query": case["query"], "title": case["titles"][0], "alternative": case["titles"][1],
             "before": case["instructions"][0], "after": case["instructions"][1]}
            for case in fixtures
        ]
        if explicit_case is not None:
            priority_examples.insert(0, {
                "name": f"Explicit value · {explicit_case['name']}",
                "query": explicit_case["query"], "title": explicit_case["titles"][0],
                "alternative": explicit_case["titles"][1], "before": explicit_case["instructions"][0],
                "after": explicit_case["instructions"][1],
            })
        return {"examples": product_matching.examples() + [ranking.default_example()]
                + compound_examples(self.args.model) + priority_examples + examples}

    def load_matcher(self):
        if self.matcher is None:
            self.matcher = Matcher(self.args.model, self.args.device, self.args.local_only, self.args.cache_dir)
        return self.matcher

    def compare_ranking(self, body):
        raw_candidates = body["candidates"]
        if not isinstance(raw_candidates, list) or not ranking.MIN_CANDIDATES <= len(raw_candidates) <= ranking.MAX_CANDIDATES:
            raise ValueError(f"Enter {ranking.MIN_CANDIDATES} to {ranking.MAX_CANDIDATES} candidates, one per line.")
        values = [body[key] for key in ("query", "before", "after")] + raw_candidates
        if any(not isinstance(value, str) or len(value) > MAX_INPUT_CHARS for value in values):
            raise ValueError("Each input must be text with at most 4,000 characters.")
        query, before, after, *candidates = [value.strip() for value in values]
        reference = body.get("reference") is True
        if not query or any(not item or "\n" in item or "\r" in item for item in candidates):
            prompt = "a reference product" if reference else "a search query"
            raise ValueError(f"Enter {prompt} and keep each candidate on one line.")
        field_text = body.get("fields") or ""
        if not isinstance(field_text, str) or len(field_text) > 400:
            raise ValueError("List the attention fields as short names separated by commas.")
        chosen = [part.strip().casefold() for part in field_text.split(",") if part.strip()]
        with self.lock:
            matcher = self.load_matcher()
            codes, a, b = ranking.compare(matcher, query, candidates, before, after, reference=reference)
            scores = {"logits": (a.scores["logits"], b.scores["logits"])}
            sources = {"verdict": (a, b)}
            selected = []
            if reference:
                selected = chosen or list(a.scores["field_scores"])
                scores["attention"] = tuple(ranking.attention_scores(trace, selected) for trace in (a, b))
                sources["fields"] = tuple(field_source(trace, selected) for trace in (a, b))
            rank_by = "attention" if reference else "logits"
            layers = [layer for layer in a.weights if layer in b.weights]
            fields_a = ranking.catalog_spans(a, candidates)
            fields_b = ranking.catalog_spans(b, candidates)
            fields = sorted(fields_a.keys() & fields_b.keys(), key=lambda field: (field not in ("ram", "display"), field))
            # Attention from the reference values lands mostly on those same values, so the
            # field view measures shares on the candidate cards only.
            evidence = {"fields": (fields, [fields_a[field] for field in fields], [fields_b[field] for field in fields])
                        if fields else None}
            if reference:
                for trace, spans in ((a, fields_a), (b, fields_b)):
                    for field, indices in ranking.specification_spans(trace, {"query": query}).items():
                        spans[field] = spans.get(field, []) + indices
            evidence["verdict"] = (fields, [fields_a[field] for field in fields], [fields_b[field] for field in fields]) if fields else None
            key = secrets.token_hex(8)
            self.comparison = (key, sources, evidence)
            labels = {match[1].strip().casefold(): match[1].strip() for match in ranking.FIELD_PATTERN.finditer(query)}
            catalog = {item["title"]: item for item in ranking.laptop_catalog()}
            known = product_matching.REFERENCES + product_matching.heldout_references()
            summaries = None
            if len(candidates) == len(catalog) and set(candidates) == catalog.keys():
                if reference and query in known:
                    summaries = {method: {side: {name: value for name, value in product_matching.trace_metrics(
                                     query, candidates, trace, values).items() if name != "top10"}
                                          for side, trace, values in zip(("before", "after"), (a, b), pair)}
                                 for method, pair in scores.items()}
                elif not reference:
                    laptops = [catalog[title] for title in candidates]
                    summaries = {"logits": {side: ranking.ranking_metrics(laptops, trace)
                                            for side, trace in (("before", a), ("after", b))}}
            rankings = {method: ranking.ranking_rows(codes, candidates, *pair) for method, pair in scores.items()}
            view_source = "fields" if rank_by == "attention" else "verdict"
            return {
                "comparison": key, "layers": layers, "sources": [], "head_count": a.weights[layers[-1]].shape[0],
                "layer": None, "rankings": rankings, "ranking_summaries": summaries, "rank_by": rank_by,
                "score_fields": [labels.get(field, field) for field in selected], "view_source": view_source,
                "reference": reference,
                "before": {"ms": a.elapsed_ms, "tokens": len(a.tokens), "answer_mass": a.scores["answer_mass"]},
                "after": {"ms": b.elapsed_ms, "tokens": len(b.tokens), "answer_mass": b.scores["answer_mass"]},
                **projected_view(*sources[view_source], None, None, None, "word", evidence[view_source]),
            }

    def compare(self, body):
        if "candidates" in body:
            return self.compare_ranking(body)
        inputs = [body[key] for key in ("query", "title", "before", "after")] + [body.get("alternative", "")]
        if any(not isinstance(value, str) or len(value) > MAX_INPUT_CHARS for value in inputs):
            raise ValueError("Each input must be text with at most 4,000 characters.")
        if not inputs[0].strip() or not inputs[1].strip():
            raise ValueError("Enter both a search query and a catalog title.")
        query, title, before, after, alternative = [value.strip() for value in inputs]
        alternative = alternative or None
        task = compound.COMPOUND_TASK if body.get("mode") == "compound" and alternative else None
        if task:
            compound_fixture = next((case for case in compound.cases()
                                     if case.query == query and set(case.titles) == {title, alternative}), None)
            fixture = None
        else:
            compound_fixture = None
            fixture = next((case for case in cases()
                            if case["query"] == query and set(case["titles"]) == {title, alternative}), None)
        with self.lock:
            matcher = self.load_matcher()
            a = matcher.trace(query, title, before, full=True, alternative=alternative, task=task)
            b = matcher.trace(query, title, after, full=True, alternative=alternative, task=task)
            if alternative:
                for trace, generation in zip((a, b), matcher.generate_choices((a, b)), strict=True):
                    trace.scores.update(generation)
            layers = [layer for layer in a.weights if layer in b.weights]
            layer = None if alternative else layers[-1]
            evidence, target, checks = None, None, None
            if fixture is not None:
                swapped = title == fixture["titles"][1]
                values = fixture["values"][::-1] if swapped else fixture["values"]
                evidence = (fixture["attributes"], evidence_spans(a, values), evidence_spans(b, values))
                if [before, after] in (fixture["instructions"], explicit_instructions(fixture)):
                    target = ["B", "A"] if swapped else ["A", "B"]
            if compound_fixture is not None:
                evidence, target, checks = compound_details(compound_fixture, a, b, title, before, after)
            key = secrets.token_hex(8)
            self.comparison = (key, {"verdict": (a, b)}, {"verdict": evidence})
            aligned = align_units(grouped_units(a, "token"), grouped_units(b, "token"), a, b)
            sources = [
                {"pair": [i, j], "label": f"{a.tokens[i].section} · {a.tokens[i].text!r} ({i} → {j})"}
                for i, j in aligned
                if (i, j) != (a.decision, b.decision) and a.tokens[i].text.strip()
            ]
            return {
                "comparison": key, "layers": layers, "sources": sources,
                "head_count": a.weights[layers[-1]].shape[0], "layer": layer, "choice_task": alternative is not None,
                "fixture_target": target, "checks": checks,
                **projected_view(a, b, layer, None, None, "word", evidence),
                **{side: {"scores": {name: score for name, score in trace.scores.items()
                                    if name not in ("generated_text", "top_token")}, "ms": trace.elapsed_ms}
                   for side, trace in (("before", a), ("after", b))},
            }

    def view(self, body):
        with self.lock:
            if self.comparison is None or body["comparison"] != self.comparison[0]:
                raise ValueError("This comparison has expired. Run the prompts again.")
            _, sources, evidence = self.comparison
            if body.get("source", "verdict") not in sources:
                raise ValueError("Choose an attention source from this comparison.")
            a, b = sources[body.get("source", "verdict")]
            evidence = evidence[body.get("source", "verdict")]
            layer, head, anchor = body["layer"], body["head"], body.get("anchor")
            anchor = tuple(anchor) if anchor is not None else None
            return projected_view(a, b, layer, head, anchor, body["granularity"], evidence)


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status, body):
        self.respond(status, "application/json", json.dumps(body, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/api/presets":
            self.send_json(200, self.server.lab.presets())
        elif self.path in ASSETS:
            name, mime = ASSETS[self.path]
            self.respond(200, mime, (ROOT / "web" / name).read_bytes())
        else:
            self.send_json(404, {"error": "Resource not found."})

    def do_POST(self):
        port = self.server.server_port
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
            self.send_json(403, {"error": "Use the local app origin."})
            return
        endpoints = {"/api/compare": self.server.lab.compare, "/api/view": self.server.lab.view}
        importing = self.path == "/api/import-cases"
        if not importing and self.path not in endpoints:
            self.send_json(404, {"error": "Resource not found."})
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            content_type = self.headers.get_content_type()
            if importing:
                if not 0 < size <= MAX_FILE_BYTES:
                    raise ValueError("Choose a non-empty case file up to 1 MiB.")
                cases = parse_file(self.rfile.read(size), content_type)
                self.send_json(200, {"cases": cases})
            else:
                if not 0 < size <= 100_000 or content_type != "application/json":
                    raise ValueError("Send a JSON request smaller than 100 KB.")
                body = json.loads(self.rfile.read(size))
                self.send_json(200, endpoints[self.path](body))
        except (ValueError, KeyError, TypeError) as error:
            self.send_json(400, {"error": str(error)})
        except (RuntimeError, OSError, ImportError) as error:
            self.send_json(422, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=STEERING_MODEL_ID, help="HF model ID or local Transformers checkpoint.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "hf" / "hub")
    parser.add_argument("--local-only", action="store_true", help="Load weights from disk only.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.lab = Lab(args)
    print(f"Product Match Attention Lab is listening at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
