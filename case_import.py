"""Read editable cases from UTF-8 CSV and JSONL files."""

import csv
import json
from io import StringIO

from ranking import MAX_CANDIDATES, MIN_CANDIDATES


MAX_FILE_BYTES = 1_048_576
MAX_INPUT_CHARS = 4_000
FORMATS = {"text/csv": "CSV", "application/x-ndjson": "JSONL"}
MODES = ("product_matching", "ranking", "pair")
CASE_FIELDS = ("mode", "query", "before", "after")


def text_field(value, name, *, required=False):
    if not isinstance(value, str) or len(value) > MAX_INPUT_CHARS:
        raise ValueError(f"{name} must be text with at most {MAX_INPUT_CHARS:,} characters.")
    value.encode("utf-8")
    value = value.strip()
    if required and not value:
        raise ValueError(f"{name} is required.")
    return value


def normalize_case(row):
    if not isinstance(row, dict):
        raise ValueError("Enter one case object.")
    name = text_field(row.get("name", ""), "name", required=True)
    mode = text_field(row.get("mode", "product_matching"), "mode")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}.")
    query = text_field(row.get("query", ""), "query", required=True)
    before = text_field(row.get("before", ""), "before")
    after = text_field(row.get("after", ""), "after")
    candidates = row.get("candidates")
    low, high = (1, 2) if mode == "pair" else (MIN_CANDIDATES, MAX_CANDIDATES)
    if not isinstance(candidates, list) or not low <= len(candidates) <= high:
        raise ValueError(f"{mode} needs a candidates list with {low}–{high} entries.")
    candidates = [text_field(candidate, f"candidate {index}", required=True)
                  for index, candidate in enumerate(candidates, start=1)]
    if any("\r" in candidate or "\n" in candidate for candidate in candidates):
        raise ValueError("Each candidate must fit on one line.")
    case = {"name": name, "mode": mode, "query": query, "before": before, "after": after}
    if mode == "pair":
        case["title"] = candidates[0]
        case["alternative"] = candidates[1] if len(candidates) == 2 else ""
    else:
        case["candidates"] = candidates
    return case


def jsonl_rows(text):
    for line, value in enumerate(text.split("\n"), start=1):
        if not value.strip():
            continue
        try:
            row = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"JSONL line {line}: {error.msg}.") from error
        yield line, row


def csv_rows(text):
    text = text.lstrip("\r\n")
    header = text.partition("\n")[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    reader = csv.DictReader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
    cases = {}
    try:
        fields = [field.strip() for field in (reader.fieldnames or ())]
        if not {"name", "query", "candidate"}.issubset(fields):
            raise ValueError("CSV needs name, query, and candidate columns.")
        if len(set(fields)) != len(fields):
            raise ValueError("CSV column names must be distinct.")
        reader.fieldnames = fields
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("The row must have the same number of columns as the header.")
                name = text_field(row["name"], "name", required=True)
                candidate = text_field(row["candidate"], "candidate", required=True)
                metadata = {field: row.get(field, "").strip() for field in CASE_FIELDS}
                if name not in cases:
                    metadata["mode"] = metadata["mode"] or "product_matching"
                    cases[name] = (reader.line_num, {"name": name, **metadata, "candidates": []})
                first_line, case = cases[name]
                for field, value in metadata.items():
                    if value and case[field] != value:
                        raise ValueError(f"{field} for {name!r} differs from CSV line {first_line}.")
                case["candidates"].append(candidate)
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    except csv.Error as error:
        raise ValueError(f"CSV line {reader.line_num}: {error}.") from error
    yield from cases.values()


def parse_file(raw, content_type):
    name = FORMATS.get(content_type)
    if name is None:
        raise ValueError("Choose a CSV or JSONL file.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Save the case file as UTF-8 and try again.") from error
    rows = csv_rows(text) if name == "CSV" else jsonl_rows(text)
    cases = []
    seen = set()
    for line, row in rows:
        try:
            case = normalize_case(row)
            if case["name"] in seen:
                raise ValueError(f"Case name {case['name']!r} is repeated.")
        except ValueError as error:
            raise ValueError(f"{name} line {line}: {error}") from error
        cases.append(case)
        seen.add(case["name"])
    if not cases:
        raise ValueError("The file contains no cases.")
    return cases
