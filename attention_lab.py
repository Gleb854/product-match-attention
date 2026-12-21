"""Trace the attention and next-token scores of a local product matcher."""

import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path


MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "a08cec3036ee1085a4863a0b730e5d3f1c2f8d04"
STEERING_MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISIONS = {MODEL_ID: MODEL_REVISION, STEERING_MODEL_ID: "3f1b00af457d7003d437d3e65dbd0e2c0afb1415"}
MAX_TOKENS = 384
# Qwen3-1.7B usually opens its answer with " **", the start of a bold label, instead of " A" or " B".
BOLD_OPENING = " **"
BASELINE = ""
ATTRIBUTES = (
    "Check product type, brand, model number, size, material and quantity. "
    "Reject a candidate if it conflicts with any attribute explicitly requested in the query."
)
TASK = (
    "Decide whether the catalog title is an exact match for the search query. "
    "A = exact match. B = partial, different or insufficient match. "
    "Answer with A or B."
)
CHOICE_TASK = (
    "Select the better catalog recommendation for the shopping request. "
    "Use the stated priority to choose which requested attribute must match. "
    "The other requested attribute is flexible. Answer with A or B."
)
EXAMPLES = (
    {"name": "Size and quantity", "query": "8 inch black cable ties, 100 pack",
     "title": "Black Cable Ties, 8 inches, Pack of 50"},
    {"name": "Model number", "query": "replacement filter for AirPure AP-210",
     "title": "AirPure AP-201 HEPA Replacement Filter"},
    {"name": "Product type", "query": "round walnut dining table",
     "title": "Round Walnut Dining Table Cover, Waterproof"},
)


@dataclass(frozen=True)
class Token:
    id: int
    text: str
    section: str
    start: int
    end: int


@dataclass
class Trace:
    text: str
    tokens: list[Token]
    weights: dict
    scores: dict
    elapsed_ms: float
    full: bool
    sources: dict = field(default_factory=dict)

    @property
    def decision(self):
        return len(self.tokens) - 1


def prompt_text(tokenizer, query, title, instruction, alternative=None, *, task=None):
    task = task or (TASK if alternative is None else CHOICE_TASK)
    fields = [("task", task)]
    if instruction.strip():
        fields.extend([("chat", "\n\n"), ("instruction", instruction.strip())])
    fields.extend([
        ("chat", "\n\nQuery: "), ("query", query.strip()),
        ("chat", "\nCatalog title: " if alternative is None else "\nCandidate A: "), ("title", title.strip()),
    ])
    if alternative is not None:
        fields.extend([("chat", "\nCandidate B: "), ("alternative", alternative.strip())])
    return render_segments(tokenizer, fields, "Verdict:")


def render_segments(tokenizer, fields, answer_prefix):
    content = "".join(text for _, text in fields)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    position = rendered.find(content)
    if position < 0:
        raise ValueError("The chat template must preserve the text of the user message.")
    spans = []
    for section, text in fields:
        spans.append((section, position, position + len(text)))
        position += len(text)
    spans.append(("answer", len(rendered), len(rendered) + len(answer_prefix)))
    return rendered + answer_prefix, spans


def token_section(text, start, end, spans):
    # BPE often attaches a leading space to the next word. Assign it with that word.
    while start < end and text[start].isspace():
        start += 1
    for section, left, right in spans:
        if left <= start < right:
            return section
    return "chat"


def next_tokens(tokenizer, text, ids, pieces):
    """The token that extends `ids` by each piece, or None when a piece needs more than one token."""
    result = []
    for piece in pieces:
        encoded = tokenizer.encode(text + piece, add_special_tokens=False)
        result.append(encoded[-1] if len(encoded) == len(ids) + 1 and encoded[:-1] == ids else None)
    return result


def encode_prompt(tokenizer, text, spans, limit):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    if len(ids) > limit:
        raise ValueError(f"The rendered prompt has {len(ids)} tokens. The limit is {limit}.")
    tokens = [
        Token(token_id, text[start:end] or piece, token_section(text, start, end, spans), start, end)
        for token_id, piece, (start, end) in zip(
            ids, tokenizer.convert_ids_to_tokens(ids), encoded.offset_mapping, strict=True
        )
    ]
    return ids, tokens


class Matcher:
    def __init__(self, source=MODEL_ID, device="auto", local_only=False, cache_dir=None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.source = source
        self.revision = MODEL_REVISIONS.get(source)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a CUDA build of PyTorch or pass --device cpu.")
        self.dtype = torch.float32
        if self.device == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        checkpoint = source
        if local_only and not Path(source).is_dir():
            from huggingface_hub import snapshot_download

            checkpoint = snapshot_download(
                source, revision=self.revision, cache_dir=cache_dir, local_files_only=True,
            )
        options = dict(revision=self.revision, local_files_only=local_only, cache_dir=cache_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, **options)
        if not self.tokenizer.is_fast or not self.tokenizer.chat_template:
            raise ValueError("Use a Transformers chat checkpoint with a fast tokenizer and a chat template.")
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=self.dtype, attn_implementation="eager", **options
        ).to(self.device).eval()
        self.info = {
            "model": source if self.revision else os.path.basename(os.path.normpath(source)),
            "revision": self.revision,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU",
            "dtype": str(self.dtype).removeprefix("torch."),
        }

    def trace(self, query, title, instruction, full=False, *, alternative=None, task=None):
        from time import perf_counter

        if not query.strip() or not title.strip():
            raise ValueError("Enter both a search query and a catalog title.")
        torch = self.torch
        if alternative is not None and not alternative.strip():
            raise ValueError("Enter both catalog titles for a recommendation comparison.")
        text, spans = prompt_text(self.tokenizer, query, title, instruction, alternative, task=task)
        ids, tokens = encode_prompt(self.tokenizer, text, spans, MAX_TOKENS)
        labels = next_tokens(self.tokenizer, text, ids, (" A", " B"))
        if None in labels:
            raise ValueError("The model tokenizer must encode each answer as a single continuation token.")
        if labels[0] == labels[1]:
            raise ValueError("The answer tokens must be distinct.")
        bold, = next_tokens(self.tokenizer, text, ids, (BOLD_OPENING,))
        bold_labels = (next_tokens(self.tokenizer, text + BOLD_OPENING, ids + [bold], ("A", "B"))
                       if bold is not None else [None])
        bold = bold if None not in bold_labels else None
        inputs = torch.tensor([ids], device=self.device)
        started = perf_counter()
        with torch.inference_mode():
            result = self.model(input_ids=inputs, use_cache=bold is not None, output_attentions=True, logits_to_keep=1)
            logits = result.logits[0, -1].float()
            label_scores = logits[labels].cpu()
            margin = float(label_scores[0] - label_scores[1])
            # The probability of each label in either format: " A", or " **" followed by "A".
            log_probs = logits.log_softmax(-1)
            plain = log_probs[labels]
            both = plain
            if bold is not None:
                step = self.model(input_ids=torch.tensor([[bold]], device=self.device),
                                  past_key_values=result.past_key_values, use_cache=False, logits_to_keep=1)
                both = torch.logaddexp(plain, log_probs[bold] + step.logits[0, -1].float().log_softmax(-1)[bold_labels])
            label_margin = float(both[0] - both[1])
            scores = {
                "margin": margin, "score_a": float(label_scores.softmax(dim=0)[0]),
                "choice": "A" if margin > 0 else "B",
                "top_token": self.tokenizer.decode([int(logits.argmax())]),
                "plain_label_mass": float(plain.exp().sum()), "label_mass": float(both.exp().sum()),
                "label_margin": label_margin, "label_share_a": float(both.softmax(dim=0)[0]),
                "label_choice": "A" if label_margin > 0 else "B",
            }
            weights = {
                layer: (matrix[0] if full else matrix[0, :, -1]).to(device="cpu", dtype=torch.float32)
                for layer, matrix in enumerate(result.attentions or ())
                if matrix is not None
            }
        if not weights:
            raise RuntimeError("This checkpoint returned no full attention tensors with eager attention.")
        return Trace(text, tokens, weights, scores, (perf_counter() - started) * 1000, full)

    def generate_choices(self, traces):
        torch = self.torch
        width = max(len(trace.tokens) for trace in traces)
        mask, ids = [], []
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        for trace in traces:
            padding = width - len(trace.tokens)
            mask.append([0] * padding + [1] * len(trace.tokens))
            ids.append([pad] * padding + [token.id for token in trace.tokens])
        output = self.model.generate(
            input_ids=torch.tensor(ids, device=self.device),
            attention_mask=torch.tensor(mask, device=self.device),
            pad_token_id=pad, max_new_tokens=6, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
        values = []
        for text in self.tokenizer.batch_decode(output[:, width:], skip_special_tokens=True):
            match = re.match(r"\s*[*_`]*\s*(?:(?:candidate|option)\s+)?([AB])\b", text, re.IGNORECASE)
            values.append({"generated_text": text, "generated_choice": match[1].upper() if match else None})
        return values


def grouped_units(trace, granularity):
    tokens = trace.tokens
    if granularity == "token":
        return [(token.section, token.text, [index]) for index, token in enumerate(tokens)]
    if granularity != "word":
        raise ValueError("Choose word or token granularity.")
    words = iter(re.finditer(r"\S+", trace.text))
    word = next(words, None)
    groups = []
    last_key = None
    for index, token in enumerate(tokens):
        start = token.start
        while start < token.end and trace.text[start].isspace():
            start += 1
        while word and word.end() <= start:
            word = next(words, None)
        in_word = word and word.start() <= start < word.end() and start < token.end
        key = (token.section, word.start()) if in_word else (token.section, -index - 1)
        if key == last_key:
            groups[-1][2].append(index)
        else:
            groups.append((token.section, word.span() if in_word else None, [index]))
        last_key = key
    result = []
    for section, span, indices in groups:
        first = tokens[indices[0]]
        if span is None:
            text = first.text
        else:
            # A chat marker can start immediately after the final word of a title.
            # Display only the part of the word covered by this section's tokens.
            left = max(span[0], first.start)
            right = min(span[1], max(tokens[index].end for index in indices))
            text = trace.text[left:right]
        result.append((section, text, indices))
    return result


def align_units(left, right, trace_a, trace_b):
    def keys(units, trace):
        return [(section, text, tuple(trace.tokens[index].id for index in indices))
                for section, text, indices in units]

    matcher = SequenceMatcher(a=keys(left, trace_a), b=keys(right, trace_b), autojunk=False)
    return [(block.a + offset, block.b + offset)
            for block in matcher.get_matching_blocks() for offset in range(block.size)]


def attention_row(trace, layer, head, index):
    if layer is not None and layer not in trace.weights:
        raise ValueError("Select a layer that exposes full attention.")
    if index != trace.decision and not trace.full:
        raise ValueError("Only the decision position was recorded.")
    tensors = trace.weights.values() if layer is None else (trace.weights[layer],)
    rows = []
    for tensor in tensors:
        if head is not None and not 0 <= head < tensor.shape[0]:
            raise ValueError("Select an available head.")
        row = tensor[:, index] if trace.full else tensor
        rows.append(row.mean(dim=0) if head is None else row[head])
    return (sum(rows) / len(rows)).tolist()


def attention_view(a, b, layer, head=None, *, anchor=None, granularity="word"):
    left = grouped_units(a, granularity)
    right = grouped_units(b, granularity)
    aligned = align_units(left, right, a, b)
    index_a, index_b = (a.decision, b.decision) if anchor is None else anchor
    if anchor is not None and (index_a, index_b) != (a.decision, b.decision):
        shared_tokens = align_units(grouped_units(a, "token"), grouped_units(b, "token"), a, b)
        if (index_a, index_b) not in shared_tokens:
            raise ValueError("Select an aligned source token.")

    def project(trace, groups, index):
        values = attention_row(trace, layer, head, index)
        return [{"section": section, "text": text, "indices": indices,
                 "weight": sum(values[token_index] for token_index in indices)}
                for section, text, indices in groups]

    before = project(a, left, index_a)
    after = project(b, right, index_b)
    return {
        "before": before, "after": after,
        "delta": [{"section": left[i][0], "text": left[i][1], "before_index": i, "after_index": j,
                   "weight": after[j]["weight"] - before[i]["weight"]} for i, j in aligned],
    }


def mean_decision_attention(trace):
    return attention_row(trace, None, None, trace.decision)


def attention_mass(trace):
    values = mean_decision_attention(trace)
    return {section: sum(weight for token, weight in zip(trace.tokens, values, strict=True)
                         if token.section == section)
            for section in ("query", "title", "instruction")}
