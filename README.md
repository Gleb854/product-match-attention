# Product Match Attention Lab

Give a local language model a reference product and a list of similar catalog items. Change the matching instruction, compare the ranked lists, and inspect how attention moves across the reference and candidate specifications.

The demo matches a reference laptop with **32 GB RAM and a 2560×1600 display** against 50 synthetic laptops. The first prompt asks for overall similarity. The second prioritizes matching RAM and screen resolution.

## What changed

| Method | nDCG@10 for RAM and display | Exact matches on both fields in the top 10 |
| --- | ---: | ---: |
| Qwen3-1.7B · overall similarity | 0.693 | 0.60 |
| Qwen3-1.7B · prioritize RAM and display | 0.704 | 0.80 |
| Equal-weight distance over five catalog fields | 0.919 | 1.67 |

Across three reference laptops and five catalog orders, the focused prompt improved nDCG@10 in **8 of 15** comparisons. The mean gain of **0.011** fell short of the predeclared consistency threshold. RAM and display values received more verdict attention on both sides of the comparison. The deterministic baseline gives a reference point for structured catalogs with known specifications. [Protocol](MATCHING_PROTOCOL.md) · [Results and per-reference breakdown](results/PRODUCT_MATCHING.md) · [Metrics](results/product_matching.json)

![Before-and-after rankings and attention for the reference and selected laptop](docs/explorer.png)

## Run locally

Use CPython 3.11 or 3.12. This setup was tested with PyTorch 2.9.1 CUDA 12.8 and Transformers 4.57.6 on an NVIDIA RTX 5070.

```bash
python -m venv .venv
# Activate .venv for your shell.
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python app.py --device cuda
```

Open [the local explorer](http://127.0.0.1:8765). The first run downloads the pinned Qwen3-1.7B weights, about 4 GB. Add `--local-only` for cached weights or use `--device cpu` with a CPU build of PyTorch. The explorer can also load a compatible local Transformers checkpoint with `--model <checkpoint-path>`. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/3f1b00af457d7003d437d3e65dbd0e2c0afb1415)

### Try the explorer

1. Select **Product-to-product** and edit the reference card, candidate list or two instructions. Use one line per candidate. Lists support 3–100 candidates within a 4,096-token rendered prompt.
2. Select a row to compare its attention with the reference product. Use fields such as `RAM=32GB | Display=2560x1600` for attribute-level highlights. Choose a layer or head to inspect the verdict-position weights.
3. Use **Shuffle and run** to see how candidate order affects the rankings. The same candidate order and ID mapping are used in each pair of prompts.

The listwise ranking sorts the model's logits for the valid candidate IDs. The difference heatmap shows the change in aligned attention weights. The benchmark tests prompt steering and ranking behavior with synthetic catalog data.

### Import cases

Click **Import cases**, choose a UTF-8 CSV or JSONL file up to 1 MiB, and select a case under **Imported cases**. The app fills the query, candidates and both instruction fields. Edit any field and click **Run comparison**. Each successful import replaces the previous imported group for the current page. [CSV example](examples/import-cases.csv) · [Equivalent JSONL example](examples/import-cases.jsonl)

- **JSONL** uses one object per line. Use `name`, `query` and an array named `candidates`. The optional fields are `mode`, `before` and `after`.
- **CSV** uses one row per candidate and groups rows by `name`. The required columns are `name`, `query` and `candidate`. Put `query`, `mode`, `before` and `after` on the first row for each case. Subsequent rows with the same name can repeat those values or leave them blank. The importer accepts comma and semicolon separators and quoted cells.
- **Modes** are `product_matching` (the default, with the reference card in `query`), `ranking` (a text query) and `pair` (one or two candidates). List modes support 3–100 candidates. Candidate order follows the file.

### Run the same case on a second model

Start the two commands in separate terminals. Replace the checkpoint path in the second command with a local Transformers model directory.

```bash
python app.py --device auto --port 8765
python app.py --model "/path/to/Qwen3-0.6B" --device cpu --local-only --port 8766
```

Open [the default model](http://127.0.0.1:8765) and [the second model](http://127.0.0.1:8766). In each tab, import the same [case file](examples/import-cases.jsonl), select **Camera: mount and sensor**, and click **Run comparison**. Keep the candidate order fixed when comparing before and after ranks. For attention comparisons, hold the layer and head selection fixed, or average over layers and heads in each model. To isolate the checkpoint change, use the same device for both runs. Run them sequentially to reuse GPU memory.

The second directory should contain the model config, tokenizer and weights. The explorer uses a fast chat tokenizer and eager attention. Listwise mode also needs a decoder that exposes the expected self-attention outputs and single-token candidate IDs. The two configurations above were exercised with Qwen3-1.7B and a local Qwen3-0.6B checkpoint.

## Reproduce the benchmark

```bash
python product_matching.py --device cuda
python release.py --matching-notebook-only
```

The benchmark rebuilds the report and metrics from the generated catalog and pinned weights. The standalone notebook runs the same experiment and renders the attention maps for a selected candidate. [Product-to-product notebook](notebooks/product_to_product.ipynb)

| Entry point | Role |
| --- | --- |
| [app.py](app.py) | Local browser interface and inference endpoints |
| [case_import.py](case_import.py) | CSV and JSONL validation |
| [attention_lab.py](attention_lab.py) | Checkpoint loading, token alignment and attention views |
| [ranking.py](ranking.py) | Listwise scoring and catalog generator |
| [product_matching.py](product_matching.py) | Reference-product benchmark and spec-distance baseline |

<details>
<summary>Earlier experiments</summary>

- [Shopping-query ranking](results/RANKING.md) compares an everyday-work request with an instruction favoring higher RAM and resolution. Run `python ranking.py --device cuda`.
- [Single-attribute steering](results/STEERING.md) tests whether swapping the requested priority changes the choice in both candidate orders. Run `python steering.py --device cuda`.
- [Eight-attribute challenge](results/COMPOUND.md) tests mandatory filters, unknown values and ordered preferences. Run `python compound.py --device cuda`.
- [WANDS exact-match pilot](results/REPORT.md) measures ranking and false matches on judged catalog titles. Run `python release.py --download --device cuda`. Published WANDS examples retain their source attribution and license. [Pinned WANDS dataset](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5) · [WANDS license notice](licenses/WANDS-MIT.txt)

[Notebook for the earlier experiments](notebooks/product_match_attention.ipynb)

</details>
