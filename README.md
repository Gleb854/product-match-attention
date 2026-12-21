# Product Match Attention Lab

Give a local language model a reference product and a list of similar catalog items, then rank the list in two ways. The first reads the logits of the candidate IDs the model would answer with. The second measures how much attention the values on the reference card give each candidate. Change the instruction or the reference fields and see where the attention lands.

The demo matches a reference laptop with 32 GB RAM and a 2560×1600 display against 50 synthetic laptops. One instruction asks for overall similarity. The other gives the most weight to RAM and screen resolution.

## Results

Qwen3-1.7B on 22 held-out reference laptops, five catalog orders each (110 runs), with the RAM-and-display instruction:

| Ranking | nDCG@10 for RAM and display | Exact matches on both fields in the top 10 | Correlation with list position |
| --- | ---: | ---: | ---: |
| Answer logits, first release | 0.681 | 0.62 | +0.78 |
| Answer logits, repaired readout | 0.718 | 0.77 | +0.66 |
| Reference attention from all five fields | 0.752 | 0.96 | +0.28 |
| Reference attention from RAM and display | 0.826 | 1.57 | +0.15 |
| Equal-weight distance over five catalog fields | 0.861 | 1.27 | |
| Random order (expected) | 0.660 | | 0 |

The first release ranked candidates by the logits of their IDs. The focused instruction gained only 0.011 nDCG@10, and both rankings were close to random. Most of that came from the readout. Candidates appear in the prompt as `[AA]`, `[AB]` and so on, so after `Best candidate:` the model almost always continues with ` [`. The ID tokens that the ranking read shared less than 0.01% of the next-token probability, and their order mostly followed each candidate's place in the list.

Ending the answer prefix with `[` moves 99.9% of the probability onto valid IDs. That helps a little. One next-token distribution still says little beyond the first few places, and the rest of the ranking keeps following list position.

The attention ranking reads the reference card instead of the answer. The reference now comes after the list, so its RAM and display values can attend to every candidate. A candidate's score is the attention it receives from those values, averaged over all layers and heads, minus the same score when the values are replaced with N/A. The subtraction removes the attention a candidate gets only for its position. Scored this way, the ranking beats the repaired answer logits by 0.108 nDCG@10 and wins 100 of 110 runs. It also puts more exact RAM-and-display matches in the top ten than the deterministic baseline, although the baseline, which weighs all five fields, keeps the higher nDCG@10.

Changing the wording of the instruction had no measurable effect on this model. Every ranking moved by less than 0.006 between the two instructions. Changing which reference tokens the score reads from did matter: RAM and display beat all five fields by about 0.07 nDCG@10. The scoring settings were fixed on three development references before the held-out run. The catalog is synthetic, and both cards write each value the same way, so catalogs that format values differently need their own check. [Protocol](MATCHING_PROTOCOL.md) · [Full results](results/PRODUCT_MATCHING.md) · [Metrics](results/product_matching.json)

![Rankings by reference attention and attention from the reference's RAM and display values on the top candidate](docs/explorer.png)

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

1. Select **Product-to-product** and edit the reference card, candidate list or two instructions. Use one line per candidate and label fields as `Name=value`, for example `RAM=32GB | Display=2560x1600`. Lists support 3–100 candidates within a 4,096-token rendered prompt.
2. List the reference fields that should drive the ranking under **Rank by attention from these reference fields**, separated by commas. Leave the box empty to use every field. A reference without labelled fields uses all of its tokens.
3. Switch **Rank by** between reference attention and answer logits. Select a row to see where attention lands on that candidate. The view follows the ranking: attention from the chosen reference values, or from the final answer position. Choose a layer or head to inspect one distribution.
4. Use **Shuffle and run** to see how candidate order affects both rankings. Each pair of prompts shares the candidate order and IDs.

Each comparison runs four forward passes: the two instructions, each with the real reference card and with a copy whose values are N/A. The answer-logit ranking sorts the logits of the valid candidate IDs. The difference heatmap shows the change in aligned attention weights.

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

The benchmark rebuilds the report and metrics for the 3 development and 22 held-out references from the generated catalog and pinned weights. It takes about ten minutes on an RTX 5070. The standalone notebook runs the same experiment and renders the attention from the reference's RAM and display values for a selected candidate. [Product-to-product notebook](notebooks/product_to_product.ipynb)

| Entry point | Role |
| --- | --- |
| [app.py](app.py) | Local browser interface and inference endpoints |
| [case_import.py](case_import.py) | CSV and JSONL validation |
| [attention_lab.py](attention_lab.py) | Checkpoint loading, token alignment and attention views |
| [ranking.py](ranking.py) | Listwise prompt, answer readout, reference-attention scores and catalog generator |
| [product_matching.py](product_matching.py) | Reference-product benchmark, held-out references and spec-distance baseline |

<details>
<summary>Earlier experiments</summary>

- [Shopping-query ranking](results/RANKING.md) compares an everyday-work request with an instruction favoring higher RAM and resolution. With the repaired readout, the second instruction raised nDCG@10 from 0.691 to 0.721 and improved four of five orders. Run `python ranking.py --device cuda`.
- [Single-attribute steering](results/STEERING.md) tests whether swapping the requested priority changes the choice between two titles. Both models answer A in most comparisons, whichever title is in that slot, so the report also averages each title's score over the two candidate orders. With that average, naming the required value picks the right title in 43 of 48 decisions on Qwen3-1.7B and 44 of 48 on Qwen3-0.6B. A one-word priority does not work. On Qwen3-1.7B it moves the decision toward the named attribute in 1 of 24 cases, although attention to that attribute's values rises in all 48 orders. Run `python steering.py --device cuda`.
- [Eight-attribute challenge](results/COMPOUND.md) tests mandatory filters, unknown values and ordered preferences. Averaged over both candidate orders, Qwen3-1.7B picks the same listing under both policies of every pair, so half of its choices are right. A deterministic mandatory filter settles the pairs with a single qualifying listing. The ordered-preference pairs stay at chance. Run `python compound.py --device cuda`.
- [WANDS exact-match pilot](results/REPORT.md) measures ranking and false matches on judged catalog titles. Run `python release.py --download --device cuda`. Published WANDS examples retain their source attribution and license. [Pinned WANDS dataset](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5) · [WANDS license notice](licenses/WANDS-MIT.txt)

The steering and eight-attribute reports count an answer label in either form, ` A` or a bold `**A`. Qwen3-1.7B almost always writes the bold one.

[Notebook for the earlier experiments](notebooks/product_match_attention.ipynb)

</details>
