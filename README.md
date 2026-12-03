# Teerpu (తీర్పు)

**Structured facts from Telangana and Andhra Pradesh High Court judgments: a rules baseline
versus an open LLM, scored field by field on judgments checked by hand.**

*Teerpu* is Telugu for "judgment". Court judgments are long, OCR'd PDFs with the facts that
matter (who the parties were, which judges sat, what law was applied, what the court decided)
buried in free text. This project extracts those facts into validated JSON and measures, honestly,
how often each method gets each fact right.

```mermaid
flowchart LR
    A[eCourts judgments<br/>CC-BY-4.0 mirror] --> B[Sample Telangana + AP<br/>reproducible, per court]
    B --> C[Clean OCR text<br/>head + tail window]
    C --> D1[Rules baseline<br/>regex]
    C --> D2[Qwen3-4B-Instruct<br/>JSON + schema check + 1 repair]
    D1 --> E[Predictions]
    D2 --> E
    D2 --> F[Label pack<br/>80% pre-filled, 20% blind]
    F --> G[Checking tool<br/>100 judgments by hand]
    G --> H[(gold.jsonl)]
    E --> I[Per-field scores<br/>+ metadata audit]
    H --> I
```

## What gets extracted

| Field | Example | Scored as |
|---|---|---|
| `court` | Telangana HC | accuracy |
| `case_numbers` | W.P. No. 12345 of 2023 | precision / recall / F1 |
| `case_type` | WP, WA, CRLP… | accuracy |
| `decision_date` | 2024-03-14 | accuracy |
| `judges` | K. Venkata Ramana | F1 (name matching) |
| `petitioners`, `respondents` | The State of Telangana | F1 (name matching) |
| `statutes` | Code of Criminal Procedure, 1973 · 482 | F1 (one item per section) |
| `outcome` | allowed, dismissed, disposed, bail_granted… | accuracy |
| `relief_summary` | one sentence | not scored automatically |

Every value should be findable in the judgment itself, so a non-lawyer can check it.

## Results

_Pending: the 100-judgment hand-checked set is being built. The tables below fill in from
`teerpu evaluate`._

| Field | Rules | Qwen3-4B |
|---|---|---|
| overall | – | – |
| valid JSON | – | – |
| seconds / judgment | – | – |

## How to run

Everything heavy runs in Google Colab: open [`notebooks/teerpu_colab.ipynb`](notebooks/teerpu_colab.ipynb).
It works in two sessions, with hand-checking in between, and saves progress to Google Drive.

```bash
pip install -e ".[dev]"
pytest -q          # 63 tests
teerpu demo        # rules baseline on 4 synthetic sample judgments, no downloads

# the real pipeline (Colab, or any machine with a GPU for the LLM step)
pip install -e ".[data,llm]"
teerpu sample --per-court 150 --gold 100 --min-year 2015 --out data
teerpu extract --system rules --input data/gold_pool.jsonl --out results/preds-rules.jsonl
teerpu extract --system llm   --input data/gold_pool.jsonl --out results/preds-llm.jsonl
teerpu label-pack --input data/gold_pool.jsonl --preds results/preds-llm.jsonl --blind 0.2
#   -> check the judgments in labeling/label_tool.html, export gold.jsonl
teerpu evaluate --gold data/gold.jsonl --docs data/gold_pool.jsonl results/preds-*.jsonl
```

## The checking tool

[`labeling/label_tool.html`](labeling/label_tool.html) is one self-contained page: open it in a
browser, load the label pack, and check each judgment against a form.

- The judgment text sits beside the form. Clicking a field highlights where its value appears in the text.
- A **⚠ not found** warning appears when a value isn't in the judgment as written, so pre-filled
  answers get checked rather than accepted.
- **Blind judgments** (20%) start with an empty form. Comparing a system's score on blind versus
  pre-filled judgments shows whether seeing the model's answer biased the checking, which would
  otherwise flatter the model that did the pre-filling.
- Progress is saved in the browser; **Backup** / **Restore** move it between machines;
  **Export gold** writes the checked judgments.

## Design decisions

| Problem | Choice | Why |
|---|---|---|
| Which judgments? | Random sample with a fixed seed, per court, English only, 2015 onwards | A reproducible sample anyone can redraw; equal numbers per court so neither dominates |
| 2.5 GB source file | Stream it in batches with reservoir sampling | Memory stays small however big the file is |
| `court_name` is blank in every row of the mirror (all 1,457,934 in the test split) | Identify courts by eCourts code: `36_29` Telangana (88,401 judgments), `28_2` Andhra Pradesh (26,050) | Found on the first real run, when filtering by name matched nothing; the sampler now reports why rows are skipped and stops on an empty sample |
| OCR noise ("IN IN THE HIGH COURT", page numbers, broken words) | Cleaning before anything else | Both systems see the same clean text |
| Judgments longer than the model's input budget | Keep the first 60% and last 40% of a 24,000-character window | Parties, bench, case numbers and date are at the top; the final order is at the end. Statutes cited only in the middle can be missed, and the statute scores show it |
| A model to run on a free GPU | Qwen3-4B-Instruct-2507, greedy decoding | Small enough for a T4 without quantisation; greedy output is deterministic |
| Invalid JSON | Lenient parsing, schema validation, one retry quoting the exact error | Reliability is reported, not hidden: valid-JSON rate and retries are in the results |
| The same fact written many ways | Normalise before scoring: case numbers ("W.P. No.1 of 2024" = "WP 1/2024"), acts ("Cr.P.C." = "Code of Criminal Procedure"), names (titles, "rep. by…", "S/o…" removed) | Otherwise formatting differences count as errors |
| Official eCourts metadata is unreliable | Audit it against the hand-checked facts | How often the official decision date, case type and judge are wrong is a finding in itself |

## Data and privacy

Judgments come from the Hugging Face mirror
[`overthelex/indian-court-decisions`](https://huggingface.co/datasets/overthelex/indian-court-decisions)
(CC-BY-4.0) of Dattam Labs' Indian High Court Judgments on the
[AWS Open Data Registry](https://registry.opendata.aws/indian-high-court-judgments/), collected
from the eCourts judgments portal. Judgments are public records, but they name real litigants, so
sampled judgments, label packs and hand-checked records are kept **out of this repository** (see
`.gitignore`); only aggregate scores are published. The judgments in `tests/fixtures/` are
**fictional**, written for testing; any resemblance to real people is coincidental.

## Project layout

```
src/teerpu/
  schema.py     the record: fields, allowed values, validation
  sample.py     streaming per-court reservoir sample from the parquet mirror
  clean.py      OCR cleanup, head + tail windowing
  rules.py      regex baseline
  llm.py        prompt, lenient JSON parsing, validation + repair, Hugging Face generator
  normalize.py  case numbers, dates, names, acts and sections in comparable form
  evaluate.py   per-field scores, reliability, metadata audit, comparison table
  cli.py        teerpu sample | extract | label-pack | evaluate | demo
labeling/label_tool.html   the checking tool
notebooks/teerpu_colab.ipynb
tests/        63 tests, with 4 fictional judgments built around the hard cases
```

## Status and next steps

- [x] Pipeline, baseline, LLM extractor, evaluation, checking tool, tests
- [ ] Hand-check 100 judgments and publish the results table
- [ ] Error analysis: which fields fail and why
- [ ] Distil into a smaller model (fine-tune a 1–2B model on the larger model's output) and compare accuracy and speed

## License

MIT for the code. The judgment data stays under its source's CC-BY-4.0 terms.
