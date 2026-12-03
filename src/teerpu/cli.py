"""teerpu sample | extract | label-pack | evaluate"""

from __future__ import annotations

import json
import random
from pathlib import Path

import click

from teerpu.sample import read_jsonl, write_jsonl


@click.group()
def main() -> None:
    """Structured fields from Telangana and Andhra Pradesh High Court judgments."""


@main.command()
@click.option("--split", default="test", show_default=True, help="dataset split to sample from")
@click.option("--parquet", "parquet_path", help="use a local parquet file instead of downloading")
@click.option("--per-court", default=150, show_default=True, help="judgments to sample per High Court")
@click.option("--gold", "gold_size", default=100, show_default=True, help="how many go to the hand-checked set")
@click.option("--min-year", default=2015, show_default=True)
@click.option("--seed", default=13, show_default=True)
@click.option("--out", "out_dir", default="data", show_default=True)
def sample(split, parquet_path, per_court, gold_size, min_year, seed, out_dir) -> None:
    """Draw a random sample of Telangana + AP judgments and split off the hand-check pool."""
    from teerpu.sample import download_split, sample_judgments, split_pools

    from teerpu.sample import EmptySampleError

    path = parquet_path or download_split(split)
    click.echo(f"reading {path}")
    stats: dict = {}
    try:
        records = sample_judgments(path, per_court, seed=seed, min_year=min_year, stats=stats)
    except EmptySampleError as exc:
        raise click.ClickException(str(exc))
    click.echo(f"filter counts: {stats}")
    pools = split_pools(records, gold_size)
    out = Path(out_dir)
    for name, recs in pools.items():
        n = write_jsonl(recs, out / f"{name}_pool.jsonl")
        by_court = {}
        for r in recs:
            by_court[r["court"]] = by_court.get(r["court"], 0) + 1
        click.echo(f"{name}_pool.jsonl: {n} judgments {by_court}")
    info = {"source": "huggingface.co/datasets/overthelex/indian-court-decisions (CC-BY-4.0), split " + split,
            "per_court": per_court, "gold_size": gold_size, "min_year": min_year, "seed": seed}
    (out / "sample_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


@main.command()
@click.option("--system", type=click.Choice(["rules", "llm"]), required=True)
@click.option("--input", "input_path", required=True, help="JSONL of judgments (from `teerpu sample`)")
@click.option("--out", "out_path", required=True)
@click.option("--model", default=None, help="HF model id (llm only)")
@click.option("--budget", default=24_000, show_default=True, help="max judgment characters shown to the LLM")
@click.option("--limit", type=int, default=None)
def extract(system, input_path, out_path, model, budget, limit) -> None:
    """Run an extractor over judgments and save predictions with timing and validity."""
    from teerpu.llm import DEFAULT_MODEL, HFGenerator, LLMExtractor, RulesAsExtractor, run

    docs = read_jsonl(input_path)[:limit]
    if not docs:
        raise click.ClickException(f"{input_path} has no judgments; check the output of `teerpu sample`")
    extractor = RulesAsExtractor() if system == "rules" else LLMExtractor(HFGenerator(model or DEFAULT_MODEL),
                                                                           budget_chars=budget)
    results = run(docs, extractor, progress=lambda i, n: click.echo(f"\r{i}/{n}", nl=(i == n)))
    write_jsonl(results, out_path)
    ok = sum(r["valid"] for r in results)
    click.echo(f"{extractor.name}: {ok}/{len(results)} valid -> {out_path}")


@main.command("label-pack")
@click.option("--input", "input_path", required=True, help="gold_pool.jsonl")
@click.option("--preds", "preds_path", help="predictions used to pre-fill the form (else empty)")
@click.option("--blind", "blind_share", default=0.2, show_default=True,
              help="share of judgments shown with an empty form, to measure pre-fill bias")
@click.option("--seed", default=13, show_default=True)
@click.option("--out", "out_path", default="labeling/label_pack.jsonl", show_default=True)
def label_pack(input_path, preds_path, blind_share, seed, out_path) -> None:
    """Bundle judgments + pre-filled answers for the checking tool (labeling/label_tool.html)."""
    docs = read_jsonl(input_path)
    preds = {r["id"]: r for r in read_jsonl(preds_path)} if preds_path else {}
    rng = random.Random(seed)
    blind_ids = set(rng.sample([d["id"] for d in docs], round(len(docs) * blind_share)))
    pack = []
    for d in docs:
        blind = d["id"] in blind_ids or d["id"] not in preds
        pred = preds.get(d["id"])
        # Invalid model output means an empty form. That is not a random "blind" item (invalid output
        # is likelier on hard judgments), so it is flagged separately and left out of the bias check.
        failed = not blind and not pred.get("valid", True)
        pack.append({"id": d["id"], "court_hint": d.get("court"), "title": d.get("title"), "text": d["text"],
                     "prefill": None if blind or failed else pred["prediction"],
                     "prefill_source": None if blind or failed else pred.get("system"),
                     "blind": blind, "prefill_failed": failed})
    write_jsonl(pack, out_path)
    click.echo(f"{len(pack)} judgments ({sum(p['blind'] for p in pack)} blind, "
               f"{sum(p['prefill_failed'] for p in pack)} with invalid model output) -> {out_path}")


@main.command()
@click.option("--gold", "gold_path", required=True, help="hand-checked records exported from the checking tool")
@click.option("--docs", "docs_path", help="gold_pool.jsonl, to compare against official metadata")
@click.option("--out", "out_dir", default="results", show_default=True)
@click.argument("pred_files", nargs=-1, required=True)
def evaluate(gold_path, docs_path, out_dir, pred_files) -> None:
    """Score prediction files against the hand-checked set and write a report."""
    from teerpu.evaluate import evaluate as score, metadata_agreement, table

    gold = read_jsonl(gold_path)
    reports, blind_split = {}, {}
    for path in pred_files:
        results = read_jsonl(path)
        name = results[0]["system"] if results else Path(path).stem
        reports[name] = score(gold, results)
        if any(g.get("blind") for g in gold):
            # Judgments whose pre-fill failed are in neither group: they were not chosen at random.
            blind_split[name] = {
                "blind": score(gold, results, subset=lambda g: g.get("blind"))["overall"],
                "prefilled": score(gold, results,
                                   subset=lambda g: not g.get("blind") and not g.get("prefill_failed"))["overall"],
            }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = table(reports)
    report = {"systems": reports, "blind_vs_prefilled": blind_split}
    if docs_path:
        report["metadata_agreement"] = metadata_agreement(gold, read_jsonl(docs_path))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(md + "\n", encoding="utf-8")
    click.echo(md)
    if blind_split:
        click.echo("\nOverall score on blind vs pre-filled judgments (a big gap suggests pre-fill bias):")
        for name, v in blind_split.items():
            click.echo(f"  {name}: blind {v['blind']:.3f} | pre-filled {v['prefilled']:.3f}")
    if docs_path:
        agree = report["metadata_agreement"]["agreement"]
        click.echo("\nOfficial eCourts metadata vs the judgments themselves:")
        for k, v in agree.items():
            if v["checked"]:
                click.echo(f"  {k}: agrees in {v['agree']}/{v['checked']} ({v['rate']:.0%})")


@main.command()
def demo() -> None:
    """Offline check: rules baseline on the bundled sample judgments, scored against their answers."""
    from teerpu.evaluate import evaluate as score, metadata_agreement, table
    from teerpu.llm import RulesAsExtractor, run

    fixtures = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
    if not fixtures.exists():
        raise click.ClickException("sample judgments not found; run from a source checkout")
    docs, gold = read_jsonl(fixtures / "judgments.jsonl"), read_jsonl(fixtures / "gold.jsonl")
    results = run(docs, RulesAsExtractor())
    click.echo(f"{len(docs)} synthetic sample judgments (tests/fixtures), rules baseline:\n")
    click.echo(table({"rules": score(gold, results)}))
    agree = metadata_agreement(gold, docs)["agreement"]["decision_date"]
    click.echo(f"\nOfficial metadata decision date agrees in {agree['agree']}/{agree['checked']} "
               "(one sample has a day/month swap on purpose)")


if __name__ == "__main__":
    main()
