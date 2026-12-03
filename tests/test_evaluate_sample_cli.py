import copy
import json

from click.testing import CliRunner

from teerpu.cli import main
from teerpu.evaluate import evaluate, match_lists, metadata_agreement, table
from teerpu.sample import latin_share, reservoir_by_court, split_pools, to_record


def _as_results(records, valid=True):
    return [{"id": r["id"], "system": "t", "prediction": r, "valid": valid, "attempts": 1, "seconds": 0.5} for r in records]


# ---- evaluation -------------------------------------------------------------------------------
def test_perfect_predictions_score_one(gold):
    rep = evaluate(gold, _as_results(gold))
    assert rep["overall"] == 1.0 and rep["valid_rate"] == 1.0 and rep["errors"] == []


def test_errors_are_counted_per_field(gold):
    pred = copy.deepcopy(gold)
    pred[0]["decision_date"] = "2024-03-15"                      # wrong date
    pred[1]["case_numbers"].append("C.C. No. 233 of 2021")        # extra (lower-court) case number
    pred[3]["judges"] = ["A. Raghavendra Rao"]                    # missed one of two judges
    pred[2]["statutes"][0] = {"act": "BNSS", "section": "Section 483"}  # same statute, other spelling: still right
    rep = evaluate(gold, _as_results(pred))
    f = rep["fields"]
    assert f["decision_date"]["accuracy"] == 0.75
    assert f["case_numbers"]["fp"] == 1 and f["case_numbers"]["precision"] < 1 and f["case_numbers"]["recall"] == 1
    assert f["judges"]["fn"] == 1 and f["judges"]["recall"] < 1
    assert f["statutes"]["f1"] == 1.0


def test_name_matching_tolerates_descriptions_but_not_other_names():
    tp, fp, fn, _, _ = match_lists("respondents", ["The State of Telangana"],
                                   ["State of Telangana, rep. by its Principal Secretary"])
    assert (tp, fp, fn) == (1, 0, 0)
    tp, fp, fn, _, _ = match_lists("respondents", ["The State of Telangana"], ["The State of Andhra Pradesh"])
    assert (tp, fp, fn) == (0, 1, 1)


def test_missing_and_invalid_predictions_count_against_a_system(gold):
    rep = evaluate(gold, _as_results(gold[:2]) + _as_results([{**g, "judges": []} for g in gold[2:]], valid=False))
    assert rep["valid_rate"] == 0.5 and rep["fields"]["judges"]["recall"] < 1


def test_metadata_disagreement_is_found(gold, docs):
    m = metadata_agreement(gold, docs)
    assert m["agreement"]["decision_date"] == {"agree": 3, "checked": 4, "rate": 0.75}
    assert m["disagreements"][0]["id"] == "FIXTURE-AP-CRLP"  # metadata 2023-11-12, judgment 21-11-2023


def test_table_lists_every_field(gold):
    md = table({"a": evaluate(gold, _as_results(gold))})
    assert "| statutes (F1) | 1.000 |" in md and "| valid JSON | 100% |" in md


# ---- sampling ---------------------------------------------------------------------------------
def _rec(i, court="High Court for State of Telangana", year=2020, text=None):
    text = text or ("IN THE HIGH COURT judgment text " * 100)
    return {"cnr": f"C{i}", "court_name": court, "year": year, "full_text": text, "text_length": len(text)}


def test_reservoir_sampling_filters_and_caps():
    recs = ([_rec(i) for i in range(50)] + [_rec(100 + i, "High Court of Andhra Pradesh") for i in range(5)]
            + [_rec(200, "Madras High Court"), _rec(201, year=2001), _rec(202, text="short"),
               _rec(203, text="తెలుగు తీర్పు పాఠం " * 300)])
    out = reservoir_by_court(recs, 10, seed=1, min_year=2015)
    assert len(out["Telangana HC"]) == 10 and len(out["Andhra Pradesh HC"]) == 5 and "Madras" not in str(out.keys())
    ids = {r["cnr"] for v in out.values() for r in v}
    assert not ids & {"C200", "C201", "C202", "C203"}  # other court, too old, too short, not English
    assert out == reservoir_by_court(recs, 10, seed=1, min_year=2015)  # reproducible


def test_records_are_cleaned_and_split():
    rec = to_record({**_rec(1), "full_text": "IN IN THE HIGH COURT\n- 2 -\ntext", "judge": "X"}, "Telangana HC")
    assert rec["text"] == "IN THE HIGH COURT\ntext" and rec["meta"]["judge"] == "X"
    pools = split_pools([{"id": i} for i in range(5)], 3)
    assert len(pools["gold"]) == 3 and len(pools["dev"]) == 2
    assert latin_share("abc def") == 1.0 and latin_share("తెలుగు") == 0.0


# ---- command line, end to end -----------------------------------------------------------------
def test_cli_extract_pack_evaluate(tmp_path):
    from conftest import FIXTURES

    runner = CliRunner()
    preds = tmp_path / "preds.jsonl"
    r = runner.invoke(main, ["extract", "--system", "rules", "--input", str(FIXTURES / "judgments.jsonl"), "--out", str(preds)])
    assert r.exit_code == 0, r.output
    pack = tmp_path / "pack.jsonl"
    r = runner.invoke(main, ["label-pack", "--input", str(FIXTURES / "judgments.jsonl"), "--preds", str(preds),
                             "--blind", "0.5", "--out", str(pack)])
    assert r.exit_code == 0 and "(2 blind, 0 with invalid model output)" in r.output
    items = [json.loads(l) for l in pack.read_text(encoding="utf-8").splitlines()]
    assert all((it["prefill"] is None) == it["blind"] for it in items)
    r = runner.invoke(main, ["evaluate", "--gold", str(FIXTURES / "gold.jsonl"), "--docs", str(FIXTURES / "judgments.jsonl"),
                             "--out", str(tmp_path / "res"), str(preds)])
    assert r.exit_code == 0, r.output
    assert "**1.000**" in r.output and "decision_date: agrees in 3/4" in r.output
    assert json.loads((tmp_path / "res" / "report.json").read_text())["systems"]["rules"]["overall"] == 1.0


def test_empty_sample_explains_itself(tmp_path, monkeypatch):
    import pytest

    from teerpu import sample as smp

    monkeypatch.setattr(smp, "iter_parquet", lambda path: iter([_rec(1, "Madras High Court"), _rec(2, year=2001)]))
    stats = {}
    with pytest.raises(smp.EmptySampleError, match="other_court"):
        smp.sample_judgments("x.parquet", 5, min_year=2015, stats=stats)
    assert stats == {"rows_read": 2, "other_court": 1, "before_min_year": 1}


def test_extract_refuses_empty_input(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    r = CliRunner().invoke(main, ["extract", "--system", "rules", "--input", str(empty), "--out", str(tmp_path / "o.jsonl")])
    assert r.exit_code != 0 and "has no judgments" in r.output


def test_courts_are_found_by_code_when_names_are_blank():
    from teerpu.sample import court_label

    # The parquet mirror leaves court_name empty on every row; only court_code identifies the court.
    assert court_label("", "36_29") == "Telangana HC"
    assert court_label("", "28_2") == "Andhra Pradesh HC"
    assert court_label(None, "36~29") == "Telangana HC"
    assert court_label("", "33_10") is None
    assert court_label("High Court for State of Telangana", None) == "Telangana HC"
    recs = [{**_rec(i, court=""), "court_code": "36_29"} for i in range(3)] + [{**_rec(9, court=""), "court_code": "33_10"}]
    out = reservoir_by_court(recs, 5)
    assert len(out["Telangana HC"]) == 3 and set(out) == {"Telangana HC"}


def test_label_pack_flags_invalid_model_output(tmp_path):
    from conftest import FIXTURES

    docs = FIXTURES / "judgments.jsonl"
    preds = tmp_path / "preds.jsonl"
    rows = [json.loads(l) for l in docs.read_text(encoding="utf-8").splitlines()]
    preds.write_text("".join(json.dumps({"id": r["id"], "system": "llm:x", "valid": i != 0,
                                         "prediction": {"judges": ["A"]}}) + "\n" for i, r in enumerate(rows)))
    out = tmp_path / "pack.jsonl"
    r = CliRunner().invoke(main, ["label-pack", "--input", str(docs), "--preds", str(preds), "--blind", "0", "--out", str(out)])
    assert r.exit_code == 0 and "1 with invalid model output" in r.output
    items = {json.loads(l)["id"]: json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()}
    first = items[rows[0]["id"]]
    assert first["prefill"] is None and first["prefill_failed"] and not first["blind"]
    assert all(not it["prefill_failed"] and it["prefill"] for k, it in items.items() if k != rows[0]["id"])
