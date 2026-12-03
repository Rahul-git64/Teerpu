import pytest

from teerpu.evaluate import evaluate
from teerpu.llm import LLMExtractor, RulesAsExtractor, build_messages, parse_json, run
from teerpu.rules import RulesExtractor


# ---- rules baseline ---------------------------------------------------------------------------
def test_rules_get_every_field_on_the_samples(docs, gold):
    report = evaluate(gold, run(docs, RulesAsExtractor()))
    assert report["overall"] == 1.0, report["errors"]


def test_rules_skip_lower_court_and_earlier_case_numbers(doc_by_id):
    r = RulesExtractor()
    assert r.extract(doc_by_id["FIXTURE-AP-CRLP"]["text"]).case_numbers == ["CRIMINAL PETITION No. 4567 of 2022"]  # not C.C. 233
    assert r.extract(doc_by_id["FIXTURE-AP-WA"]["text"]).case_numbers == ["WRIT APPEAL No. 321 of 2021"]  # not the W.P. appealed
    assert r.extract(doc_by_id["FIXTURE-TS-BAIL"]["text"]).case_numbers == ["CRIMINAL PETITION No. 8910 OF 2024"]  # not Crime No.


def test_rules_prefer_the_decision_date_over_earlier_dates(doc_by_id):
    assert RulesExtractor().extract(doc_by_id["FIXTURE-AP-WA"]["text"]).decision_date == "2022-07-07"  # not "order dated 10.02.2021"


def test_rules_outcome_traps(doc_by_id):
    r = RulesExtractor()
    assert r.extract(doc_by_id["FIXTURE-TS-BAIL"]["text"]).outcome == "bail_granted"  # "petition is allowed" + "enlarged on bail"
    assert r.extract(doc_by_id["FIXTURE-TS-WP"]["text"]).outcome == "allowed"  # not "closed" from the misc-petitions line
    assert r.extract("... the Writ Petition is dismissed as withdrawn.").outcome == "withdrawn"


def test_rules_statute_lists():
    refs = RulesExtractor().extract("offences under Sections 420 and 406 of the Indian Penal Code, 1860 and "
                                    "Section 13(1)(e) of the Prevention of Corruption Act, 1988").statutes
    assert [(s.act, s.section) for s in refs] == [("Indian Penal Code, 1860", "420"), ("Indian Penal Code, 1860", "406"),
                                                 ("Prevention of Corruption Act, 1988", "13(1)(e)")]


# ---- LLM wrapper (with a scripted fake model) ------------------------------------------------
GOOD = ('{"court":"Telangana HC","case_numbers":["W.P. No. 1 of 2024"],"case_type":"WP","decision_date":"2024-03-14",'
        '"judges":["A. B"],"petitioners":["X"],"respondents":["Y"],"statutes":[{"act":"Constitution of India","section":"226"}],'
        '"outcome":"allowed","relief_summary":"ok"}')
BAD = '{"court":"Telangana HC","decision_date":"14.03.2024","outcome":"won"}'


class FakeModel:
    name = "fake"

    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def generate(self, messages):
        self.calls.append(messages)
        return self.answers.pop(0)


@pytest.mark.parametrize("raw,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Here:\n```json\n{"a": "x } y", "b": [1,2,],}\n```', {"a": "x } y", "b": [1, 2]}),
    ('{"q": "he said \\"hi\\" {"}', {"q": 'he said "hi" {'}),
])
def test_parse_json_is_lenient(raw, expected):
    assert parse_json(raw) == expected


@pytest.mark.parametrize("raw", ["no json here", '{"a": [1, 2'])
def test_parse_json_rejects_unusable_answers(raw):
    with pytest.raises(ValueError):
        parse_json(raw)


def test_valid_answer_first_time():
    r = LLMExtractor(FakeModel([GOOD])).extract_one("d", "text")
    assert r.valid and r.attempts == 1 and r.prediction["outcome"] == "allowed"


def test_invalid_answer_is_repaired_with_the_exact_error():
    model = FakeModel([BAD, GOOD])
    r = LLMExtractor(model).extract_one("d", "text")
    assert r.valid and r.attempts == 2
    feedback = model.calls[1][-1]["content"]
    assert "decision_date" in feedback and "outcome" in feedback  # the model is told which fields failed


def test_unrepairable_answer_is_recorded_as_invalid():
    r = LLMExtractor(FakeModel([BAD, "still not json"])).extract_one("d", "text")
    assert not r.valid and r.attempts == 2 and r.error
    assert r.prediction["judges"] == [] and r.prediction["outcome"] is None


def test_prompt_trims_long_judgments():
    messages = build_messages("x" * 50_000, budget_chars=24_000)
    assert len(messages[1]["content"]) < 24_100 and "omitted" in messages[1]["content"]
    assert "bail_granted" in messages[0]["content"] and '"properties"' in messages[0]["content"]
