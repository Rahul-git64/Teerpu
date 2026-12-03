import pytest

from teerpu.clean import clean_text, head_tail
from teerpu.normalize import (name_similarity, norm_act, norm_case_number, norm_case_type, norm_name,
                              norm_section, parse_date, parse_meta_date)


# ---- cleaning -------------------------------------------------------------------------------
def test_clean_removes_ocr_artifacts():
    raw = "IN IN IN THE HIGH COURT\n- 2 -\nPage 3 of 10\nthe peti-\ntioner   submits\n\n\n\nthat had had effect"
    assert clean_text(raw) == "IN THE HIGH COURT\nthe petitioner submits\n\nthat had had effect"


def test_head_tail_keeps_both_ends_within_budget():
    text = "HEADER\n" + "\n".join(f"para {i} " + "x" * 80 for i in range(400)) + "\nIn the result, allowed."
    out = head_tail(text, 4000)
    assert len(out) <= 4000 and out.startswith("HEADER") and out.endswith("In the result, allowed.")
    assert "middle of the judgment omitted" in out
    assert head_tail("short", 4000) == "short"


# ---- case numbers -----------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("W.P. No.12345 of 2023", "WP 12345/2023"),
    ("WRIT PETITION No.12345 of 2023", "WP 12345/2023"),
    ("WP 12345/2023", "WP 12345/2023"),
    ("W.P.(PIL) No. 55 of 2020", "WP 55/2020"),
    ("Crl.P.No.4567 of 2022", "CRLP 4567/2022"),
    ("CRIMINAL PETITION No. 8910 OF 2024", "CRLP 8910/2024"),
    ("W.A.No.321 of 2021", "WA 321/2021"),
    ("CRL.R.C. No.12/2019", "CRLRC 12/2019"),
])
def test_case_numbers_normalise_to_one_form(raw, expected):
    assert norm_case_number(raw) == expected


def test_non_case_numbers_are_not_parsed():
    assert norm_case_number("Crime No. 145 of 2024") == "crimeno145of2024"
    assert norm_case_number("WAS No. 5 of 2020") == "wasno5of2020"  # "AS" inside a word


def test_case_type():
    assert [norm_case_type(t) for t in ("W.P.", "Crl.P", "Writ Petition", "WA", None)] == ["WP", "CRLP", "WP", "WA", None]


# ---- dates ------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("14.03.2024", "2024-03-14"), ("21-11-2023", "2023-11-21"), ("02/09/2024", "2024-09-02"),
    ("2022-07-07", "2022-07-07"), ("14th March, 2024", "2024-03-14"), ("7 July 2022", "2022-07-07"),
    ("31.02.2024 or 01.03.2024", "2024-03-01"), ("no date", None),
])
def test_dates_are_day_first(raw, expected):
    assert parse_date(raw) == expected


def test_meta_dates():
    assert parse_meta_date("2023-11-12T00:00:00") == "2023-11-12"
    assert parse_meta_date("12-11-2023") == "2023-11-12"
    assert parse_meta_date(None) is None


# ---- names --------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("THE HON'BLE SRI JUSTICE K. VENKATA RAMANA", "k venkata ramana"),
    ("K. VENKATA RAMANA, J", "k venkata ramana"),
    ("The State of Telangana, rep. by its Principal Secretary, Revenue", "state of telangana"),
    ("1. Gadde Ravi Kumar, S/o. Venkateswarlu, aged 45 years", "gadde ravi kumar"),
    ("Kolli Suresh ...Respondents", "kolli suresh"),
])
def test_names_lose_titles_and_descriptions(raw, expected):
    assert norm_name(raw) == expected


def test_name_similarity():
    assert name_similarity("The State of Telangana", "State of Telangana, rep. by Public Prosecutor") == 1.0
    assert name_similarity("The District Collector, Krishna District", "The District Collector, Krishna District, Machilipatnam") >= 0.6
    assert name_similarity("State of Telangana", "State of Andhra Pradesh") < 0.6


# ---- statutes -----------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("Code of Criminal Procedure, 1973", "crpc"), ("Cr.P.C.", "crpc"), ("CrPC", "crpc"),
    ("Code of Criminal Procedure, 1973 (Cr.P.C.)", "crpc"),
    ("Indian Penal Code, 1860 (IPC)", "ipc"), ("IPC", "ipc"),
    ("Bharatiya Nagarik Suraksha Sanhita, 2023", "bnss"), ("BNSS", "bnss"), ("BNS", "bns"),
    ("Constitution of India", "constitution"), ("the Constitution", "constitution"),
    ("Andhra Pradesh Land Encroachment Act, 1905", "andhra pradesh land encroachment act"),
])
def test_act_aliases(raw, expected):
    assert norm_act(raw) == expected


def test_sections():
    assert [norm_section(s) for s in ("Section 318(4)", "Article 226", "13 (1) (e)", "Sec. 7")] == ["318(4)", "226", "13(1)(e)", "7"]
