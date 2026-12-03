"""Put extracted values into comparable form.

The same fact is written many ways in Indian judgments: "W.P. No.12345 of 2023" and
"WP 12345/2023"; "Cr.P.C.", "CrPC" and "Code of Criminal Procedure, 1973"; "The State of
Telangana, rep. by its Principal Secretary..." and "State of Telangana". Scoring without
normalising would count these as errors.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from typing import Optional, Tuple

# ---- case numbers ----------------------------------------------------------------------------
# Longest spellings first so "CRIMINAL PETITION" wins over "PETITION"-like fragments.
def _abbr(*letters: str) -> str:
    """'W', 'P' -> W.P. / W P / WP, ending either in a dot or before a non-letter."""
    body = r"\.?\s*".join(letters)
    return rf"{body}(?:\.|(?![A-Za-z]))"


CASE_TYPES = [
    ("CRLRC", r"CRIMINAL\s+REVISION\s+CASE|" + _abbr("CRL", "R", "C")),
    ("CRLA", r"CRIMINAL\s+APPEAL|" + _abbr("CRL", "A")),
    ("CRLP", r"CRIMINAL\s+PETITION|" + _abbr("CRL", "P")),
    ("CRP", r"CIVIL\s+REVISION\s+PETITION|" + _abbr("C", "R", "P")),
    ("CMA", r"CIVIL\s+MISCELLANEOUS\s+APPEAL|" + _abbr("C", "M", "A")),
    ("WA", r"WRIT\s+APPEAL|" + _abbr("W", "A")),
    ("WP", r"WRIT\s+PETITION(?:\s*\(\s*PIL\s*\))?|" + _abbr("W", "P") + r"(?:\s*\(\s*PIL\s*\))?"),
    ("SA", r"SECOND\s+APPEAL|" + _abbr("S", "A")),
    ("AS", r"APPEAL\s+SUIT|" + _abbr("A", "S")),
    ("CC", r"CALENDAR\s+CASE|" + _abbr("C", "C")),
]
_TYPE_ALT = "|".join(f"(?P<{name}>{pat})" for name, pat in CASE_TYPES)
CASE_NO_RE = re.compile(
    rf"(?<![A-Za-z])(?:{_TYPE_ALT})\s*(?:\(\s*[A-Z]+\s*\)\s*)?(?:Nos?\.?|Numbers?)?\s*(?P<num>\d{{1,6}})\s*(?:of|/)\s*(?P<year>(?:19|20)\d{{2}})",
    re.IGNORECASE,
)


def parse_case_number(text: str) -> Optional[Tuple[str, str, str]]:
    m = CASE_NO_RE.search(text or "")
    if not m:
        return None
    ctype = next(name for name, _ in CASE_TYPES if m.group(name))
    return ctype, str(int(m.group("num"))), m.group("year")


def norm_case_number(text: str) -> str:
    parsed = parse_case_number(text)
    if parsed:
        return f"{parsed[0]} {parsed[1]}/{parsed[2]}"
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def norm_case_type(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    t = text.strip().upper()
    for name, pat in CASE_TYPES:
        if t == name or re.fullmatch(pat, t, re.IGNORECASE):
            return name
    return re.sub(r"[^A-Z]", "", t) or None


# ---- dates ---------------------------------------------------------------------------------
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-]((?:19|20)\d{2})\b")
_ISO_DATE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
_WORD_DATE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?(" + "|".join(_MONTHS) + r"|"
    + "|".join(m[:3] for m in _MONTHS) + r")\.?,?\s+((?:19|20)\d{2})\b", re.IGNORECASE)


def parse_date(text: Optional[str]) -> Optional[str]:
    """First date in the text as YYYY-MM-DD. Indian judgments write day before month."""
    if not text:
        return None
    candidates = []
    for m in _ISO_DATE.finditer(text):
        candidates.append((m.start(), int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _NUMERIC_DATE.finditer(text):
        candidates.append((m.start(), int(m.group(3)), int(m.group(2)), int(m.group(1))))
    for m in _WORD_DATE.finditer(text):
        word = m.group(2).lower()
        month = _MONTHS.get(word) or next(v for k, v in _MONTHS.items() if k.startswith(word[:3]))
        candidates.append((m.start(), int(m.group(3)), month, int(m.group(1))))
    for _, y, mo, d in sorted(candidates):
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            continue
    return None


# ---- names ---------------------------------------------------------------------------------
_HONORIFICS = r"(?:the\s+)?(?:hon'?ble|honourable|honorable|justice|sri|shri|smt|kum|kumari|dr|mr|mrs|ms|m/s|messrs)\.?"
_HONORIFIC_RE = re.compile(rf"^(?:{_HONORIFICS}\s+)+", re.IGNORECASE)
# Everything after these is description, not the name: "rep. by...", "S/o...", "aged...", "R/o..."
_TAIL_RE = re.compile(r"(?:,\s*|\s+)(?:rep\.?\s+by|represented\s+by|s/o|d/o|w/o|r/o|aged|having\s+office)\b.*$",
                      re.IGNORECASE)
_ROLE_RE = re.compile(r"\.{2,}\s*(?:petitioners?|respondents?|appellants?|accused).*$", re.IGNORECASE)
_TRAILING_J = re.compile(r",?\s+(?:j|cj|acj)\.?$", re.IGNORECASE)


def norm_name(text: Optional[str]) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = _ROLE_RE.sub("", t)
    t = _TAIL_RE.sub("", t)
    t = re.sub(r"^\s*\d+\s*[.)]\s*", "", t)  # list numbering "1."
    t = _HONORIFIC_RE.sub("", t.strip())
    t = _TRAILING_J.sub("", t)
    t = re.sub(r"\bthe\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return " ".join(t.split())


def name_similarity(a: str, b: str) -> float:
    """Token overlap of normalised names (Jaccard). Initials count as tokens."""
    ta, tb = set(norm_name(a).split()), set(norm_name(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---- statutes ------------------------------------------------------------------------------
ACT_ALIASES = [
    ("crpc", r"code\s+of\s+criminal\s+procedure|cr\.?\s*p\.?\s*c\.?"),
    ("cpc", r"code\s+of\s+civil\s+procedure|c\.?\s*p\.?\s*c\.?"),
    ("ipc", r"indian\s+penal\s+code|i\.?\s*p\.?\s*c\.?"),
    ("bnss", r"bharatiya\s+nagarik\s+suraksha\s+sanhita|b\.?\s*n\.?\s*s\.?\s*s\.?"),
    ("bns", r"bharatiya\s+nyaya\s+sanhita|b\.?\s*n\.?\s*s\.?"),
    ("bsa", r"bharatiya\s+sakshya\s+adhiniyam|b\.?\s*s\.?\s*a\.?"),
    ("evidence", r"indian\s+evidence\s+act"),
    ("constitution", r"constitution(?:\s+of\s+india)?"),
    ("ndps", r"narcotic\s+drugs\s+and\s+psychotropic\s+substances\s+act|n\.?\s*d\.?\s*p\.?\s*s\.?(?:\s+act)?"),
    ("ni_act", r"negotiable\s+instruments\s+act|n\.?\s*i\.?\s+act"),
]


def norm_act(text: Optional[str]) -> str:
    t = (text or "").strip().lower()
    for key, pat in ACT_ALIASES:
        if re.fullmatch(rf"(?:the\s+)?(?:{pat})(?:\s*,?\s*(?:1[89]|20)\d{{2}})?(?:\s*\([^)]*\))?", t):
            return key
    t = re.sub(r"\([^)]*\)", " ", t)  # "(IPC)", "(Act 7 of 1905)"
    t = re.sub(r"\b(?:1[89]|20)\d{2}\b", " ", t)
    t = re.sub(r"\bthe\b", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def norm_section(text: Optional[str]) -> str:
    t = (text or "").lower()
    t = re.sub(r"\b(?:sections?|secs?|s|articles?|art|clauses?|rules?)\b\.?", " ", t)
    return re.sub(r"\s+", "", t)


def norm_statute(act: Optional[str], section: Optional[str]) -> Tuple[str, str]:
    return norm_act(act), norm_section(section)


# ---- outcome / court ------------------------------------------------------------------------
def norm_scalar(field: str, value) -> Optional[str]:
    if value in (None, ""):
        return None
    if field == "decision_date":
        return parse_date(str(value))
    if field == "case_type":
        return norm_case_type(str(value))
    return str(value).strip().lower()


def parse_meta_date(value: Optional[str]) -> Optional[str]:
    """Official metadata dates come in several formats; parse what we can."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date().isoformat()
    except ValueError:
        return parse_date(str(value))
