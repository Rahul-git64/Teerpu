"""Hand-written rules baseline: what regular expressions alone can extract.

It encodes how Telangana and AP High Court judgments are usually laid out: court and bench
in the header, parties between "Between:" and "...Respondent", the decision date after
"DATE OF JUDGMENT/ORDER", the result in the last paragraphs ("In the result, the petition is
allowed"). Its failures are informative: lower-court case numbers in the header, bail orders
phrased as "the petition is allowed", unusual layouts.
"""

from __future__ import annotations

import re
from typing import List, Optional

from teerpu.normalize import CASE_NO_RE, CASE_TYPES, parse_case_number, parse_date
from teerpu.schema import Judgment, StatuteRef

HEADER_CHARS = 2500
TAIL_CHARS = 2000

_JUDGE_RE = re.compile(
    r"HON(?:'|’)?BLE|HONOURABLE|HONORABLE", re.IGNORECASE)
_JUDGE_NAME_RE = re.compile(
    r"(?:HON(?:'|’)?BLE|HONOURABLE|HONORABLE)\s+(?:THE\s+)?(?:(?:SRI|SHRI|SMT|DR|MRS|MR|MS|KUM)\.?\s+)?"
    r"JUSTICE\s+([A-Z][A-Z.\s]*?[A-Z])(?=\s*(?:\n|$|AND\b|,|\)))")
# Strong cues name the decision date itself; a bare "dated" often refers to an earlier order
# ("against the order dated 10.02.2021"), so it is only a fallback.
_STRONG_DATE_CUE_RE = re.compile(
    r"(?:DATE\s+OF\s+(?:JUDGMENT|ORDER|DECISION)(?:\s+PRONOUNCED)?|JUDGMENT\s+DATED|ORDER\s+DATED\s*:|"
    r"PRONOUNCED\s+ON)\s*:?\s*([^\n]{6,40})", re.IGNORECASE)
_WEAK_DATE_CUE_RE = re.compile(r"\bDATED\s*:?\s*([^\n]{6,40})", re.IGNORECASE)
# Case numbers of earlier proceedings, mentioned in the header but not decided here.
_EARLIER_CASE_RE = re.compile(r"\(\s*(?:against|arising\s+(?:out\s+)?of|in|from)\b[^)]*\)", re.IGNORECASE)
_SECTION_LIST = r"(\d+[A-Z]?(?:\s*\(\s*\w+\s*\))*(?:\s*(?:,|and|&|/)\s*\d+[A-Z]?(?:\s*\(\s*\w+\s*\))*)*)"
_ACT_NAME = (r"((?:the\s+)?(?:Code\s+of\s+(?:Criminal|Civil)\s+Procedure|"
             r"(?:[A-Z][\w.'’-]*\s+(?:(?:of|and|for)\s+)?){0,8}?(?:Act|Code|Sanhita|Adhiniyam|Rules|Patent))"
             r"(?:\s*,\s*\d{4})?)")
_SECTION_OF_ACT_RE = re.compile(rf"\b(?:Sections?|Secs?\.|Rules?|Clauses?)\s+{_SECTION_LIST}\s+of\s+{_ACT_NAME}")
_SECTION_ABBR_RE = re.compile(rf"\b(?:Sections?|Secs?\.|u/s\.?)\s+{_SECTION_LIST}\s+(?:of\s+(?:the\s+)?)?"
                              r"(Cr\.?\s*P\.?\s*C\.?|I\.?\s*P\.?\s*C\.?|C\.?\s*P\.?\s*C\.?|BNSS|BNS|NDPS\s+Act|N\.?I\.?\s+Act)")
_ARTICLE_RE = re.compile(r"\bArticles?\s+(\d+[A-Z]?(?:\s*(?:,|and|&)\s*\d+[A-Z]?)*)\s+of\s+(?:the\s+)?Constitution",
                         re.IGNORECASE)
_SPLIT_SECTIONS = re.compile(r"\s*(?:,|and|&|/)\s*")

OUTCOME_RULES = [  # checked in order; first match wins
    ("withdrawn", r"dismissed\s+as\s+withdrawn|permitted\s+to\s+withdraw|withdrawn"),
    ("bail_granted", r"enlarged\s+on\s+bail|released\s+on\s+bail|granted\s+bail|bail\s+is\s+granted"),
    ("bail_rejected", r"bail\s+(?:petition\s+|application\s+)?is\s+(?:hereby\s+)?(?:dismissed|rejected)|"
                      r"not\s+inclined\s+to\s+grant\s+bail"),
    ("partly_allowed", r"partly\s+allowed|allowed\s+in\s+part|partly\s+set\s+aside"),
    ("remanded", r"remanded|remitted\s+back|remit\s+the\s+matter"),
    ("allowed", r"(?:is|are|stands?)\s+(?:accordingly\s+|hereby\s+)?allowed"),
    ("dismissed", r"(?:is|are|stands?)\s+(?:accordingly\s+|hereby\s+)?dismissed|same\s+is\s+(?:accordingly\s+)?dismissed"),
    ("disposed", r"disposed\s+of|(?:is|are)\s+(?:accordingly\s+)?closed|infructuous"),
]


def _court(header: str) -> Optional[str]:
    h = header.upper()
    if "TELANGANA" in h:
        return "Telangana HC"
    if "ANDHRA PRADESH" in h:
        return "Andhra Pradesh HC"
    return None


_BODY_START_RE = re.compile(r"^\s*(?:COMMON\s+)?(?:ORDER|JUDGMENT|JUDGEMENT)\s*(?::|\(|$)", re.MULTILINE)


def _cause_title(header: str) -> str:
    """The part before the body starts ("ORDER:" / "JUDGMENT:"); fall back to the first 1,500 chars."""
    m = _BODY_START_RE.search(header)
    return header[:m.start()] if m and m.start() > 100 else header[:1500]


def _case_numbers(header: str) -> List[str]:
    seen, out = set(), []
    header = _EARLIER_CASE_RE.sub(" ", _cause_title(header))
    for m in CASE_NO_RE.finditer(header):
        key = parse_case_number(m.group(0))
        if key and key[0] != "CC" and key not in seen:  # CC = lower-court calendar case
            seen.add(key)
            out.append(" ".join(m.group(0).split()))
    return out


def _judges(header: str) -> List[str]:
    names = []
    for m in _JUDGE_NAME_RE.finditer(header):
        name = " ".join(m.group(1).split()).title()
        if name not in names:
            names.append(name)
    return names


def _decision_date(text: str) -> Optional[str]:
    header = _EARLIER_CASE_RE.sub(" ", text[:HEADER_CHARS])
    passes = [(_STRONG_DATE_CUE_RE, header),
              (re.compile(r"Date\s*:\s*([^\n]{6,30})", re.IGNORECASE), text[-600:]),  # signature block
              (_WEAK_DATE_CUE_RE, header)]
    for pattern, region in passes:
        for m in pattern.finditer(region):
            d = parse_date(m.group(1))
            if d:
                return d
    return None


def _party_block(header: str, start_pat: str, end_pat: str) -> List[str]:
    m = re.search(rf"{start_pat}(.*?){end_pat}", header, re.IGNORECASE | re.DOTALL)
    if not m:
        return []
    block = m.group(1).strip()
    items = re.split(r"\n\s*\d+\s*[.)]\s*", "\n" + block)
    names = []
    for item in items:
        item = " ".join(item.split())
        if not item:
            continue
        # name = text before the first description marker
        name = re.split(r",\s*(?:rep\.?\s+by|represented|S/o|D/o|W/o|R/o|aged)|\s+(?:S/o|D/o|W/o)\b", item,
                        flags=re.IGNORECASE)[0].strip(" .,")
        name = re.sub(r"\s+and\s+(?:\w+\s+)?others?$", "", name, flags=re.IGNORECASE)
        if name:
            names.append(name)
    return names


def _parties(header: str):
    petitioners = _party_block(header, r"Between\s*:?", r"\.{2,}\s*(?:Petitioners?|Appellants?)")
    respondents = _party_block(header, r"(?:Petitioners?|Appellants?)[^\n]*\n\s*(?:AND|And|VERSUS|Versus|VS\.?)\s*:?",
                               r"\.{2,}\s*Respondents?")
    return petitioners, respondents


def _statutes(text: str) -> List[StatuteRef]:
    refs, seen = [], set()

    def add(act: str, sections: str):
        for sec in _SPLIT_SECTIONS.split(sections):
            sec = re.sub(r"\s+", "", sec)
            act_clean = " ".join(act.split()).strip(" ,")
            key = (act_clean.lower(), sec)
            if sec and key not in seen:
                seen.add(key)
                refs.append(StatuteRef(act=act_clean, section=sec))

    for m in _SECTION_OF_ACT_RE.finditer(text):
        add(re.sub(r"^the\s+", "", m.group(2), flags=re.IGNORECASE), m.group(1))
    for m in _SECTION_ABBR_RE.finditer(text):
        add(m.group(2), m.group(1))
    for m in _ARTICLE_RE.finditer(text):
        add("Constitution of India", m.group(1))
    return refs


def _outcome(tail: str) -> Optional[str]:
    t = " ".join(tail.split())
    # Skip the boilerplate about *other* pending petitions, which says "closed".
    t = re.sub(r"miscellaneous\s+(?:petitions|applications)[^.]*\.", " ", t, flags=re.IGNORECASE)
    for label, pat in OUTCOME_RULES:
        if re.search(pat, t, re.IGNORECASE):
            return label
    return None


class RulesExtractor:
    name = "rules"

    def extract(self, text: str) -> Judgment:
        header, tail = text[:HEADER_CHARS], text[-TAIL_CHARS:]
        case_numbers = _case_numbers(header)
        first = parse_case_number(case_numbers[0]) if case_numbers else None
        petitioners, respondents = _parties(header)
        return Judgment(
            court=_court(header),
            case_numbers=case_numbers,
            case_type=first[0] if first else None,
            decision_date=_decision_date(text),
            judges=_judges(header),
            petitioners=petitioners,
            respondents=respondents,
            statutes=_statutes(text),
            outcome=_outcome(tail),
            relief_summary=None,
        )


__all__ = ["RulesExtractor", "CASE_TYPES"]
