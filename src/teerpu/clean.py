"""Clean OCR'd judgment text and fit long judgments into a model's input budget.

eCourts PDFs are OCR'd, so the text carries artifacts: repeated words at page tops ("IN IN IN
THE HIGH COURT"), page numbers and running headers on their own lines, words broken across
lines with hyphens, and runs of spaces.
"""

from __future__ import annotations

import re
import unicodedata

_REPEATED_WORD = re.compile(r"\b(\w+)(?:\s+\1\b){1,}", re.IGNORECASE)
_PAGE_LINE = re.compile(r"^\s*(?:page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?\s*(?:of\s+\d{1,4})?\s*$", re.IGNORECASE)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t ]+")
_BLANKS = re.compile(r"\n{3,}")
# Words that legitimately repeat in legal text ("that that" is rare; numbers repeat in tables).
_KEEP_REPEATS = {"had", "that", "is"}


def _dedupe(match: re.Match) -> str:
    word = match.group(1)
    return match.group(0) if word.lower() in _KEEP_REPEATS or word.isdigit() else word


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("​", "").replace("﻿", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = []
    for line in text.split("\n"):
        if _PAGE_LINE.match(line):
            continue
        line = _SPACES.sub(" ", line).strip()
        line = _REPEATED_WORD.sub(_dedupe, line)
        lines.append(line)
    return _BLANKS.sub("\n\n", "\n".join(lines)).strip()


def head_tail(text: str, budget_chars: int, head_share: float = 0.6) -> str:
    """Keep the start and end of a long judgment, drop the middle.

    The cause title, bench, parties, case numbers and date are at the top; the operative
    order ("In the result, the petition is allowed") is at the end. The middle is mostly
    arguments and precedent discussion. Statutes cited only in the middle can be lost, which
    the evaluation measures.
    """
    if len(text) <= budget_chars:
        return text
    marker = "\n\n[... middle of the judgment omitted ...]\n\n"
    room = budget_chars - len(marker)
    head = int(room * head_share)
    tail = room - head
    head_cut = text.rfind("\n", 0, head)
    head_cut = head_cut if head_cut > head * 0.8 else head
    tail_start = text.find("\n", len(text) - tail)
    tail_start = tail_start + 1 if 0 <= tail_start < len(text) - tail * 0.8 else len(text) - tail
    return text[:head_cut].rstrip() + marker + text[tail_start:].lstrip()
