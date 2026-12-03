"""Draw a reproducible random sample of Telangana and AP High Court judgments.

Source: the Hugging Face mirror (overthelex/indian-court-decisions, CC-BY-4.0) of Dattam
Labs' Indian High Court Judgments on AWS Open Data, originally from the eCourts portal. Its
`high_courts` test split is one 2.5 GB parquet file with about 1.46M judgments from all High
Courts. We stream it in batches and keep a fixed-size random sample per court (reservoir
sampling), so memory stays small whatever the file size.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from teerpu.clean import clean_text

REPO_ID = "overthelex/indian-court-decisions"
PARQUET_REVISION = "refs/convert/parquet"
SPLIT_FILE = "high_courts/{split}/0000.parquet"
COLUMNS = ["cnr", "court_code", "court_name", "title", "judge", "year", "decision_date", "case_type",
           "disposal_nature", "disposal_nature_normalized", "text_length", "full_text"]

_LATIN = re.compile(r"[A-Za-z]")
_LETTER = re.compile(r"[^\W\d_]")


# eCourts court codes (state code _ court code). In the parquet mirror `court_name` is blank
# for every row, so the code is what identifies the court.
COURT_CODES = {"36_29": "Telangana HC", "28_2": "Andhra Pradesh HC"}


def court_label(court_name: Optional[str], court_code: Optional[str] = None) -> Optional[str]:
    code = (court_code or "").strip().replace("~", "_")
    if code in COURT_CODES:
        return COURT_CODES[code]
    name = (court_name or "").lower()
    if "telangana" in name:
        return "Telangana HC"
    if "andhra" in name:
        return "Andhra Pradesh HC"
    return None


def latin_share(text: str, probe_chars: int = 5000) -> float:
    probe = text[:probe_chars]
    letters = len(_LETTER.findall(probe))
    return len(_LATIN.findall(probe)) / letters if letters else 0.0


def reservoir_by_court(records: Iterable[Dict], n_per_court: int, seed: int = 13, min_chars: int = 2000,
                       max_chars: int = 150_000, min_year: Optional[int] = None,
                       min_latin: float = 0.8, stats: Optional[Dict[str, int]] = None) -> Dict[str, List[Dict]]:
    """Uniform random sample of n_per_court eligible judgments per court, in one pass.

    `stats`, if given, counts why records were skipped, so an empty sample can be explained.
    """
    rng = random.Random(seed)
    seen: Dict[str, int] = {}
    keep: Dict[str, List[Dict]] = {}
    stats = stats if stats is not None else {}

    def skip(reason: str) -> None:
        stats[reason] = stats.get(reason, 0) + 1

    for rec in records:
        stats["rows_read"] = stats.get("rows_read", 0) + 1
        court = court_label(rec.get("court_name"), rec.get("court_code"))
        if court is None:
            skip("other_court")
            continue
        length = rec.get("text_length") or len(rec.get("full_text") or "")
        if not (min_chars <= length <= max_chars):
            skip("length_out_of_range")
            continue
        if min_year is not None and (rec.get("year") or 0) < min_year:
            skip("before_min_year")
            continue
        if latin_share(rec.get("full_text") or "") < min_latin:  # skip non-English judgments
            skip("not_english")
            continue
        stats["eligible"] = stats.get("eligible", 0) + 1
        i = seen.get(court, 0)
        seen[court] = i + 1
        bucket = keep.setdefault(court, [])
        if i < n_per_court:
            bucket.append(rec)
        else:
            j = rng.randint(0, i)
            if j < n_per_court:
                bucket[j] = rec
    return keep


def to_record(rec: Dict, court: str) -> Dict:
    """Our working format: cleaned text plus the official metadata, kept for comparison."""
    return {
        "id": rec.get("cnr"),
        "court": court,
        "court_name": rec.get("court_name") or None,
        "court_code": rec.get("court_code"),
        "title": rec.get("title"),
        "year": rec.get("year"),
        "meta": {k: rec.get(k) for k in ("judge", "decision_date", "case_type", "disposal_nature",
                                         "disposal_nature_normalized")},
        "text": clean_text(rec.get("full_text") or ""),
    }


def download_split(split: str = "test", cache_dir: Optional[str] = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO_ID, SPLIT_FILE.format(split=split), repo_type="dataset",
                           revision=PARQUET_REVISION, cache_dir=cache_dir)


def iter_parquet(path: str, batch_size: int = 2000) -> Iterator[Dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        yield from batch.to_pylist()


class EmptySampleError(RuntimeError):
    pass


def sample_judgments(path: str, n_per_court: int, seed: int = 13, stats: Optional[Dict[str, int]] = None,
                     **filters) -> List[Dict]:
    stats = stats if stats is not None else {}
    sample = reservoir_by_court(iter_parquet(path), n_per_court, seed=seed, stats=stats, **filters)
    if not any(sample.values()):
        raise EmptySampleError(f"no eligible judgments found; filter counts: {stats}")
    out = [to_record(r, court) for court, recs in sorted(sample.items()) for r in recs]
    random.Random(seed).shuffle(out)  # interleave courts
    return out


def split_pools(records: List[Dict], gold_size: int) -> Dict[str, List[Dict]]:
    """First `gold_size` records (already shuffled) become the hand-checked test set."""
    return {"gold": records[:gold_size], "dev": records[gold_size:]}


def write_jsonl(records: Iterable[Dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
