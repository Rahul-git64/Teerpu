"""Score extractions against hand-checked ("gold") records, field by field.

- Single-value fields (court, case type, decision date, outcome): accuracy after normalising.
  Both empty counts as correct, so a system isn't rewarded for guessing where nothing is stated.
- List fields (case numbers, judges, parties, statutes): precision, recall and F1 over items,
  pooled across judgments. Items match one-to-one: case numbers and statutes after
  normalising, names when their words overlap enough (Jaccard >= 0.6), which tolerates
  "State of Telangana" vs "The State of Telangana, rep. by its Principal Secretary".
- Reliability: share of judgments with schema-valid output, retries needed, seconds per judgment.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from teerpu.normalize import (name_similarity, norm_case_number, norm_name, norm_scalar, norm_statute,
                              parse_meta_date)
from teerpu.schema import LIST_FIELDS, SCALAR_FIELDS

NAME_THRESHOLD = 0.6


def _items(field: str, values) -> List:
    values = values or []
    if field == "statutes":
        out = []
        for v in values:
            if isinstance(v, dict):
                out.append(norm_statute(v.get("act"), v.get("section")))
        return out
    if field == "case_numbers":
        return [norm_case_number(v) for v in values]
    return [v for v in values if norm_name(v)]


def _match(field: str) -> Callable:
    if field in ("judges", "petitioners", "respondents"):
        return lambda g, p: name_similarity(g, p) >= NAME_THRESHOLD
    return lambda g, p: g == p


def match_lists(field: str, gold, pred) -> Tuple[int, int, int, List, List]:
    """Greedy one-to-one matching. Returns tp, fp, fn, missed gold items, extra predicted items."""
    g_items, p_items = _items(field, gold), _items(field, pred)
    same = _match(field)
    used = set()
    tp = 0
    missed = []
    for g in g_items:
        hit = next((i for i, p in enumerate(p_items) if i not in used and same(g, p)), None)
        if hit is None:
            missed.append(g)
        else:
            used.add(hit)
            tp += 1
    extra = [p for i, p in enumerate(p_items) if i not in used]
    return tp, len(extra), len(missed), missed, extra


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate(gold: Iterable[Dict], results: Iterable[Dict], subset: Optional[Callable[[Dict], bool]] = None) -> Dict:
    """gold: records with an "id" and the schema fields. results: outputs of llm.run()."""
    gold_by_id = {g["id"]: g for g in gold if subset is None or subset(g)}
    res_by_id = {r["id"]: r for r in results}
    missing = [i for i in gold_by_id if i not in res_by_id]

    scalar_ok: Dict[str, int] = defaultdict(int)
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    errors: List[Dict] = []
    seconds, attempts, valid = [], [], 0

    for doc_id, g in gold_by_id.items():
        r = res_by_id.get(doc_id)
        pred = (r or {}).get("prediction") or {}
        if r:
            valid += bool(r.get("valid"))
            seconds.append(r.get("seconds") or 0.0)
            attempts.append(r.get("attempts") or 1)
        for f in SCALAR_FIELDS:
            gv, pv = norm_scalar(f, g.get(f)), norm_scalar(f, pred.get(f))
            if gv == pv:
                scalar_ok[f] += 1
            else:
                errors.append({"id": doc_id, "field": f, "gold": g.get(f), "pred": pred.get(f)})
        for f in LIST_FIELDS:
            tp, fp, fn, missed, extra = match_lists(f, g.get(f), pred.get(f))
            c = counts[f]
            c[0] += tp
            c[1] += fp
            c[2] += fn
            if missed or extra:
                errors.append({"id": doc_id, "field": f, "missed": missed, "extra": extra})

    n = len(gold_by_id)
    fields = {f: {"accuracy": round(scalar_ok[f] / n, 4) if n else 0.0} for f in SCALAR_FIELDS}
    fields.update({f: prf(*counts[f]) for f in LIST_FIELDS})
    headline = [fields[f]["accuracy"] for f in SCALAR_FIELDS] + [fields[f]["f1"] for f in LIST_FIELDS]
    return {
        "documents": n,
        "missing_predictions": missing,
        "fields": fields,
        "overall": round(sum(headline) / len(headline), 4) if headline else 0.0,
        "valid_rate": round(valid / n, 4) if n else 0.0,
        "mean_attempts": round(statistics.mean(attempts), 3) if attempts else None,
        "seconds_mean": round(statistics.mean(seconds), 3) if seconds else None,
        "seconds_p95": round(sorted(seconds)[max(0, int(len(seconds) * 0.95) - 1)], 3) if seconds else None,
        "errors": errors,
    }


def metadata_agreement(gold: Iterable[Dict], docs: Iterable[Dict]) -> Dict:
    """How often the official eCourts metadata agrees with the hand-checked facts."""
    docs_by_id = {d["id"]: d for d in docs}
    stats = {"decision_date": [0, 0], "case_type": [0, 0], "judge": [0, 0]}
    disagreements = []
    for g in gold:
        meta = (docs_by_id.get(g["id"]) or {}).get("meta") or {}
        if meta.get("decision_date") and g.get("decision_date"):
            ok = parse_meta_date(meta["decision_date"]) == g["decision_date"]
            stats["decision_date"][0] += ok
            stats["decision_date"][1] += 1
            if not ok:
                disagreements.append({"id": g["id"], "field": "decision_date", "meta": meta["decision_date"],
                                      "judgment_says": g["decision_date"]})
        if meta.get("case_type") and g.get("case_type"):
            ok = norm_scalar("case_type", meta["case_type"]) == norm_scalar("case_type", g["case_type"])
            stats["case_type"][0] += ok
            stats["case_type"][1] += 1
        if meta.get("judge") and g.get("judges"):
            ok = any(name_similarity(meta["judge"], j) >= NAME_THRESHOLD for j in g["judges"])
            stats["judge"][0] += ok
            stats["judge"][1] += 1
    return {
        "agreement": {k: {"agree": a, "checked": n, "rate": round(a / n, 4) if n else None}
                      for k, (a, n) in stats.items()},
        "disagreements": disagreements,
    }


def table(reports: Dict[str, Dict]) -> str:
    """Markdown comparison: one column per system."""
    names = list(reports)
    rows = ["| Field | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for f in SCALAR_FIELDS:
        rows.append(f"| {f} (accuracy) | " + " | ".join(f"{reports[n]['fields'][f]['accuracy']:.3f}" for n in names) + " |")
    for f in LIST_FIELDS:
        rows.append(f"| {f} (F1) | " + " | ".join(f"{reports[n]['fields'][f]['f1']:.3f}" for n in names) + " |")
    rows.append("| **overall** | " + " | ".join(f"**{reports[n]['overall']:.3f}**" for n in names) + " |")
    rows.append("| valid JSON | " + " | ".join(f"{reports[n]['valid_rate']:.0%}" for n in names) + " |")
    rows.append("| seconds / judgment | " + " | ".join(
        f"{reports[n]['seconds_mean']:.2f}" if reports[n]["seconds_mean"] is not None else "–" for n in names) + " |")
    return "\n".join(rows)
