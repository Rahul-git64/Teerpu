"""Extract fields with an instruction-tuned LLM, with validation and one repair attempt.

The model sees the guidelines, the JSON schema and the (head + tail of the) judgment, and must
answer with one JSON object. Output is parsed leniently (code fences and surrounding text are
tolerated), then validated against the Pydantic schema. If validation fails, the model gets
one retry with the exact error. Every call records time, attempts and validity, so the report
can show reliability and speed, not just accuracy.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol

from pydantic import ValidationError

from teerpu.clean import head_tail
from teerpu.schema import OUTCOMES, Judgment, json_schema_text

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

GUIDELINES = f"""You extract facts from Indian High Court judgments (Telangana and Andhra Pradesh) into JSON.

Rules:
- Use only what the judgment states. If a field is not stated, use null (or [] for lists).
- court: "Telangana HC" or "Andhra Pradesh HC".
- case_numbers: only the case(s) decided in THIS judgment, as written (e.g. "W.P. No. 12345 of 2023").
  Do NOT include lower-court cases (C.C., O.S.), police crime numbers, or the earlier order being appealed.
- case_type: abbreviation of the main case type, e.g. WP, WA, CRLP, CRLA, CRP, CMA, AS, SA, CRLRC.
- decision_date: the date this judgment/order was pronounced, as YYYY-MM-DD. Indian dates are day-month-year.
- judges: names only, without "Hon'ble", "Sri", "Justice" or "J".
- petitioners / respondents: names only; drop addresses, ages, "S/o ...", "rep. by ...", and role labels like "...Petitioner".
  For petitions, appellants count as petitioners.
- statutes: every provision cited, one entry per section/article: {{"act": "...", "section": "..."}}.
  Write the act's name as in the judgment; "section" holds only the number, e.g. "438", "13(1)(e)", "226".
- outcome: one of {", ".join(OUTCOMES)}.
  A bail petition that is allowed is "bail_granted"; one that is dismissed is "bail_rejected".
  "Disposed of" with directions is "disposed". "Dismissed as withdrawn" is "withdrawn".
- relief_summary: one plain sentence on what the court ordered.
- Answer with the JSON object only. No explanation, no markdown."""


def build_messages(text: str, budget_chars: int = 24_000) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": GUIDELINES + "\n\nJSON schema:\n" + json_schema_text()},
        {"role": "user", "content": "Judgment:\n\n" + head_tail(text, budget_chars)},
    ]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def parse_json(raw: str) -> dict:
    """The first complete JSON object in the model's answer."""
    text = _FENCE.sub("", raw.strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return json.loads(_TRAILING_COMMA.sub(r"\1", candidate))
    raise ValueError("JSON object is not closed (answer cut off?)")


@dataclass
class ExtractionResult:
    id: str
    system: str
    prediction: Dict
    valid: bool
    attempts: int
    seconds: float
    error: Optional[str] = None
    raw: Optional[str] = None
    usage: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return self.__dict__.copy()


class Generator(Protocol):
    name: str

    def generate(self, messages: List[Dict[str, str]]) -> str: ...


class LLMExtractor:
    """Wraps any chat generator with prompting, parsing, validation and one repair attempt."""

    def __init__(self, generator: Generator, budget_chars: int = 24_000, max_attempts: int = 2):
        self.generator = generator
        self.name = f"llm:{generator.name}"
        self.budget_chars = budget_chars
        self.max_attempts = max_attempts

    def extract_one(self, doc_id: str, text: str) -> ExtractionResult:
        messages = build_messages(text, self.budget_chars)
        t0 = time.perf_counter()
        raw, error = "", None
        for attempt in range(1, self.max_attempts + 1):
            raw = self.generator.generate(messages)
            try:
                record = Judgment.model_validate(parse_json(raw))
                return ExtractionResult(doc_id, self.name, record.model_dump(), True, attempt,
                                        round(time.perf_counter() - t0, 3), raw=raw)
            except (ValueError, ValidationError) as exc:
                # ValidationError subclasses ValueError, so test it first to keep the field details.
                error = _short(exc) if isinstance(exc, ValidationError) else str(exc).splitlines()[0]
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That answer was not valid: {error}. "
                                                f"Reply again with only the corrected JSON object."},
                ]
        return ExtractionResult(doc_id, self.name, Judgment().model_dump(), False, self.max_attempts,
                                round(time.perf_counter() - t0, 3), error=error, raw=raw)


def _short(exc: ValidationError) -> str:
    parts = [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]]
    return "; ".join(parts)


class RulesAsExtractor:
    """Gives the rules baseline the same result format as the LLM."""

    def __init__(self):
        from teerpu.rules import RulesExtractor

        self._rules = RulesExtractor()
        self.name = "rules"

    def extract_one(self, doc_id: str, text: str) -> ExtractionResult:
        t0 = time.perf_counter()
        record = self._rules.extract(text)
        return ExtractionResult(doc_id, self.name, record.model_dump(), True, 1, round(time.perf_counter() - t0, 4))


class HFGenerator:
    """Greedy decoding with a Hugging Face chat model (deterministic: same input, same output)."""

    def __init__(self, model: str = DEFAULT_MODEL, max_new_tokens: int = 1024, dtype: str = "auto"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("needs transformers + torch: pip install -r requirements-colab.txt") from exc
        self.name = model.split("/")[-1]
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        if dtype == "auto" and torch.cuda.is_available():
            # T4-class GPUs lack native bfloat16; float16 is faster there.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        import transformers

        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in 4.56
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map="auto", **{dtype_kw: dtype})
        self.model.eval()
        self.last_usage: Dict = {}

    def generate(self, messages: List[Dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        new = out[0][inputs.input_ids.shape[1]:]
        self.last_usage = {"prompt_tokens": int(inputs.input_ids.shape[1]), "output_tokens": int(new.shape[0])}
        return self.tokenizer.decode(new, skip_special_tokens=True)


def run(records: List[Dict], extractor, progress: Optional[Callable[[int, int], None]] = None) -> List[Dict]:
    results = []
    for i, rec in enumerate(records, 1):
        res = extractor.extract_one(rec["id"], rec["text"])
        gen = getattr(extractor, "generator", None)
        if gen is not None and getattr(gen, "last_usage", None):
            res.usage = dict(gen.last_usage)
        results.append(res.to_dict())
        if progress:
            progress(i, len(records))
    return results
