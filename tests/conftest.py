import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture
def docs():
    from teerpu.sample import read_jsonl

    return read_jsonl(FIXTURES / "judgments.jsonl")


@pytest.fixture
def gold():
    from teerpu.sample import read_jsonl

    return read_jsonl(FIXTURES / "gold.jsonl")


@pytest.fixture
def doc_by_id(docs):
    return {d["id"]: d for d in docs}
