"""HTTP contract for POST /evaluate (spec 4.2). The LLM is stubbed with golden extractions."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.snf import extractor
from tests.scenarios import EXPECTED, GOLDEN, load_doc

client = TestClient(app)


@pytest.fixture
def stub_llm(monkeypatch):
    def use(n):
        monkeypatch.setattr(extractor, "extract", lambda _t: GOLDEN[n].model_copy(deep=True))
    return use


@pytest.mark.parametrize("n", [1, 2, 3])
def test_evaluate_endpoint(stub_llm, n):
    stub_llm(n)
    r = client.post("/evaluate", json={"document": load_doc(n)})
    assert r.status_code == 200, r.text
    body = r.json()
    decision, c1, c2 = EXPECTED[n]
    assert body["decision"] == decision.value
    assert body["criteria"]["therapy"]["result"] == c1.value
    assert body["criteria"]["iv_antibiotics"]["result"] == c2.value
    assert body["as_of_date"] == "2026-09-28"
    assert {"model", "prompt_version", "rules_version"} <= body["meta"].keys()


def test_evaluate_custom_as_of(stub_llm):
    stub_llm(2)
    r = client.post("/evaluate", json={"document": load_doc(2), "as_of_date": "2026-11-01"})
    assert r.json()["decision"] == "DOES_NOT_QUALIFY"


@pytest.mark.parametrize("payload", [{"document": "   "}, {}, {"document": "x", "as_of_date": "not-a-date"}])
def test_evaluate_rejects_bad_input(payload):
    assert client.post("/evaluate", json=payload).status_code == 422
