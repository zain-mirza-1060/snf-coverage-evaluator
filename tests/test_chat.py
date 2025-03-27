"""Integration tests: these hit the real OpenAI API using the key in .env."""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.llm
def test_chat_calls_openai():
    r = client.post(
        "/chat",
        json={
            "message": "Reply with exactly the phrase: hello world",
            "system_prompt": "You are a test bot. Follow instructions exactly.",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"].strip()
    assert "hello world" in body["reply"].lower()
    assert body["model"]
