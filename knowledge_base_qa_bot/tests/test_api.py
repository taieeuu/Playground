import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
import app.main as main_module
from app.models import StrategyResult, Source


@pytest.fixture(autouse=True)
def reset_indexed():
    main_module._indexed = False
    yield
    main_module._indexed = False


@pytest.fixture
def client(monkeypatch):
    def _fail():
        raise FileNotFoundError("no index")
    monkeypatch.setattr("app.strategy_a.load_index", _fail)
    monkeypatch.setattr("app.strategy_b.load_index", _fail)
    with TestClient(main_module.app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_before_index_returns_409(client):
    resp = client.post("/chat", json={"query": "test"})
    assert resp.status_code == 409
    assert resp.json() == {"status": "not_indexed"}


def test_index_builds_both_strategies(client, monkeypatch):
    from app.models import IndexResponse
    fake_result = IndexResponse(files_indexed=3, markdown_sections=9, vector_chunks=12)
    monkeypatch.setattr("app.indexer.build_indexes", lambda: fake_result)
    monkeypatch.setattr("app.strategy_a.load_index", lambda: None)
    monkeypatch.setattr("app.strategy_b.load_index", lambda: None)

    resp = client.post("/index")
    assert resp.status_code == 200
    data = resp.json()
    assert data["files_indexed"] == 3
    assert data["markdown_sections"] == 9
    assert data["vector_chunks"] == 12


def test_chat_returns_both_strategies(client):
    main_module._indexed = True
    a_result = StrategyResult(
        answer="Refunds take 5-7 days.",
        grounded=True,
        confidence=2.5,
        sources=[Source(file="refund_policy.md", heading="Refund Timeline", anchor="refund-timeline")],
    )
    b_result = StrategyResult(
        answer="Refunds are processed in 5-7 business days.",
        grounded=True,
        confidence=0.91,
        sources=[Source(file="refund_policy.md", heading="Refund Timeline", anchor="refund-timeline")],
    )
    with (
        patch("app.strategy_a.query", AsyncMock(return_value=a_result)),
        patch("app.strategy_b.query", AsyncMock(return_value=b_result)),
    ):
        resp = client.post("/chat", json={"query": "How long do refunds take?"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "How long do refunds take?"
    assert data["markdown"]["grounded"] is True
    assert data["markdown"]["sources"][0]["anchor"] == "refund-timeline"
    assert data["vector"]["grounded"] is True
