"""
End-to-end integration tests covering all 6 validation cases from the spec.
Uses real indexing/retrieval logic with mocked OpenAI calls so no API key is needed.

Validation cases (from prompt.md):
  1. GET /health → 200 {"status":"ok"}
  2. POST /chat before index → 409 {"status":"not_indexed"}
  3. POST /index → 200 {"files_indexed":3, "markdown_sections":N, "vector_chunks":K}
  4. POST /chat "How long do refunds take?" → markdown cites refund_policy.md#refund-timeline
  5. POST /chat "Can I change my email address?" → markdown cites account_help.md#change-email-address
  6. POST /chat "Which restaurants are nearby?" → both strategies return 無法確認
"""
import json
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

import app.main as main_module
import app.strategy_a as sa
import app.strategy_b as sb
from app.indexer import DOCS_DIR


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_indexed():
    main_module._indexed = False
    yield
    main_module._indexed = False


def _make_embeddings_mock(n_chunks: int) -> MagicMock:
    """Return a mock OpenAI embeddings response with n_chunks distinct unit vectors."""
    vecs = []
    for i in range(n_chunks):
        v = np.zeros(1536, dtype=np.float32)
        v[i % 1536] = 1.0      # each chunk gets a distinct unit vector
        vecs.append(v.tolist())
    mock = MagicMock()
    mock.data = [MagicMock(embedding=v) for v in vecs]
    return mock


def _make_query_emb_mock(chunk_index: int) -> MagicMock:
    """Return a query embedding that matches the chunk at chunk_index exactly."""
    v = np.zeros(1536, dtype=np.float32)
    v[chunk_index % 1536] = 1.0
    mock = MagicMock()
    mock.data = [MagicMock(embedding=v.tolist())]
    return mock


def _make_oos_query_emb_mock() -> MagicMock:
    """Return a query embedding orthogonal to all indexed chunks → cosine ≈ 0."""
    # Use a dimension far beyond the number of chunks we'll have
    v = np.zeros(1536, dtype=np.float32)
    v[1535] = 1.0
    mock = MagicMock()
    mock.data = [MagicMock(embedding=v.tolist())]
    return mock


def _llm_response(text: str) -> MagicMock:
    mock = MagicMock()
    mock.choices[0].message.content = text
    return mock


@pytest.fixture
def integrated_client(tmp_path, monkeypatch):
    """
    Build real .kb/ indexes (with mocked embeddings) using the actual docs/ files,
    then return a TestClient with both strategies loaded.
    """
    # Point KB paths to tmp_path so we don't write to the real .kb/
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")
    monkeypatch.setattr(sb, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(sb, "METADATA_FILE", tmp_path / "faiss_index" / "metadata.json")
    monkeypatch.setattr(sb, "FAISS_FILE", tmp_path / "faiss_index" / "index.faiss")

    # Build Strategy A index (no OpenAI needed)
    md_files = sorted(DOCS_DIR.glob("*.md"))
    assert len(md_files) == 3, f"Expected 3 docs, got {len(md_files)}: {md_files}"
    sections = sa.build_index(md_files)

    # Build Strategy B index (mock embeddings — one distinct unit vector per chunk)
    # First dry-run to count chunks
    from app.strategy_b import chunk_document
    all_chunks = []
    for f in md_files:
        all_chunks.extend(chunk_document(f))
    n = len(all_chunks)

    emb_mock = _make_embeddings_mock(n)
    with patch.object(sb, "_sync_client") as mock_sync:
        mock_sync.embeddings.create.return_value = emb_mock
        chunks = sb.build_index(md_files)

    # Load both indexes into module state
    sa.load_index()
    sb.load_index()

    def _skip_load():
        pass  # already loaded above; prevent lifespan from clobbering state

    monkeypatch.setattr("app.strategy_a.load_index", _skip_load)
    monkeypatch.setattr("app.strategy_b.load_index", _skip_load)

    main_module._indexed = True

    # Store metadata for tests to compute correct query vectors
    monkeypatch.setattr(main_module, "_indexed", True)

    with TestClient(main_module.app) as client:
        yield client, chunks, sections


# ---------------------------------------------------------------------------
# Validation case 1: GET /health
# ---------------------------------------------------------------------------

def test_v1_health():
    """Case 1: GET /health → 200 {"status":"ok"}"""
    def _fail():
        raise FileNotFoundError()
    with patch("app.strategy_a.load_index", _fail), patch("app.strategy_b.load_index", _fail):
        with TestClient(main_module.app) as client:
            resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Validation case 2: POST /chat before index → 409
# ---------------------------------------------------------------------------

def test_v2_chat_before_index():
    """Case 2: POST /chat before indexing → 409 {"status":"not_indexed"}"""
    def _fail():
        raise FileNotFoundError()
    with patch("app.strategy_a.load_index", _fail), patch("app.strategy_b.load_index", _fail):
        with TestClient(main_module.app) as client:
            resp = client.post("/chat", json={"query": "How long do refunds take?"})
    assert resp.status_code == 409
    assert resp.json() == {"status": "not_indexed"}


# ---------------------------------------------------------------------------
# Validation case 3: POST /index
# ---------------------------------------------------------------------------

def test_v3_post_index(tmp_path, monkeypatch):
    """Case 3: POST /index → files_indexed=3, sections>0, chunks>0"""
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")
    monkeypatch.setattr(sb, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(sb, "METADATA_FILE", tmp_path / "faiss_index" / "metadata.json")
    monkeypatch.setattr(sb, "FAISS_FILE", tmp_path / "faiss_index" / "index.faiss")

    from app.strategy_b import chunk_document
    md_files = sorted(DOCS_DIR.glob("*.md"))
    all_chunks = [c for f in md_files for c in chunk_document(f)]
    emb_mock = _make_embeddings_mock(len(all_chunks))

    # tmp_path has no indexes yet → lifespan raises FileNotFoundError → _indexed=False
    # POST /index builds indexes into tmp_path, then load_index() succeeds naturally
    with patch.object(sb, "_sync_client") as mock_sync:
        mock_sync.embeddings.create.return_value = emb_mock
        with TestClient(main_module.app) as client:
            resp = client.post("/index")

    assert resp.status_code == 200
    data = resp.json()
    assert data["files_indexed"] == 3
    assert data["markdown_sections"] > 0
    assert data["vector_chunks"] > 0
    print(f"\n  POST /index: {data}")


# ---------------------------------------------------------------------------
# Validation case 4: refund timeline query
# ---------------------------------------------------------------------------

def test_v4_refund_timeline_query(integrated_client):
    """Case 4: 'How long do refunds take?' → markdown cites refund_policy.md#refund-timeline"""
    client, chunks, sections = integrated_client

    # Find the chunk index for the Refund Timeline section
    refund_chunk_idx = next(
        i for i, c in enumerate(chunks)
        if c["file"] == "refund_policy.md" and c["anchor"] == "refund-timeline"
    )

    llm_answer = (
        "Approved refunds are processed within 5-7 business days. "
        "Source: refund_policy.md#refund-timeline"
    )

    with (
        patch("app.strategy_a._client") as mock_a_client,
        patch.object(sb, "_async_client") as mock_b_client,
    ):
        mock_a_client.chat.completions.create = AsyncMock(return_value=_llm_response(llm_answer))
        mock_b_client.embeddings.create = AsyncMock(
            return_value=_make_query_emb_mock(refund_chunk_idx)
        )
        mock_b_client.chat.completions.create = AsyncMock(return_value=_llm_response(llm_answer))

        resp = client.post("/chat", json={"query": "How long do refunds take?"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "How long do refunds take?"

    md = data["markdown"]
    assert md["grounded"] is True, f"Strategy A not grounded: {md}"
    assert any(
        s["file"] == "refund_policy.md" and s["anchor"] == "refund-timeline"
        for s in md["sources"]
    ), f"Missing refund-timeline citation in markdown sources: {md['sources']}"

    print(f"\n  markdown answer: {md['answer'][:80]}")
    print(f"  markdown sources: {md['sources']}")


# ---------------------------------------------------------------------------
# Validation case 5: email change query
# ---------------------------------------------------------------------------

def test_v5_email_change_query(integrated_client):
    """Case 5: 'Can I change my email address?' → markdown cites account_help.md#change-email-address"""
    client, chunks, sections = integrated_client

    email_chunk_idx = next(
        i for i, c in enumerate(chunks)
        if c["file"] == "account_help.md" and c["anchor"] == "change-email-address"
    )

    llm_answer = (
        "Yes, you can change your email address from Account Settings. "
        "Source: account_help.md#change-email-address"
    )

    with (
        patch("app.strategy_a._client") as mock_a_client,
        patch.object(sb, "_async_client") as mock_b_client,
    ):
        mock_a_client.chat.completions.create = AsyncMock(return_value=_llm_response(llm_answer))
        mock_b_client.embeddings.create = AsyncMock(
            return_value=_make_query_emb_mock(email_chunk_idx)
        )
        mock_b_client.chat.completions.create = AsyncMock(return_value=_llm_response(llm_answer))

        resp = client.post("/chat", json={"query": "Can I change my email address?"})

    assert resp.status_code == 200
    data = resp.json()

    md = data["markdown"]
    assert md["grounded"] is True, f"Strategy A not grounded: {md}"
    assert any(
        s["file"] == "account_help.md" and s["anchor"] == "change-email-address"
        for s in md["sources"]
    ), f"Missing change-email-address citation: {md['sources']}"

    print(f"\n  markdown answer: {md['answer'][:80]}")
    print(f"  markdown sources: {md['sources']}")


# ---------------------------------------------------------------------------
# Validation case 6: out-of-scope query
# ---------------------------------------------------------------------------

def test_v6_oos_query_returns_cannot_confirm(integrated_client):
    """Case 6: 'Which restaurants are nearby?' → both strategies return 無法確認"""
    client, chunks, sections = integrated_client

    with patch.object(sb, "_async_client") as mock_b_client:
        # Orthogonal embedding → cosine ≈ 0 < threshold → gate rejects before LLM call
        mock_b_client.embeddings.create = AsyncMock(return_value=_make_oos_query_emb_mock())

        resp = client.post("/chat", json={"query": "Which restaurants are nearby?"})

    assert resp.status_code == 200
    data = resp.json()

    md = data["markdown"]
    vec = data["vector"]

    assert md["grounded"] is False, f"Strategy A should be not-grounded for OOS: {md}"
    assert md["answer"] == "無法確認", f"Strategy A answer wrong: {md['answer']}"

    assert vec["grounded"] is False, f"Strategy B should be not-grounded for OOS: {vec}"
    assert vec["answer"] == "無法確認", f"Strategy B answer wrong: {vec['answer']}"

    print(f"\n  OOS markdown: grounded={md['grounded']}, answer={md['answer']}")
    print(f"  OOS vector:   grounded={vec['grounded']}, answer={vec['answer']}")
