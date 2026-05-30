import pytest
import numpy as np
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import app.strategy_b as sb
from app.strategy_b import chunk_document, build_index


def test_chunk_document_preserves_metadata(tmp_path):
    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nRefunds are processed within 5-7 business days.\n")
    chunks = chunk_document(md)
    assert len(chunks) >= 1
    assert chunks[0]["file"] == "refund_policy.md"
    assert chunks[0]["heading"] == "Refund Timeline"
    assert chunks[0]["anchor"] == "refund-timeline"
    assert "Refunds are processed" in chunks[0]["text"]


def test_chunk_ids_sequential(tmp_path):
    md = tmp_path / "test.md"
    md.write_text("## A\n\nContent A.\n\n## B\n\nContent B.\n")
    chunks = chunk_document(md)
    for i, c in enumerate(chunks):
        assert c["chunk_id"] == i


def test_build_index_persists_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(sb, "METADATA_FILE", tmp_path / "faiss_index" / "metadata.json")
    monkeypatch.setattr(sb, "FAISS_FILE", tmp_path / "faiss_index" / "index.faiss")

    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nRefunds processed in 5-7 days.\n")

    fake_vec = [0.1] * 1536
    mock_emb = MagicMock()
    mock_emb.data = [MagicMock(embedding=fake_vec)]

    with patch.object(sb, "_sync_client") as mock_sync:
        mock_sync.embeddings.create.return_value = mock_emb
        chunks = build_index([md])

    assert (tmp_path / "faiss_index" / "index.faiss").exists()
    assert (tmp_path / "faiss_index" / "metadata.json").exists()
    assert len(chunks) == 1
    assert chunks[0]["heading"] == "Refund Timeline"


@pytest.mark.asyncio
async def test_query_grounded(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(sb, "METADATA_FILE", tmp_path / "faiss_index" / "metadata.json")
    monkeypatch.setattr(sb, "FAISS_FILE", tmp_path / "faiss_index" / "index.faiss")

    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nRefunds processed in 5-7 days.\n")

    unit_vec = list(np.ones(1536, dtype=np.float32) / np.sqrt(1536))
    mock_emb = MagicMock()
    mock_emb.data = [MagicMock(embedding=unit_vec)]

    with patch.object(sb, "_sync_client") as mock_sync:
        mock_sync.embeddings.create.return_value = mock_emb
        build_index([md])

    sb.load_index()

    mock_query_emb = MagicMock()
    mock_query_emb.data = [MagicMock(embedding=unit_vec)]
    mock_chat = MagicMock()
    mock_chat.choices[0].message.content = (
        "Refunds take 5-7 business days. Source: refund_policy.md#refund-timeline"
    )

    with patch.object(sb, "_async_client") as mock_async:
        mock_async.embeddings.create = AsyncMock(return_value=mock_query_emb)
        mock_async.chat.completions.create = AsyncMock(return_value=mock_chat)
        result = await sb.query("How long do refunds take?")

    assert result.grounded is True
    assert result.sources[0].anchor == "refund-timeline"


@pytest.mark.asyncio
async def test_query_below_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "FAISS_DIR", tmp_path / "faiss_index")
    monkeypatch.setattr(sb, "METADATA_FILE", tmp_path / "faiss_index" / "metadata.json")
    monkeypatch.setattr(sb, "FAISS_FILE", tmp_path / "faiss_index" / "index.faiss")

    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nRefunds processed in 5-7 days.\n")

    doc_vec = list(np.ones(1536, dtype=np.float32) / np.sqrt(1536))
    mock_emb = MagicMock()
    mock_emb.data = [MagicMock(embedding=doc_vec)]

    with patch.object(sb, "_sync_client") as mock_sync:
        mock_sync.embeddings.create.return_value = mock_emb
        build_index([md])

    sb.load_index()

    # Orthogonal query vector → cosine ≈ 0.026 < 0.78 threshold
    orth_vec = [0.0] * 1536
    orth_vec[0] = 1.0
    mock_query_emb = MagicMock()
    mock_query_emb.data = [MagicMock(embedding=orth_vec)]

    with patch.object(sb, "_async_client") as mock_async:
        mock_async.embeddings.create = AsyncMock(return_value=mock_query_emb)
        result = await sb.query("Which restaurants are nearby?")

    assert result.grounded is False
    assert result.answer == "無法確認"
