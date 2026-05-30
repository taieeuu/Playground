import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import app.strategy_a as sa
from app.strategy_a import parse_sections, build_index, load_index, query


# --- parse_sections ---

def test_parse_two_h2_sections(tmp_path):
    md = tmp_path / "test.md"
    md.write_text(
        "# Title\n\n## Section A\n\nContent A here.\n\n## Section B\n\nContent B here.\n"
    )
    sections = parse_sections(md)
    assert len(sections) == 3
    assert sections[0]["heading"] == "Title"
    assert sections[0]["anchor"] == "title"
    assert sections[0]["level"] == 1
    assert sections[1]["heading"] == "Section A"
    assert sections[1]["anchor"] == "section-a"
    assert "Content A here." in sections[1]["body"]
    assert sections[2]["heading"] == "Section B"
    assert "Content B here." in sections[2]["body"]


def test_section_tokens_include_heading_and_body(tmp_path):
    md = tmp_path / "test.md"
    md.write_text("## Refund Timeline\n\nRefunds are processed quickly.\n")
    sections = parse_sections(md)
    assert "refund" in sections[0]["tokens"]
    assert "timeline" in sections[0]["tokens"]
    assert "processed" in sections[0]["tokens"]


def test_heading_tokens_boosted(tmp_path):
    md = tmp_path / "test.md"
    md.write_text("## Refund Timeline\n\nSome body text.\n")
    sections = parse_sections(md)
    assert sections[0]["tokens"].count("refund") >= 3


def test_file_name_recorded(tmp_path):
    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nSome content.\n")
    sections = parse_sections(md)
    assert sections[0]["file"] == "refund_policy.md"


def test_preamble_ignored(tmp_path):
    md = tmp_path / "test.md"
    md.write_text("Intro text before any heading.\n\n## First Section\n\nContent.\n")
    sections = parse_sections(md)
    assert len(sections) == 1
    assert sections[0]["heading"] == "First Section"


# --- build_index + load_index ---

def test_build_index_writes_json(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")
    md = tmp_path / "refund_policy.md"
    md.write_text("## Refund Timeline\n\nRefunds processed in 5-7 days.\n")
    result = build_index([md])
    assert (tmp_path / "index.json").exists()
    assert len(result) == 1
    assert result[0]["heading"] == "Refund Timeline"


def test_build_index_multiple_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")
    md1 = tmp_path / "a.md"
    md1.write_text("## Section A\n\nContent A.\n")
    md2 = tmp_path / "b.md"
    md2.write_text("## Section B\n\nContent B.\n")
    result = build_index([md1, md2])
    assert len(result) == 2


# --- query ---

@pytest.mark.asyncio
async def test_query_grounded(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")

    # BM25 IDF is negative when df==N (single-section corpus), so we need
    # multiple sections from different topics so query tokens are rare.
    md1 = tmp_path / "refund_policy.md"
    md1.write_text(
        "## Refund Timeline\n\nApproved refunds are processed within 5-7 business days.\n\n"
        "## Non-Refundable Items\n\nDigital gift cards are not refundable.\n"
    )
    md2 = tmp_path / "account_help.md"
    md2.write_text("## Change Email Address\n\nCustomers can change their email from Account Settings.\n")
    md3 = tmp_path / "shipping_faq.md"
    md3.write_text("## Standard Shipping\n\nStandard shipping takes 3-5 business days.\n")

    build_index([md1, md2, md3])
    load_index()

    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = (
        "Approved refunds are processed within 5-7 business days. "
        "Source: refund_policy.md#refund-timeline"
    )
    with patch("app.strategy_a._client") as mock_client:
        mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
        result = await query("How long do refunds take?")

    assert result.grounded is True
    assert result.sources[0].anchor == "refund-timeline"
    assert result.sources[0].file == "refund_policy.md"


@pytest.mark.asyncio
async def test_query_oos_returns_cannot_confirm(tmp_path, monkeypatch):
    monkeypatch.setattr(sa, "KB_DIR", tmp_path)
    monkeypatch.setattr(sa, "INDEX_FILE", tmp_path / "index.json")
    # Multi-section corpus so BM25 IDF is positive; OOS tokens still score 0
    md1 = tmp_path / "refund_policy.md"
    md1.write_text("## Refund Timeline\n\nRefunds are processed within 5-7 business days.\n")
    md2 = tmp_path / "account_help.md"
    md2.write_text("## Change Email Address\n\nCustomers can change their email from Account Settings.\n")
    md3 = tmp_path / "shipping_faq.md"
    md3.write_text("## Standard Shipping\n\nStandard shipping takes 3-5 business days.\n")
    build_index([md1, md2, md3])
    load_index()

    result = await query("Which restaurants are nearby?")
    assert result.grounded is False
    assert result.answer == "無法確認"
