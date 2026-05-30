# Knowledge Base Q&A Bot

A dual-strategy knowledge base Q&A system that compares **BM25 keyword retrieval** (Strategy A) against **Vector RAG with FAISS** (Strategy B) side by side in a single API call.

## Overview

```
POST /chat
     │
     ├─── Strategy A: Markdown KB (BM25)
     │      MD → parse sections → BM25Okapi → LLM → grounded answer
     │
     └─── Strategy B: Vector RAG (FAISS)
            MD → chunk → OpenAI embeddings → FAISS → LLM → grounded answer
```

Both strategies run concurrently via `asyncio.gather`. The frontend displays results side by side for direct comparison.

## Project Structure

```
.
├── app/
│   ├── main.py          # FastAPI app, lifespan, endpoints
│   ├── indexer.py       # Orchestrates both strategy indexes
│   ├── strategy_a.py    # BM25 retrieval (rank_bm25)
│   ├── strategy_b.py    # Vector RAG (FAISS + OpenAI embeddings)
│   ├── models.py        # Pydantic response models
│   └── slug.py          # GitHub-style anchor derivation
├── docs/                # Markdown knowledge base files
├── frontend/
│   └── index.html       # Single-page UI (Tailwind CSS)
├── tests/               # Unit + integration tests (29 cases)
├── .kb/                 # Generated indexes (git-ignored)
│   ├── index.json               # Strategy A: BM25 section index
│   └── faiss_index/
│       ├── index.faiss          # Strategy B: FAISS vector index
│       └── metadata.json        # Strategy B: chunk metadata
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Prerequisites

- Python 3.12+
- OpenAI API key
- Docker + Docker Compose (optional)

## Setup

### 1. Clone and install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env
# Edit .env and set your OpenAI API key
```

```
OPENAI_API_KEY=sk-...
```

## Running

### Local

```bash
uvicorn app.main:app --reload
```

### Docker Compose

```bash
docker compose up --build
```

Server starts at `http://localhost:8000`.

## API

### `GET /health`

```json
{"status": "ok"}
```

### `POST /index`

Build both strategy indexes from `docs/*.md`. Must be called before `/chat`.

```bash
curl -X POST http://localhost:8000/index
```

```json
{
  "files_indexed": 3,
  "markdown_sections": 12,
  "vector_chunks": 9
}
```

### `POST /chat`

Query both strategies simultaneously.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "How long do refunds take?"}'
```

```json
{
  "query": "How long do refunds take?",
  "markdown": {
    "answer": "Approved refunds are processed within 5–7 business days. Source: refund_policy.md#refund-timeline",
    "grounded": true,
    "confidence": 3.21,
    "sources": [{"file": "refund_policy.md", "heading": "Refund Timeline", "anchor": "refund-timeline"}]
  },
  "vector": {
    "answer": "Approved refunds are processed within 5–7 business days. Source: refund_policy.md#refund-timeline",
    "grounded": true,
    "confidence": 0.683,
    "sources": [{"file": "refund_policy.md", "heading": "Refund Timeline", "anchor": "refund-timeline"}]
  }
}
```

When no relevant content is found, both strategies return `"answer": "無法確認"` with `"grounded": false`.

### `GET /`

Serves the comparison UI at `http://localhost:8000`.

## How It Works

### Strategy A — Markdown KB (BM25)

1. Parses each `.md` file into heading-level sections
2. Tokenizes section text (stopword-filtered); heading tokens repeated ×3 for boost
3. Builds `BM25Okapi` index (k1=1.5, b=0.75)
4. At query time: scores all sections, gates on `BM25_FLOOR=0.5`
5. Passes best-match section as context to `gpt-4o-mini`

### Strategy B — Vector RAG (FAISS)

1. Chunks each section into ~500-token windows (50-token overlap) via `tiktoken`
2. Embeds all chunks with `text-embedding-3-small` (1536 dims)
3. Stores L2-normalized vectors in `faiss.IndexFlatIP` (inner product = cosine similarity)
4. At query time: embeds query, searches top-3 nearest chunks, gates on `COSINE_THRESHOLD=0.50`
5. Passes retrieved chunks as context to `gpt-4o-mini`

### Grounding Gate

Both strategies block the LLM call and return `無法確認` when the retrieval score falls below threshold. This avoids hallucination on out-of-scope queries and saves token cost.

## Knowledge Base

Place Markdown files in `docs/`. Each `## Heading` becomes a retrievable section. Re-run `POST /index` after adding or editing files.

Example questions for the default docs:

| Question | Source |
|----------|--------|
| How long do refunds take? | `refund_policy.md#refund-timeline` |
| Can I change my email address? | `account_help.md#change-email-address` |
| How do I track my order? | `shipping_faq.md#tracking-number` |
| Which restaurants are nearby? | → `無法確認` (out of scope) |

## Testing

```bash
pytest -v
```

29 tests across 5 files:

| File | Coverage |
|------|----------|
| `test_slug.py` | Anchor derivation |
| `test_strategy_a.py` | BM25 parsing, indexing, grounding gate |
| `test_strategy_b.py` | Chunking, FAISS indexing, cosine threshold |
| `test_api.py` | Endpoint contracts, 409 before index |
| `test_integration.py` | All 6 spec validation cases end-to-end |

## Dependencies

| Package | Purpose |
|---------|---------|
| `fastapi` | Web framework |
| `uvicorn` | ASGI server |
| `openai` | Embeddings + chat completions |
| `rank_bm25` | BM25Okapi implementation |
| `faiss-cpu` | Vector similarity search |
| `tiktoken` | Token-accurate chunking |
| `numpy` | Vector normalization |
