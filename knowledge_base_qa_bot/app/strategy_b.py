import json
import numpy as np
from pathlib import Path
import faiss
import tiktoken
from app.strategy_a import parse_sections
from app.models import StrategyResult, Source

FAISS_DIR = Path(".kb") / "faiss_index"
METADATA_FILE = FAISS_DIR / "metadata.json"
FAISS_FILE = FAISS_DIR / "index.faiss"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
COSINE_THRESHOLD = 0.50
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
LLM_MODEL = "gpt-4o-mini"
TOP_K = 3

_faiss_index = None
_metadata: list[dict] = []
_async_client = None
_sync_client = None
_enc = tiktoken.get_encoding("cl100k_base")


def _get_sync_client():
    global _sync_client
    if _sync_client is None:
        from openai import OpenAI
        _sync_client = OpenAI()
    return _sync_client


def _get_async_client():
    global _async_client
    if _async_client is None:
        from openai import AsyncOpenAI
        _async_client = AsyncOpenAI()
    return _async_client


def _chunk_text(text: str) -> list[str]:
    if not text.strip():
        return []
    tokens = _enc.encode(text)
    if len(tokens) <= CHUNK_SIZE:
        return [text]
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + CHUNK_SIZE, len(tokens))
        chunks.append(_enc.decode(tokens[start:end]))
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def chunk_document(md_path: Path) -> list[dict]:
    sections = parse_sections(md_path)
    chunks: list[dict] = []
    for section in sections:
        for text in _chunk_text(section["body"]):
            chunks.append({
                "chunk_id": len(chunks),
                "file": section["file"],
                "heading": section["heading"],
                "anchor": section["anchor"],
                "text": text,
            })
    return chunks


def build_index(md_files: list[Path]) -> list[dict]:
    all_chunks: list[dict] = []
    for f in md_files:
        all_chunks.extend(chunk_document(f))
    for i, c in enumerate(all_chunks):
        c["chunk_id"] = i

    texts = [c["text"] for c in all_chunks]
    response = _get_sync_client().embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = np.array([e.embedding for e in response.data], dtype=np.float32)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(vectors)

    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(FAISS_FILE))
    METADATA_FILE.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False))
    return all_chunks


def load_index() -> None:
    global _faiss_index, _metadata
    if not FAISS_FILE.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_FILE}")
    _faiss_index = faiss.read_index(str(FAISS_FILE))
    _metadata = json.loads(METADATA_FILE.read_text())


async def query(q: str) -> StrategyResult:
    if _faiss_index is None:
        return StrategyResult(answer="無法確認", grounded=False, confidence=0.0, sources=[])

    emb_resp = await _get_async_client().embeddings.create(model=EMBEDDING_MODEL, input=[q])
    q_vec = np.array([emb_resp.data[0].embedding], dtype=np.float32)
    faiss.normalize_L2(q_vec)

    distances, indices = _faiss_index.search(q_vec, TOP_K)
    top_score = float(distances[0][0])

    if top_score < COSINE_THRESHOLD:
        return StrategyResult(answer="無法確認", grounded=False, confidence=top_score, sources=[])

    top_chunks = [_metadata[int(idx)] for idx in indices[0] if 0 <= int(idx) < len(_metadata)]
    context_parts = [
        f"File: {c['file']}\nHeading: {c['heading']}\nAnchor: {c['anchor']}\n\n{c['text']}"
        for c in top_chunks
    ]
    context = "\n\n---\n\n".join(context_parts)

    seen: set[tuple[str, str]] = set()
    sources: list[Source] = []
    for c in top_chunks:
        key = (c["file"], c["anchor"])
        if key not in seen:
            seen.add(key)
            sources.append(Source(file=c["file"], heading=c["heading"], anchor=c["anchor"]))

    system_prompt = (
        "You are a helpful customer support assistant. "
        "Answer the user's question using ONLY the information in the provided context.\n"
        "Rules:\n"
        "1. Base your answer entirely on the context below.\n"
        "2. End your answer with exactly: Source: <file>#<anchor> "
        "(use the file and anchor from the context).\n"
        "3. If the context does not contain enough information, respond with exactly: 無法確認"
    )
    response = await _get_async_client().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
        ],
        temperature=0.0,
    )
    answer = response.choices[0].message.content.strip()

    if "無法確認" in answer:
        return StrategyResult(answer="無法確認", grounded=False, confidence=top_score, sources=[])

    return StrategyResult(answer=answer, grounded=True, confidence=top_score, sources=sources)
