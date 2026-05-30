import re
import json
from pathlib import Path
from rank_bm25 import BM25Okapi
from app.slug import to_anchor
from app.models import StrategyResult, Source

KB_DIR = Path(".kb")
INDEX_FILE = KB_DIR / "index.json"
BM25_FLOOR = 0.5
LLM_MODEL = "gpt-4o-mini"

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "up", "about", "into", "and", "or",
    "but", "if", "as", "this", "that", "these", "those", "it", "its",
    "which", "who", "what", "when", "where", "how", "all", "both", "each",
    "not", "no", "so", "than", "very", "just", "i", "me", "my", "we",
    "our", "you", "your", "he", "him", "his", "she", "her", "they",
    "them", "their",
}

_sections: list[dict] = []
_bm25: BM25Okapi | None = None
_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import AsyncOpenAI
        _client = AsyncOpenAI()
    return _client


def _tokenize(text: str) -> list[str]:
    tokens = re.split(r'\W+', text.lower())
    return [t for t in tokens if t and t not in _STOPWORDS]


def parse_sections(md_path: Path) -> list[dict]:
    lines = md_path.read_text().splitlines()
    sections: list[dict] = []
    current_heading: str | None = None
    current_level = 0
    current_body: list[str] = []

    def flush() -> None:
        if current_heading is None:
            return
        body = '\n'.join(current_body).strip()
        sections.append({
            "file": md_path.name,
            "heading": current_heading,
            "anchor": to_anchor(current_heading),
            "level": current_level,
            "body": body,
            "tokens": _tokenize(current_heading) * 3 + _tokenize(body),
        })

    for line in lines:
        m = re.match(r'^(#{1,6})\s+(.+)$', line)
        if m:
            flush()
            current_level = len(m.group(1))
            current_heading = m.group(2).strip()
            current_body = []
        elif current_heading is not None:
            current_body.append(line)

    flush()
    return sections


def build_index(md_files: list[Path]) -> list[dict]:
    all_sections: list[dict] = []
    for f in md_files:
        all_sections.extend(parse_sections(f))
    KB_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(all_sections, indent=2, ensure_ascii=False))
    return all_sections


def load_index() -> None:
    global _sections, _bm25
    data = json.loads(INDEX_FILE.read_text())
    _sections = data
    corpus = [s["tokens"] for s in _sections]
    _bm25 = BM25Okapi(corpus, k1=1.5, b=0.75)


async def query(q: str) -> StrategyResult:
    if _bm25 is None or not _sections:
        return StrategyResult(answer="無法確認", grounded=False, confidence=0.0, sources=[])

    query_tokens = _tokenize(q)
    scores = _bm25.get_scores(query_tokens)
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    best_score = float(scores[sorted_idx[0]])

    if best_score < BM25_FLOOR:
        return StrategyResult(answer="無法確認", grounded=False, confidence=best_score, sources=[])

    best = _sections[sorted_idx[0]]
    context = (
        f"File: {best['file']}\n"
        f"Heading: {best['heading']}\n"
        f"Anchor: {best['anchor']}\n\n"
        f"{best['body']}"
    )
    system_prompt = (
        "You are a helpful customer support assistant. "
        "Answer the user's question using ONLY the information in the provided context.\n"
        "Rules:\n"
        "1. Base your answer entirely on the context below.\n"
        "2. End your answer with exactly: Source: <file>#<anchor> "
        "(use the file and anchor from the context).\n"
        "3. If the context does not contain enough information, respond with exactly: 無法確認"
    )
    response = await _get_client().chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
        ],
        temperature=0.0,
    )
    answer = response.choices[0].message.content.strip()

    if "無法確認" in answer:
        return StrategyResult(answer="無法確認", grounded=False, confidence=best_score, sources=[])

    return StrategyResult(
        answer=answer,
        grounded=True,
        confidence=best_score,
        sources=[Source(file=best["file"], heading=best["heading"], anchor=best["anchor"])],
    )
