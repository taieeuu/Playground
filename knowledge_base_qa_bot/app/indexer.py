from pathlib import Path
from app import strategy_a, strategy_b
from app.models import IndexResponse

DOCS_DIR = Path("docs")


def build_indexes() -> IndexResponse:
    md_files = sorted(DOCS_DIR.glob("*.md"))
    sections = strategy_a.build_index(list(md_files))
    chunks = strategy_b.build_index(list(md_files))
    return IndexResponse(
        files_indexed=len(md_files),
        markdown_sections=len(sections),
        vector_chunks=len(chunks),
    )
