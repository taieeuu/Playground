from pydantic import BaseModel


class Source(BaseModel):
    file: str
    heading: str
    anchor: str


class StrategyResult(BaseModel):
    answer: str
    grounded: bool
    confidence: float
    sources: list[Source]


class ChatResponse(BaseModel):
    query: str
    markdown: StrategyResult
    vector: StrategyResult


class IndexResponse(BaseModel):
    files_indexed: int
    markdown_sections: int
    vector_chunks: int


class HealthResponse(BaseModel):
    status: str
