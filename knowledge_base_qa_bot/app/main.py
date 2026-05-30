import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app import indexer, strategy_a, strategy_b
from app.models import ChatResponse, HealthResponse, IndexResponse

_indexed: bool = False

_FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _indexed
    try:
        strategy_a.load_index()
        strategy_b.load_index()
        _indexed = True
        print("[startup] Indexes loaded from .kb/")
    except FileNotFoundError:
        print("[startup] No pre-built indexes found; POST /index to build.")
    yield


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/index")
async def index() -> IndexResponse:
    global _indexed
    result = await asyncio.to_thread(indexer.build_indexes)
    strategy_a.load_index()
    strategy_b.load_index()
    _indexed = True
    return result


@app.post("/chat")
async def chat(req: ChatRequest):
    if not _indexed:
        return JSONResponse(status_code=409, content={"status": "not_indexed"})
    a_result, b_result = await asyncio.gather(
        strategy_a.query(req.query),
        strategy_b.query(req.query),
    )
    return ChatResponse(query=req.query, markdown=a_result, vector=b_result)


@app.get("/")
def serve_ui():
    return FileResponse(str(_FRONTEND_DIR / "index.html"))
