import json
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.llm_engine import ApproachType, LLMEngine
from backend.retrieval_engine import HybridRetrievalEngine, StrategyType

app = FastAPI(title="Hybrid RAG Serving Engine", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

retriever = HybridRetrievalEngine()
llm = LLMEngine()


class QdrantConnectRequest(BaseModel):
    qdrant_url: str = Field(..., min_length=8)
    qdrant_api_key: str = Field(..., min_length=8)
    collection_name: str = "active_dense"


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: StrategyType = "rerank"
    approach: ApproachType = "rag_token"
    use_hyde: bool = True
    top_k: int = Field(5, ge=1, le=10)


@app.get("/api/health")
def health():
    return {
        "status": "ok" if retriever.connected else "awaiting_qdrant",
        "connected": retriever.connected,
        "collection": retriever.dense_collection if retriever.connected else None,
        "chunks_loaded": len(retriever.chunks_by_id),
        "sparse_backend": retriever.sparse_backend,
        "reranker": retriever.rerank_model_name,
        "qwen_flash_enabled": llm.openai_client is not None,
    }


@app.post("/api/connect")
def connect_qdrant(req: QdrantConnectRequest):
    try:
        return retriever.connect_qdrant(req.qdrant_url, req.qdrant_api_key, req.collection_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    if not retriever.connected:
        raise HTTPException(status_code=400, detail="Qdrant is not connected yet. Click 'Connect Qdrant' first.")

    def event_generator():
        t_start = time.perf_counter()

        rewritten, hyde = (
            llm.preprocess_query_and_hyde(req.query)
            if (req.use_hyde and req.strategy in ("hybrid", "rerank"))
            else (req.query, None)
        )

        ret = retriever.search(
            query=req.query,
            strategy=req.strategy,
            top_k=req.top_k,
            rewritten_query=rewritten,
            hyde_passage=hyde,
        )

        yield f"event: retrieval\ndata: {json.dumps({'query': req.query, 'rewritten_query': rewritten, 'hyde_passage': hyde, 'strategy': req.strategy, 'approach': req.approach, 'retrieval_ms': ret['retrieval_ms'], 'total_candidates': ret['total_candidates'], 'chunks': ret['docs']})}\n\n"

        if req.approach == "qwen_flash":
            gen = llm.stream_grounded_flash(req.query, ret["docs"])
        elif req.approach == "rag_sequence":
            gen = llm.stream_rag_sequence(req.query, ret["docs"])
        else:
            gen = llm.stream_rag_token(req.query, ret["docs"])

        meta_info = {}
        for item in gen:
            if item["type"] == "token":
                yield f"event: token\ndata: {json.dumps(item)}\n\n"
            elif item["type"] == "meta":
                meta_info = item

        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        yield f"event: done\ndata: {json.dumps({'total_ms': total_ms, **meta_info})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")