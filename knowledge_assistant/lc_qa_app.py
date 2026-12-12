"""LangChain LCEL 版问答服务（运行在 .lc 环境，端口 8090）。"""
from __future__ import annotations

import hashlib
import os
import json
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from config import get_logger, load_env

load_env()
logger = get_logger("lc_qa_app")

import chat_store as store  # noqa: E402
import lc_rag  # noqa: E402
from retrieval import bm25_index, list_subjects  # noqa: E402
from build_local_index import find_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE_CACHE_DIR = ROOT / "knowledge_base_output" / "page_cache"
_PAGE_RENDER_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    bm25_index()
    store.init()
    logger.info(
        "启动服务：FUSION=rrf(LCEL) | MIN_RELEVANCE=%s | MODEL=%s",
        os.getenv("MIN_RELEVANCE", "0.35"),
        os.getenv("CHAT_MODEL"),
    )
    yield


app = FastAPI(title="银行知识库问答助手（LangChain LCEL）", version="2.0.0", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: str = "user"
    content: str = ""


class ChatRequest(BaseModel):
    question: str
    top_k: int = 6
    session_id: str | None = None
    history: list[ChatMessage] = []
    debug: bool = False
    subject: str | None = None


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (Path(__file__).with_name("qa.html")).read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    index = bm25_index()
    return {
        "status": "ok",
        "tokenizer": "jieba_search",
        "chunks": len(index.chunks),
        "terms": len(index.postings),
        "avgdl": round(index.avgdl, 2),
        "use_qdrant": os.getenv("USE_QDRANT", "1") == "1",
        "model": os.getenv("CHAT_MODEL", "gpt-4o-mini"),
    }


@app.get("/subjects")
def subjects() -> dict:
    return {"subjects": list_subjects()}


@app.get("/source-pdf/{source_name}")
def source_pdf(source_name: str):
    filename = Path(source_name).name
    pdf = find_pdf(filename)
    if pdf is None or ROOT not in pdf.resolve().parents:
        raise HTTPException(404, "原始 PDF 不存在")
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name, content_disposition_type="inline")


@app.get("/source-page-image/{source_name}")
def source_page_image(source_name: str, page: int = 1):
    """把引用命中的 PDF 页实时渲染为 PNG 预览图，并在本地缓存。"""
    if page < 1:
        raise HTTPException(400, "页码必须大于等于 1")
    filename = Path(source_name).name
    pdf = find_pdf(filename)
    if pdf is None or ROOT not in pdf.resolve().parents:
        raise HTTPException(404, "原始 PDF 不存在")

    resolved = pdf.resolve()
    key = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
    cache_file = PAGE_CACHE_DIR / f"{key}_p{page}.png"
    pdf_mtime = resolved.stat().st_mtime_ns
    if not (cache_file.is_file() and cache_file.stat().st_mtime_ns >= pdf_mtime):
        with _PAGE_RENDER_LOCK:
            if not (cache_file.is_file() and cache_file.stat().st_mtime_ns >= pdf_mtime):
                import pymupdf

                PAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with pymupdf.open(resolved) as doc:
                    if page > doc.page_count:
                        raise HTTPException(404, "页码超出范围")
                    pix = doc[page - 1].get_pixmap(dpi=150)
                    tmp_file = cache_file.with_suffix(".tmp.png")
                    pix.save(str(tmp_file))
                    tmp_file.replace(cache_file)
    return FileResponse(
        cache_file,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/sessions")
def list_sessions() -> dict:
    return {"sessions": store.list_sessions()}


@app.post("/sessions")
def create_session() -> dict:
    return {"session_id": store.create_session()}


@app.get("/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    return {
        "session_id": session_id,
        "messages": [
            {
                "role": item["role"],
                "content": item["content"],
                "citations": item["citations"],
                "mode": item.get("mode", ""),
                "created_at": item["created_at"],
            }
            for item in store.get_messages(session_id)
        ],
    }


@app.delete("/sessions/{session_id}")
def remove_session(session_id: str) -> dict:
    store.delete_session(session_id)
    return {"deleted": session_id}


@app.post("/reindex")
def reindex() -> dict:
    """增量同步向量库（由 8091 在知识库增删后调用）。"""
    from hybrid_retriever import COLLECTION, QDRANT_LOCK, build, qdrant_client

    sync_stats = build(incremental=True)
    with QDRANT_LOCK:
        points = qdrant_client().count(COLLECTION).count
    return {"points": points, **sync_stats}


def _chat(request: ChatRequest, progress=None, on_token=None, cancel_event: threading.Event | None = None) -> dict:
    question = request.question.strip()
    session_id = request.session_id or store.create_session()
    stored = store.get_messages(session_id)
    if stored:
        history = [{"role": item["role"], "content": item["content"]} for item in stored][-6:]
    else:
        history = [{"role": item.role, "content": item.content} for item in request.history][-6:]

    result = lc_rag.answer(
        question, history=history, top_k=request.top_k, debug=request.debug,
        progress=progress, on_token=on_token, subject=request.subject,
        cancel_event=cancel_event,
    )
    if result.get("mode") == "cancelled":
        return {"session_id": session_id, **result}

    store.add_message(session_id, "user", question)
    store.add_message(
        session_id,
        "assistant",
        result.get("answer", ""),
        result.get("citations", []),
        mode=result.get("mode", ""),
    )
    if not stored:
        store.rename_session(session_id, question)

    return {"session_id": session_id, **result}


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    """兼容评测脚本和旧客户端的非流式接口。"""
    return _chat(request)


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """边生成边传送草稿；完成轻量引用检查后发送最终结果。"""
    def encode(event: dict) -> str:
        return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"

    def events():
        messages: queue.Queue = queue.Queue()
        cancel_event = threading.Event()
        emitted_tokens = False

        def run_chat():
            try:
                result = _chat(
                    request,
                    lambda message: messages.put(("status", message)),
                    lambda token: messages.put(("token", token)),
                    cancel_event=cancel_event,
                )
                messages.put(("result", result))
            except Exception as exc:
                messages.put(("error", str(exc)))

        threading.Thread(target=run_chat, daemon=True).start()
        try:
            yield encode({"type": "status", "message": "正在准备检索…"})
            while True:
                kind, value = messages.get()
                if kind == "status":
                    yield encode({"type": "status", "message": value})
                    continue
                if kind == "token":
                    emitted_tokens = True
                    yield encode({"type": "token", "content": value})
                    continue
                if kind == "error":
                    yield encode({"type": "error", "message": value})
                    break

                result = value
                answer = result.get("answer", "")
                if not emitted_tokens and result.get("mode") != "cancelled":
                    for offset in range(0, len(answer), 18):
                        yield encode({"type": "token", "content": answer[offset:offset + 18]})
                yield encode({"type": "done", "result": result})
                break
        finally:
            cancel_event.set()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("lc_qa_app:app", host="127.0.0.1", port=int(os.getenv("QA_PORT", "8090")), reload=False)
