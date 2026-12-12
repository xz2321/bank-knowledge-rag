"""LangChain LCEL 版 RAG 链路。

链路：多轮改写（LCEL） → 对比拆解 → 并行双路检索（LangChain Retriever） → 自适应混合融合
      → 千问重排（Runnable） → 近重复折叠（MMR） → 阈值/证据/尖峰置信判断
      → DeepSeek（ChatOpenAI） → 引用校验。

说明：
- 向量召回失败（如账号欠费/网络问题）时自动降级为 BM25，链路不中断；
- 重排失败时保留融合顺序；
- 拒答、引用编号校验从独立模块 rag_utils 导入，不依赖旧版 Web 服务。
"""
from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI
from qdrant_client import models

from config import env_bool, env_int, get_logger, load_env

load_env()
logger = get_logger("lc_rag")

from retrieval import INDEX_PATH, bm25_search, clean_for_index, saturate  # noqa: E402
from rerank import rerank  # noqa: E402
from rag_utils import (  # noqa: E402
    ADVICE_RE,
    SYSTEM_PROMPT,
    build_citations,
    format_answer_markdown,
    has_evidence,
    small_talk_reply,
    source_path_for,
    validate_citations,
)

ROOT = Path(__file__).resolve().parents[1]
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(ROOT / "knowledge_base_output" / "qdrant")))
COLLECTION = os.getenv("QDRANT_COLLECTION", "bank_knowledge")

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "根据对话把用户最后一个问题改写成一个可以单独检索的完整问句。"
            "必须写出上文讨论的具体主题，不能出现“它、这个、上述、该”等指代词；"
            "只输出这一句问句，不要解释。",
        ),
        ("human", "对话：\n{history}\n\n最后一个问题：{question}\n改写后的问句："),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "资料：\n{context}\n\n问题：{question}"),
    ]
)


def chat_llm(temperature: float = 0.2, max_tokens: int | None = None) -> ChatOpenAI:
    resolved_max = max_tokens if max_tokens is not None else env_int("MAX_OUTPUT_TOKENS", 0)
    kwargs: dict[str, Any] = {
        "model": os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        "api_key": os.getenv("OPENAI_API_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL") or None,
        "temperature": temperature,
    }
    if resolved_max > 0:
        kwargs["max_tokens"] = resolved_max
    return ChatOpenAI(**kwargs)


class QwenEmbeddings(Embeddings):
    """千问 OpenAI 兼容 embedding（1024 维）。"""

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.getenv("EMBEDDING_API_KEY") or os.getenv("QWEN_API_KEY") or os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("EMBEDDING_BASE_URL") or os.getenv("QWEN_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
        )
        self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        data = self.client.embeddings.create(model=self.model, input=texts).data
        return [item.embedding for item in data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class QdrantRetriever(BaseRetriever):
    """向量召回；支持按学科过滤，失败返回空列表由融合器降级到 BM25。"""

    embeddings: Embeddings
    k: int = 80
    subject: str | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        from hybrid_retriever import QDRANT_LOCK, qdrant_client

        subject_value = (self.subject or "").strip()
        query_filter = (
            models.Filter(
                must=[models.FieldCondition(key="metadata.subject", match=models.MatchValue(value=subject_value))]
            )
            if subject_value
            else None
        )
        try:
            vector = self.embeddings.embed_query(query)
            with QDRANT_LOCK:
                hits = qdrant_client().query_points(
                    COLLECTION,
                    query=vector,
                    query_filter=query_filter,
                    limit=self.k,
                    with_payload=True,
                ).points
        except Exception as exc:
            logger.warning("向量召回不可用，降级 BM25：%s", str(exc)[:200])
            return []
        documents: list[Document] = []
        for hit in hits:
            payload = dict(hit.payload or {})
            metadata = dict(payload.get("metadata") or {})
            metadata.update(
                {
                    "title": payload.get("title", ""),
                    "vector_score": float(hit.score),
                    "score": float(hit.score),
                }
            )
            documents.append(Document(page_content=payload.get("content", ""), metadata=metadata))
        return documents


class Bm25Retriever(BaseRetriever):
    """BM25 独立召回；支持按学科过滤，与向量召回去重合并。"""

    k: int = 80
    subject: str | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        documents: list[Document] = []
        for _, item, raw in bm25_search(query, limit=self.k, subject=self.subject):
            metadata = dict(item.get("metadata") or {})
            metadata.update(
                {
                    "title": item.get("title", ""),
                    "bm25_raw": float(raw),
                    "bm25_score": saturate(float(raw)),
                    "score": saturate(float(raw)),
                }
            )
            documents.append(Document(page_content=item.get("content", ""), metadata=metadata))
        return documents


_LEXICAL_QUERY_RE = re.compile(r"(公式|怎么算|计算|比例|率|乘数|弹性|[A-Za-z]{2,}|[A-Za-z]+\d+)")
_COMPARE_QUERY_RE = re.compile(
    r"(.{2,18}?)\s*(?:和|与|跟|及)\s*(.{2,18}?)\s*(?:有什么区别|的区别|有何区别|异同|对比|有什么不同|的关系|怎么选)"
)
_QUERY_PREFIX_RE = re.compile(r"^(?:请问|什么是|请简述|简述|比较|分析)")


def _adaptive_vector_weight(query: str, base_weight: float) -> float:
    """含公式、计算词或英文缩写的提问略微提升词法权重；普通语义提问保留默认权重。"""
    if _LEXICAL_QUERY_RE.search(query or ""):
        return max(0.35, base_weight - 0.1)
    return base_weight


def expand_subqueries(query: str) -> list[str]:
    """零 LLM 开销的对比题拆解：把“A 与 B 的区别/关系”补入子实体查询。"""
    cleaned = (query or "").strip()
    match = _COMPARE_QUERY_RE.search(cleaned)
    if not match:
        return [cleaned]
    left = _QUERY_PREFIX_RE.sub("", match.group(1)).strip(" ，,。；;：:？?")
    right = match.group(2).strip(" ，,。；;：:？?")
    queries = [cleaned]
    for entity in (left, right):
        if len(entity) >= 2 and entity not in queries:
            queries.append(entity)
    return queries


def _doc_key(doc: Document) -> str:
    parent = doc.metadata.get("parent_id") or doc.metadata.get("title", "")
    return f"{parent}|{doc.page_content[:80]}"


class FusionRetriever(BaseRetriever):
    """并行双路检索 + 自适应混合融合（RRF + 相对分组合），向量路失败自动退化为纯 BM25。"""

    vector: BaseRetriever
    bm25: BaseRetriever
    vector_weight: float = 0.5
    c: int = 60
    k: int = 36
    method: str = "hybrid"

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        merged: dict[str, Document] = {}
        ranks: dict[str, dict[str, int]] = {}

        with ThreadPoolExecutor(max_workers=2) as pool:
            vec_future = pool.submit(self.vector.invoke, query)
            bm_future = pool.submit(self.bm25.invoke, query)
            vec_docs = vec_future.result()
            bm_docs = bm_future.result()

        for rank, doc in enumerate(vec_docs, 1):
            key = _doc_key(doc)
            merged[key] = doc
            ranks.setdefault(key, {})["vector"] = rank

        for rank, doc in enumerate(bm_docs, 1):
            key = _doc_key(doc)
            if key in merged:
                existing = merged[key]
                updated_meta = {
                    **existing.metadata,
                    "bm25_raw": doc.metadata.get("bm25_raw"),
                    "bm25_score": doc.metadata.get("bm25_score"),
                }
                merged[key] = Document(page_content=existing.page_content, metadata=updated_meta)
            else:
                merged[key] = doc
            ranks.setdefault(key, {})["bm25"] = rank

        if not merged:
            return []

        w_vec = _adaptive_vector_weight(query, self.vector_weight)
        w_bm = 1.0 - w_vec
        max_bm_raw = max(
            (float(doc.metadata.get("bm25_raw") or 0.0) for doc in merged.values()),
            default=0.0,
        )

        preliminary: list[tuple[float, float, Document]] = []
        max_rrf = 0.0
        for key, doc in merged.items():
            entry = ranks[key]
            rrf = 0.0
            vector_rank = entry.get("vector")
            bm25_rank = entry.get("bm25")
            if vector_rank:
                rrf += w_vec / (self.c + vector_rank)
            if bm25_rank:
                rrf += w_bm / (self.c + bm25_rank)
            if rrf > max_rrf:
                max_rrf = rrf

            metadata = dict(doc.metadata)
            vector_score = float(metadata.get("vector_score", 0.0) or 0.0)
            bm25_score = float(metadata.get("bm25_score", 0.0) or 0.0)
            bm25_raw = float(metadata.get("bm25_raw", 0.0) or 0.0)
            bm_norm = (bm25_raw / max_bm_raw) if max_bm_raw > 0 else bm25_score
            cc_score = w_vec * vector_score + w_bm * bm_norm

            # 对外分数保持 0~1 可比分数语义，避免破坏 MIN_RELEVANCE 阈值判断。
            if vector_score and bm25_score:
                comparable = 0.7 * vector_score + 0.3 * bm25_score
            else:
                comparable = vector_score or bm25_score
            metadata["score"] = comparable
            preliminary.append((rrf, cc_score, Document(page_content=doc.page_content, metadata=metadata)))

        mode = (self.method or "hybrid").lower()
        scored: list[tuple[float, Document]] = []
        for rrf, cc_score, doc in preliminary:
            rrf_norm = (rrf / max_rrf) if max_rrf > 0 else 0.0
            if mode == "rrf":
                rank_score = rrf
            elif mode == "cc":
                rank_score = cc_score
            else:
                rank_score = 0.6 * rrf_norm + 0.4 * cc_score
            doc.metadata["fusion_score"] = rank_score
            scored.append((rank_score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[: self.k]]


def _char_bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"\s+", "", clean_for_index(text)).lower()
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def deduplicate_documents(documents: list[Document], top_k: int, threshold: float = 0.72) -> list[Document]:
    """Rerank 后近重复折叠：跨教材雷同段降权让位给互补片段，不足 top_k 时顺序补齐。"""
    if len(documents) <= 1:
        return documents
    selected: list[Document] = []
    selected_grams: list[set[str]] = []
    deferred: list[Document] = []
    for doc in documents:
        grams = _char_bigrams(doc.page_content)
        redundant = False
        if grams:
            for existing in selected_grams:
                union = len(grams | existing)
                if union and (len(grams & existing) / union) >= threshold:
                    redundant = True
                    break
        if redundant:
            deferred.append(doc)
        else:
            selected.append(doc)
            selected_grams.append(grams)
    if len(selected) < top_k and deferred:
        need = top_k - len(selected)
        selected.extend(deferred[:need])
        deferred = deferred[need:]
    return selected + deferred


def _retrieve_candidates(retriever: FusionRetriever, query: str) -> list[Document]:
    subqueries = expand_subqueries(query)
    if len(subqueries) == 1:
        return retriever.invoke(subqueries[0])
    merged: dict[str, Document] = {}
    for idx, subq in enumerate(subqueries):
        for doc in retriever.invoke(subq):
            key = _doc_key(doc)
            weight = 1.0 if idx == 0 else 0.9
            weighted_fusion = float(doc.metadata.get("fusion_score", 0.0) or 0.0) * weight
            existing = merged.get(key)
            if existing is None or weighted_fusion > float(existing.metadata.get("_subq_rank", 0.0)):
                meta = {**doc.metadata, "_subq_rank": weighted_fusion}
                merged[key] = Document(page_content=doc.page_content, metadata=meta)
    ranked = sorted(
        merged.values(),
        key=lambda d: float(d.metadata.get("_subq_rank", 0.0)),
        reverse=True,
    )
    return ranked[: retriever.k]


def rerank_documents(payload: dict) -> dict:
    """Runnable：把融合候选交给千问重排，失败保留原顺序。"""
    query = payload["query"]
    documents: list[Document] = payload["documents"]
    if not documents:
        return payload
    order = rerank(query, [doc.page_content for doc in documents], top_n=len(documents))
    if not order:
        return payload
    reranked = []
    for index, relevance in order:
        metadata = dict(documents[index].metadata)
        metadata["relevance"] = float(relevance)
        reranked.append(Document(page_content=documents[index].page_content, metadata=metadata))
    return {**payload, "documents": reranked}


def records_from_documents(documents: list[Document]) -> list[dict]:
    records = []
    for document in documents:
        metadata = dict(document.metadata)
        title = metadata.pop("title", "")
        score = float(metadata.pop("relevance", metadata.pop("score", 0.0)))
        records.append(
            {
                "title": title,
                "content": document.page_content,
                "score": score,
                "metadata": metadata,
            }
        )
    return records


def recall_depth() -> int:
    """两路粗排的默认召回深度（80）；可通过 RECALL_DEPTH 环境变量覆盖。"""
    value = os.getenv("RECALL_DEPTH", "").strip()
    if value.isdigit() and int(value) > 0:
        return int(value)
    return 80


def rerank_candidate_limit(top_k: int) -> int:
    """送入 Rerank 的候选数（默认 max(36, top_k * 6)）；可通过 RERANK_CANDIDATES 覆盖。"""
    value = os.getenv("RERANK_CANDIDATES", "").strip()
    if value.isdigit() and int(value) > 0:
        return int(value)
    return max(36, top_k * 6)


class EmptyRetriever(BaseRetriever):
    """关闭向量检索时用的空召回器（纯 BM25 模式）。"""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return []


_EMBEDDINGS_CACHE: dict[str, Any] = {"key": None, "instance": None}
_EMBEDDINGS_LOCK = threading.Lock()


def _get_embeddings() -> QwenEmbeddings:
    key = (
        os.getenv("EMBEDDING_API_KEY") or os.getenv("QWEN_API_KEY") or os.getenv("OPENAI_API_KEY") or "",
        os.getenv("EMBEDDING_BASE_URL") or os.getenv("QWEN_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "",
        os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    )
    with _EMBEDDINGS_LOCK:
        if _EMBEDDINGS_CACHE["key"] != key or _EMBEDDINGS_CACHE["instance"] is None:
            _EMBEDDINGS_CACHE["key"] = key
            _EMBEDDINGS_CACHE["instance"] = QwenEmbeddings()
        return _EMBEDDINGS_CACHE["instance"]


def build_retriever(top_k: int, subject: str | None = None) -> FusionRetriever:
    depth = recall_depth()
    use_vector = os.getenv("USE_QDRANT", "1") == "1"
    vector: BaseRetriever = (
        QdrantRetriever(embeddings=_get_embeddings(), k=depth, subject=subject)
        if use_vector
        else EmptyRetriever()
    )
    return FusionRetriever(
        vector=vector,
        bm25=Bm25Retriever(k=depth, subject=subject),
        vector_weight=float(os.getenv("RRF_VECTOR_WEIGHT", "0.5")),
        c=int(os.getenv("RRF_K", "60")),
        k=rerank_candidate_limit(top_k),
        method=os.getenv("FUSION_METHOD", "hybrid"),
    )


# ---- 两个 LCEL 链：改写、生成 ----
rewrite_chain = REWRITE_PROMPT | chat_llm(temperature=0, max_tokens=0) | StrOutputParser()
answer_chain = ANSWER_PROMPT | chat_llm(temperature=0.2) | StrOutputParser()

_FOLLOWUP_CUE_RE = re.compile(r"(它|这|那|上述|该|前者|后者|第[一二三四五六七八九十\d]|它们|两者|二者|同样|呢$)")
_QA_CACHE_LOCK = threading.Lock()
_QA_CACHE: OrderedDict[tuple[str, str, int, Any], dict] = OrderedDict()


def _index_version() -> Any:
    try:
        st = INDEX_PATH.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def needs_condense(history: list[dict], question: str) -> bool:
    """仅当存在对话历史且当前问题包含指代/追问词或过短时才调 LLM 改写。"""
    if not history:
        return False
    if env_bool("CONDENSE_ALWAYS", False):
        return True
    cleaned = (question or "").strip()
    if len(cleaned) < 6:
        return True
    return bool(_FOLLOWUP_CUE_RE.search(cleaned))


def condense(history: list[dict], question: str) -> str:
    if not needs_condense(history, question):
        return question
    dialogue = "\n".join(
        f"{'用户' if item.get('role') == 'user' else '助手'}：{str(item.get('content', ''))[:300]}"
        for item in history[-4:]
    )
    try:
        rewritten = rewrite_chain.invoke({"history": dialogue, "question": question}).strip()
        rewritten = re.sub(r"^(改写[:：]?)", "", rewritten).strip().strip('"“”').splitlines()[0]
        return rewritten or question
    except Exception as exc:
        logger.warning("问题改写失败，使用原问题：%s", str(exc)[:160])
        return question


def _cancelled_reply(partial: str, best: float, query: str) -> dict:
    return {
        "mode": "cancelled",
        "answer": partial,
        "citations": [],
        "sources": [],
        "grounded": False,
        "best_score": round(best, 4),
        "question_used": query,
    }


def _trim_history(history: list[dict], max_turns: int = 4) -> list[dict]:
    max_chars = max(80, env_int("MAX_HISTORY_CHARS_PER_MSG", 300))
    trimmed: list[dict] = []
    for item in history[-max_turns:]:
        role = item.get("role", "user")
        if role not in {"user", "assistant"}:
            continue
        content = str(item.get("content", ""))
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + "…"
        trimmed.append({"role": role, "content": content})
    return trimmed


def format_context(citations: list[dict], max_chars: int | None = None) -> str:
    """按总字符预算拼接引用资料，避免多条长父块把输入 Token 撑爆。"""
    budget = max_chars if max_chars is not None else max(600, env_int("MAX_CONTEXT_CHARS", 3600))
    blocks: list[str] = []
    used = 0
    for item in citations:
        header = f"[{item['id']}] 来源：{item['title']}（{item['heading'] or '正文'}）\n"
        body = str(item.get("text", ""))
        block = header + body
        if not blocks and len(block) > budget:
            blocks.append(header + body[: max(100, budget - len(header))])
            break
        sep = 2 if blocks else 0
        if used + sep + len(block) > budget:
            remaining = budget - used - sep - len(header)
            if remaining >= 180:
                blocks.append(header + body[:remaining].rstrip() + "…")
            break
        blocks.append(block)
        used += sep + len(block)
    return "\n\n".join(blocks)


def answer(
    question: str,
    history: list[dict] | None = None,
    top_k: int = 6,
    debug: bool = False,
    progress=None,
    on_token=None,
    subject: str | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """执行一次 LCEL 问答，返回与旧接口一致的字段。"""
    history = history or []
    question = (question or "").strip()

    # 1) 寒暄/选股等意图分流（不检索）
    small_talk = small_talk_reply(question)
    if small_talk:
        return {"mode": "chat", "answer": small_talk, "citations": [], "sources": [], "grounded": True,
                "best_score": 0.0, "question_used": question}
    if ADVICE_RE.search(question):
        return {"mode": "refuse", "answer": "本知识库只覆盖银行考试资料，不提供选股、买卖或投资建议。",
                "citations": [], "sources": [], "grounded": False, "best_score": 0.0,
                "question_used": question, "reason": "policy"}

    cache_limit = env_int("QA_CACHE_SIZE", 64)
    cache_key = (question, (subject or "").strip(), top_k, _index_version())
    if cache_limit > 0 and not history and not debug:
        with _QA_CACHE_LOCK:
            cached = _QA_CACHE.get(cache_key)
            if cached is not None:
                _QA_CACHE.move_to_end(cache_key)
                logger.info("命中单轮问答缓存（0 LLM Token）：%s", question[:40])
                return dict(cached)

    # 2) LCEL：按需改写 → 对比拆解 + 并行双路检索 → 重排 → 近重复折叠
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_reply("", 0.0, question)
    if progress:
        progress("正在检索相关资料…")
    search_query = condense(history, question)
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_reply("", 0.0, search_query)
    retriever = build_retriever(top_k, subject=subject)

    def _rerank_if_active(payload: dict) -> dict:
        if cancel_event is not None and cancel_event.is_set():
            return payload
        return rerank_documents(payload)

    retrieval = RunnablePassthrough.assign(
        documents=RunnableLambda(lambda payload: _retrieve_candidates(retriever, payload["query"]))
    ) | RunnableLambda(_rerank_if_active)
    retrieved = retrieval.invoke({"query": search_query})
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_reply("", 0.0, search_query)
    documents: list[Document] = deduplicate_documents(retrieved["documents"], top_k=max(1, top_k))
    # 重排覆盖整个候选池，去冗余后对外保留前 top_k
    records = records_from_documents(documents[: max(1, top_k)])

    threshold = float(os.getenv("MIN_RELEVANCE", "0.35"))
    best = max((float(record.get("score", 0) or 0) for record in records), default=0.0)
    fifth = float(records[min(4, len(records) - 1)].get("score", 0) or 0) if len(records) >= 2 else best
    peak_confident = (
        len(records) >= 2
        and best >= float(os.getenv("PEAK_CONFIDENCE_SCORE", "0.78"))
        and (best - fifth) >= 0.15
    )
    weak = (
        bool(records)
        and best < float(os.getenv("WEAK_EVIDENCE_SCORE", "0.85"))
        and not peak_confident
        and not has_evidence(records, search_query)
    )
    if not records or best < threshold or weak:
        if progress:
            progress("没有找到足够相关的依据，正在整理答复…")
        return {
            "mode": "refuse",
            "answer": "知识库中没有找到依据。",
            "citations": [],
            "sources": [],
            "grounded": False,
            "best_score": round(best, 4),
            "threshold": threshold,
            "question_used": search_query,
            "reason": "weak_evidence" if weak else "low_score",
        }

    # 3) 引用 + 校验
    if cancel_event is not None and cancel_event.is_set():
        return _cancelled_reply("", best, search_query)
    if progress:
        progress("已找到相关资料，正在生成答案…")
    citations = build_citations(records, search_query)
    # 4) LCEL 生成链（受总上下文与历史长度预算控制）
    messages = _trim_history(history, max_turns=4)
    context_text = format_context(citations)
    chain_input = {"context": context_text, "question": question, "history": messages}
    active_chain = answer_chain
    max_out = env_int("MAX_OUTPUT_TOKENS", 0)
    if max_out > 0:
        active_chain = ANSWER_PROMPT | chat_llm(temperature=0.2, max_tokens=max_out) | StrOutputParser()
    if on_token:
        chunks = []
        for chunk in active_chain.stream(chain_input):
            if cancel_event is not None and cancel_event.is_set():
                return _cancelled_reply("".join(chunks), best, search_query)
            if chunk:
                chunks.append(chunk)
                on_token(chunk)
        text = "".join(chunks)
    else:
        text = active_chain.invoke(chain_input)
    logger.info(
        "Token预算统计 | q=%s | context_chars=%d | history_turns=%d | answer_chars=%d",
        question[:30],
        len(context_text),
        len(messages),
        len(text),
    )
    if progress:
        progress("答案已生成，正在检查引用编号和主张覆盖…")
    text = format_answer_markdown(text)
    text, citations, citation_check = validate_citations(text, citations)
    citation_check["support_review"] = "disabled"
    if progress:
        progress("引用检查完成，正在发送答案…")

    public_citations = [
        {
            "id": item["id"],
            "title": item["title"],
            "heading": item["heading"],
            "score": item["score"],
            "snippet": item["snippet"],
            "full_text": item.get("full_text", ""),
            "source_path": item.get("source_path") or source_path_for(item["title"]),
            "parent_id": item.get("parent_id", ""),
            "page": item.get("page"),
            "page_end": item.get("page_end"),
            "page_estimated": item.get("page_estimated", False),
            "pdf_url": item.get("pdf_url", ""),
            "page_image_url": item.get("page_image_url", ""),
            "has_image": bool(item.get("has_image", False)),
        }
        for item in citations
    ]
    if debug:
        # 评测需要判断“被引用的整节里有没有考点”，snippet 只有 150 字可能截掉，
        # 所以只在 debug 时附带父块全文，避免正常响应变大。
        for public, item in zip(public_citations, citations):
            public["context"] = item.get("text", "")
    payload = {
        "mode": "answer",
        "answer": text,
        "citations": public_citations,
        "sources": [{"title": item["title"], "score": item["score"]} for item in citations],
        "grounded": True,
        "best_score": round(best, 4),
        "threshold": threshold,
        "question_used": search_query,
        "citation_check": citation_check,
    }
    if debug:
        payload["retrieved"] = [
            {
                "title": record.get("title"),
                "heading": (record.get("metadata") or {}).get("heading", ""),
                "score": round(float(record.get("score", 0) or 0), 4),
                "content": record.get("content", ""),
            }
            for record in records
        ]
    elif cache_limit > 0 and not history:
        with _QA_CACHE_LOCK:
            _QA_CACHE[cache_key] = dict(payload)
            _QA_CACHE.move_to_end(cache_key)
            while len(_QA_CACHE) > cache_limit:
                _QA_CACHE.popitem(last=False)
    return payload
