"""Optional Qdrant hybrid retriever with contextual embeddings and incremental sync.

Embedding requires an OpenAI-compatible embeddings endpoint (DeepSeek chat does
not provide embeddings). Set EMBEDDING_BASE_URL, EMBEDDING_API_KEY and
EMBEDDING_MODEL before building the collection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import threading
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from config import get_logger
from retrieval import bm25_search, embedding_text, load_chunks, score
from rerank import rerank

logger = get_logger("hybrid_retriever")

ROOT = Path(__file__).resolve().parents[1]
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", str(ROOT / "knowledge_base_output" / "qdrant")))
COLLECTION = os.getenv("QDRANT_COLLECTION", "bank_knowledge")
EMBEDDING_SCHEMA_VERSION = 2


def embedding_client():
    from openai import OpenAI
    return OpenAI(
        api_key=os.getenv("EMBEDDING_API_KEY") or os.getenv("QWEN_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("EMBEDDING_BASE_URL") or os.getenv("QWEN_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
    )


def embed(client, texts: list[str]) -> list[list[float]]:
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    return [item.embedding for item in client.embeddings.create(model=model, input=texts).data]


_CLIENT: QdrantClient | None = None
QDRANT_LOCK = threading.RLock()


def qdrant_client() -> QdrantClient:
    """复用同一个本地客户端：本地模式同一时间只允许一个进程打开存储目录。"""
    global _CLIENT
    if _CLIENT is None:
        try:
            _CLIENT = QdrantClient(path=str(QDRANT_PATH))
        except RuntimeError as exc:
            raise RuntimeError(
                f"向量库被占用（{QDRANT_PATH}）。本地 Qdrant 同一时间只能被一个进程打开，"
                "重建索引前请先停掉 8090 问答服务。"
            ) from exc
    return _CLIENT


def _reset_store() -> None:
    """清空本地向量库目录。

    注意：qdrant 本地模式里 delete_collection + create_collection 并不会真的清掉旧点
    （实测重建后 count 仍保留旧数据），所以直接关闭客户端并删除存储目录。
    """
    global _CLIENT
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:
            pass
        _CLIENT = None
    if QDRANT_PATH.exists():
        shutil.rmtree(QDRANT_PATH, ignore_errors=True)


def _meta_path() -> Path:
    return QDRANT_PATH / "_meta.json"


def _write_meta(model: str, count: int) -> None:
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    _meta_path().write_text(
        json.dumps(
            {
                "schema_version": EMBEDDING_SCHEMA_VERSION,
                "model": model,
                "count": count,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def chunk_point_id(item: dict, duplicate_index: int = 0) -> str:
    """基于来源、章节和内容生成确定性 UUID，增删其它文档时未变动的分块 ID 保持不变。"""
    metadata = item.get("metadata") or {}
    content_hash = hashlib.sha1(str(item.get("content", "")).encode("utf-8")).hexdigest()
    fingerprint = (
        f"{metadata.get('source', '')}|{metadata.get('parent_id', '')}|"
        f"{metadata.get('heading', '')}|{duplicate_index}|{content_hash}"
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, fingerprint))


def _assign_point_ids(chunks: list[dict]) -> list[tuple[str, dict]]:
    seen: dict[str, int] = {}
    pairs: list[tuple[str, dict]] = []
    for item in chunks:
        metadata = item.get("metadata") or {}
        base = (
            f"{metadata.get('source', '')}|{metadata.get('parent_id', '')}|"
            f"{metadata.get('heading', '')}|{hashlib.sha1(str(item.get('content', '')).encode('utf-8')).hexdigest()}"
        )
        dup_idx = seen.get(base, 0)
        seen[base] = dup_idx + 1
        pairs.append((chunk_point_id(item, duplicate_index=dup_idx), item))
    return pairs


def _existing_point_ids(qdrant: QdrantClient) -> set[str]:
    ids: set[str] = set()
    offset = None
    while True:
        points, next_offset = qdrant.scroll(
            COLLECTION,
            limit=500,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for point in points:
            ids.add(str(point.id))
        if next_offset is None:
            break
        offset = next_offset
    return ids


def build(incremental: bool = False) -> dict[str, int | str]:
    chunks = load_chunks()
    if not chunks:
        raise RuntimeError("local_index.json 为空，请先运行 build_local_index.py")

    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    batch_size = max(1, int(os.getenv("EMBEDDING_BATCH", "20")))
    pairs = _assign_point_ids(chunks)
    id_to_item = dict(pairs)

    can_incremental = False
    existing_ids: set[str] = set()
    if incremental and _meta_path().is_file():
        try:
            meta = json.loads(_meta_path().read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        if meta.get("schema_version") == EMBEDDING_SCHEMA_VERSION and meta.get("model") == model:
            with QDRANT_LOCK:
                qdrant = qdrant_client()
                if qdrant.collection_exists(COLLECTION):
                    existing_ids = _existing_point_ids(qdrant)
                    can_incremental = True

    if can_incremental:
        current_ids = set(id_to_item.keys())
        added_pairs = [(pid, item) for pid, item in pairs if pid not in existing_ids]
        removed_ids = sorted(existing_ids - current_ids)

        client = embedding_client() if added_pairs else None
        added_vectors: list[list[float]] = []
        for start in range(0, len(added_pairs), batch_size):
            batch = added_pairs[start:start + batch_size]
            added_vectors.extend(embed(client, [embedding_text(item) for _, item in batch]))

        with QDRANT_LOCK:
            qdrant = qdrant_client()
            for start in range(0, len(removed_ids), 200):
                qdrant.delete(
                    COLLECTION,
                    points_selector=models.PointIdsList(points=removed_ids[start:start + 200]),
                )
            for start in range(0, len(added_pairs), batch_size):
                batch_pairs = added_pairs[start:start + batch_size]
                batch_vectors = added_vectors[start:start + batch_size]
                qdrant.upsert(
                    COLLECTION,
                    [
                        models.PointStruct(id=pid, vector=vector, payload=item)
                        for (pid, item), vector in zip(batch_pairs, batch_vectors)
                    ],
                )
            _write_meta(model, len(chunks))
        stats = {
            "mode": "incremental",
            "total": len(chunks),
            "added": len(added_pairs),
            "removed": len(removed_ids),
        }
        logger.info("Qdrant 增量同步：%s -> %s", stats, QDRANT_PATH)
        print(f"Qdrant 增量同步：{stats} -> {QDRANT_PATH}")
        return stats

    client = embedding_client()
    # 千问 embedding 单次最多 20 条，超出会报 InvalidParameter。
    # 先在锁外算完所有向量，最小化本地 Qdrant 文件锁持有时间，避免阻塞在线查询。
    all_vectors: list[list[float]] = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        all_vectors.extend(embed(client, [embedding_text(item) for _, item in batch]))
    with QDRANT_LOCK:
        _reset_store()
        qdrant = qdrant_client()
        qdrant.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=len(all_vectors[0]), distance=models.Distance.COSINE),
        )
        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start:start + batch_size]
            batch_vectors = all_vectors[start:start + batch_size]
            qdrant.upsert(
                COLLECTION,
                [
                    models.PointStruct(id=pid, vector=vector, payload=item)
                    for (pid, item), vector in zip(batch_pairs, batch_vectors)
                ],
            )
        _write_meta(model, len(chunks))
    stats = {"mode": "full", "total": len(chunks), "added": len(chunks), "removed": 0}
    logger.info("Qdrant 全量索引完成：%d 个分块 -> %s", len(chunks), QDRANT_PATH)
    print(f"Qdrant 索引完成：{len(chunks)} 个分块 -> {QDRANT_PATH}")
    return stats


def _doc_key(item: dict) -> str:
    """跨两路合并时用的去重键：同一条子块在两路里必须是同一个 key。"""
    metadata = item.get("metadata") or {}
    return f"{metadata.get('parent_id', '')}|{item.get('content', '')[:80]}"


def _subject_filter(subject: str | None) -> models.Filter | None:
    value = (subject or "").strip()
    if not value:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="metadata.subject", match=models.MatchValue(value=value))]
    )


def _rrf_retrieve(query: str, top_k: int, subject: str | None = None) -> list[dict]:
    """向量 + BM25 各自独立召回，用 RRF（倒数排名融合）合并。"""
    pool = max(20, top_k * 4)
    rrf_k = float(os.getenv("RRF_K", "60"))
    vector_weight = float(os.getenv("RRF_VECTOR_WEIGHT", "0.5"))

    # 向量排名
    client = embedding_client()
    vector = embed(client, [query])[0]
    with QDRANT_LOCK:
        hits = qdrant_client().query_points(
            COLLECTION,
            query=vector,
            query_filter=_subject_filter(subject),
            limit=pool,
            with_payload=True,
        ).points

    merged: dict[str, dict] = {}
    for rank, hit in enumerate(hits, 1):
        item = dict(hit.payload or {})
        item["score"] = item.get("score", 0.0)
        key = _doc_key(item)
        merged[key] = item
        merged[key]["_vec_rank"] = rank
        merged[key]["_vec_score"] = float(hit.score)

    # BM25 排名（独立召回，能带回向量漏掉的块）
    for rank, (_, item, raw) in enumerate(bm25_search(query, limit=pool, subject=subject), 1):
        key = _doc_key(item)
        entry = merged.setdefault(key, dict(item))
        entry["_bm_rank"] = rank
        entry["_bm_score"] = raw

    candidates = []
    for entry in merged.values():
        score_value = 0.0
        if entry.get("_vec_rank"):
            score_value += vector_weight / (rrf_k + entry["_vec_rank"])
        if entry.get("_bm_rank"):
            score_value += (1 - vector_weight) / (rrf_k + entry["_bm_rank"])
        entry["score"] = score_value
        candidates.append(entry)
    candidates.sort(key=lambda item: item["score"], reverse=True)

    shortlist = candidates[: max(top_k * 4, 20)]
    order = rerank(query, [item.get("content", "") for item in shortlist], top_n=top_k)
    if order:
        return [{**shortlist[index], "score": relevance} for index, relevance in order]
    return shortlist[:top_k]


def retrieve(query: str, top_k: int = 6, subject: str | None = None) -> list[dict]:
    if os.getenv("FUSION", "weighted").lower() == "rrf":
        return _rrf_retrieve(query, top_k, subject=subject)

    client = embedding_client()
    vector = embed(client, [query])[0]
    with QDRANT_LOCK:
        hits = qdrant_client().query_points(
            COLLECTION,
            query=vector,
            query_filter=_subject_filter(subject),
            limit=max(12, top_k * 3),
            with_payload=True,
        ).points
    candidates = []
    for hit in hits:
        item = dict(hit.payload or {})
        semantic = float(hit.score)
        lexical = score(query, item.get("content", ""))
        item["score"] = 0.7 * semantic + 0.3 * lexical
        candidates.append(item)
    candidates.sort(key=lambda item: item["score"], reverse=True)
    shortlist = candidates[: max(top_k * 4, 20)]
    order = rerank(query, [item.get("content", "") for item in shortlist], top_n=top_k)
    if order:
        return [{**shortlist[index], "score": relevance} for index, relevance in order]
    return candidates[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建或增量同步 Qdrant 向量索引")
    parser.add_argument("--full", action="store_true", help="强制全量重建集合")
    args = parser.parse_args()
    build(incremental=not args.full)
