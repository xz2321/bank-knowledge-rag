"""知识库检索核心：领域词典 + jieba 分词 + BM25 倒排与短语提权。

供在线问答（lc_rag / qa_assistant）和向量混合检索（hybrid_retriever）共用，
不再提供独立的 HTTP 服务。
"""
from __future__ import annotations

import heapq
import json
import logging
import math
import os
import pickle
import re
import threading
import warnings
from pathlib import Path
from typing import Any

from config import load_env

ROOT = Path(__file__).resolve().parents[1]
load_env()
INDEX_PATH = Path(os.getenv("KB_INDEX_PATH", str(ROOT / "knowledge_base_output" / "local_index.json")))


def load_chunks() -> list[dict[str, Any]]:
    if not INDEX_PATH.exists():
        return []
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


# ---- HTML 表格清洗与上下文检索文本 ----
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TABLE_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_TABLE_RE = re.compile(r"<table[^>]*>(.*?)</table>", re.IGNORECASE | re.DOTALL)
_SPACE_RE = re.compile(r"\s+")


def clean_for_index(text: str) -> str:
    """清洗检索用文本：抽出 HTML 表格单元格内容、去掉标签与多余空白（不改变展示用原文）。"""
    if not text:
        return ""

    def _replace_table(match: re.Match) -> str:
        cells = [
            _SPACE_RE.sub(" ", _HTML_TAG_RE.sub(" ", cell)).strip()
            for cell in _TABLE_CELL_RE.findall(match.group(1))
        ]
        return " " + " ".join(c for c in cells if c) + " "

    cleaned = _TABLE_RE.sub(_replace_table, text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def embedding_text(item: dict[str, Any]) -> str:
    """构造带学科、书名与章节前缀的向量检索文本，弥补子块脱离标题后的语义缺失。"""
    metadata = item.get("metadata") or {}
    subject = str(metadata.get("subject", "")).strip()
    title = str(item.get("title", "")).strip()
    heading = str(metadata.get("heading", "")).strip()
    prefix_parts = []
    if subject:
        prefix_parts.append(f"[{subject}]")
    if title:
        prefix_parts.append(title)
    header = " ".join(prefix_parts)
    if heading:
        header = f"{header} | {heading}" if header else heading
    body = clean_for_index(str(item.get("content", "")))
    return f"{header}\n{body}".strip() if header else body


# ---- 分词：jieba（搜索引擎模式）+ 领域词典 + 停用词 ----
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import jieba

jieba.setLogLevel(logging.WARNING)

DOMAIN_TERMS: tuple[str, ...] = (
    "杜邦分析法", "权益乘数", "权责发生制", "收付实现制", "资本充足率",
    "核心一级资本", "存款准备金率", "法定存款准备金率", "超额存款准备金率",
    "流动比率", "速动比率", "现金比率", "净资产收益率", "总资产净利率",
    "资产负债率", "产权比率", "利息保障倍数", "总资产周转率", "存货周转率",
    "应收账款周转率", "营业利润增长率", "营业利润", "利润总额", "净利润",
    "加权平均资本成本", "需求价格弹性", "需求交叉弹性", "需求收入弹性",
    "货币乘数", "基础货币", "再贴现率", "公开市场操作", "常备借贷便利",
    "中期借贷便利", "巴塞尔协议", "存款保险制度", "客户尽职调查",
    "反洗钱", "大额交易", "可疑交易", "长期待摊费用", "所有者权益",
    "现金流量表", "资产负债表", "利润表", "企业价值最大化", "股东财富最大化",
    "利润最大化", "商业银行", "中央银行", "货币制度", "货币供应量",
    "流动性偏好", "费雪方程式", "剑桥方程式", "凯恩斯", "边际消费倾向",
    "机会成本", "沉没成本", "边际效用", "无差异曲线", "完全竞争市场",
    "垄断竞争", "寡头垄断", "通货膨胀", "菲利普斯曲线", "国际收支",
    "外汇储备", "汇率制度", "购买力平价", "利率平价", "系统性风险",
    "非系统性风险", "信用风险", "市场风险", "操作风险", "流动性风险",
    "财务管理", "会计假设", "会计信息质量要求", "谨慎性", "实质重于形式",
    "集权与分权", "内部控制", "公司治理", "SWOT分析", "波特五力模型",
    "市场细分", "目标市场", "产品生命周期", "行政处罚", "诉讼时效",
    "担保物权", "抵押权", "质权", "留置权", "不当得利", "无因管理",
)

for _term in DOMAIN_TERMS:
    jieba.add_word(_term, freq=20000)

STOPWORDS = frozenset(
    "的 了 是 在 和 与 及 或 也 就 都 而 其 这 那 有 为 以 于 对 从 到 被 把 吗 呢 吧 啊 之 者 所 如 若 则 且 等 "
    "我 你 他 她 它 我们 你们 他们 什么 怎么 如何 哪些 多少 为什么 一个 一种 这个 那个 这些 那些 "
    "以及 并且 因为 所以 但是 如果 虽然 然后 还是 就是 不是 没有 已经 可以".split()
)

_ABBR_RE = re.compile(r"[a-z]{2,10}|[a-z]+\d+")
_CORE_SUFFIX_RE = re.compile(
    r"(?:是什么|有哪些|怎么理解|怎么计算|怎么算|包括哪些内容|分为哪几类|反映什么|有什么区别|的计算公式|的定义|[？?！!。，,\s])+$"
)


def terms(text: str) -> list[str]:
    """jieba 搜索引擎模式分词，保留英文/字母数字缩写，去掉停用词和纯标点。"""
    lowered = (text or "").lower()
    tokens = jieba.lcut_for_search(lowered)
    result: list[str] = []
    seen_abbrs: set[str] = set()
    for token in tokens:
        token = token.strip()
        if not token or token in STOPWORDS:
            continue
        if not re.search(r"[0-9a-z\u4e00-\u9fff]", token):
            continue
        result.append(token)
        if _ABBR_RE.fullmatch(token):
            seen_abbrs.add(token)
    for abbr in _ABBR_RE.findall(lowered):
        if abbr not in STOPWORDS and abbr not in seen_abbrs:
            result.append(abbr)
            seen_abbrs.add(abbr)
    return result


# ---- BM25 倒排索引 + 标题/核心短语精确提权 ----
K1 = 1.2
B = 0.75
CACHE_VERSION = 3


def _searchable_parts(item: dict[str, Any]) -> tuple[str, str]:
    metadata = item.get("metadata") or {}
    heading = str(metadata.get("heading", "")).strip().lower()
    body = clean_for_index(str(item.get("content", ""))).lower()
    return heading, (f"{heading} {body}".strip() if heading else body)


class _Bm25Index:
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.postings: dict[str, dict[int, int]] = {}
        self.lengths: list[int] = []
        self.subjects: list[str] = []
        self.headings: list[str] = []
        self.searchable_texts: list[str] = []

        for index, item in enumerate(chunks):
            metadata = item.get("metadata") or {}
            self.subjects.append(str(metadata.get("subject", "")).strip())
            heading, full_text = _searchable_parts(item)
            self.headings.append(heading)
            self.searchable_texts.append(full_text)

            tokens = terms(clean_for_index(str(item.get("content", ""))))
            self.lengths.append(len(tokens))
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, tf in counts.items():
                self.postings.setdefault(token, {})[index] = tf

        self.total = len(chunks) or 1
        self.avgdl = (sum(self.lengths) / self.total) or 1.0
        self.df = {token: len(postings) for token, postings in self.postings.items()}

    @classmethod
    def from_state(cls, chunks: list[dict[str, Any]], state: dict[str, Any]) -> "_Bm25Index":
        index = cls.__new__(cls)
        index.chunks = chunks
        index.postings = state["postings"]
        index.lengths = state["lengths"]
        index.total = state["total"]
        index.avgdl = state["avgdl"]
        index.df = state["df"]
        index.subjects = [str((item.get("metadata") or {}).get("subject", "")).strip() for item in chunks]
        parts = [_searchable_parts(item) for item in chunks]
        index.headings = [h for h, _ in parts]
        index.searchable_texts = [t for _, t in parts]
        return index

    def state(self) -> dict[str, Any]:
        return {
            "postings": self.postings,
            "lengths": self.lengths,
            "total": self.total,
            "avgdl": self.avgdl,
            "df": self.df,
        }

    def idf(self, token: str) -> float:
        df = self.df.get(token, 0)
        return math.log(1 + (self.total - df + 0.5) / (df + 0.5))

    def raw_scores(self, query: str) -> list[float]:
        scores = [0.0] * len(self.chunks)
        query_tokens = set(terms(query))
        abbr_boosts: list[tuple[re.Pattern[str], float, dict[int, int]]] = []
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf(token)
            for index, tf in postings.items():
                denominator = tf + K1 * (1 - B + B * self.lengths[index] / self.avgdl)
                scores[index] += idf * tf * (K1 + 1) / denominator
            if _ABBR_RE.fullmatch(token) and len(token) >= 2:
                abbr_boosts.append(
                    (re.compile(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"), 0.35 * idf, postings)
                )

        for pattern, boost, postings in abbr_boosts:
            for index in postings:
                if pattern.search(self.searchable_texts[index]):
                    scores[index] += boost

        # 提取问句核心主题短语（去掉常见问法尾巴），若在正文中连续命中或出现在章节标题中则提权。
        core = _CORE_SUFFIX_RE.sub("", (query or "").strip()).strip().lower()
        if len(core) >= 3 and re.search(r"[0-9a-z\u4e00-\u9fff]", core):
            for index in range(len(self.chunks)):
                if scores[index] <= 0:
                    continue
                if core in self.headings[index]:
                    scores[index] += 2.0
                elif core in self.searchable_texts[index]:
                    scores[index] += 1.5
        return scores


_CACHE: dict[str, Any] = {"key": None, "index": None}
_CACHE_LOCK = threading.Lock()
CACHE_PATH = INDEX_PATH.parent / "bm25_cache.pkl"


def bm25_index() -> _Bm25Index:
    with _CACHE_LOCK:
        key = (INDEX_PATH.stat().st_mtime_ns, INDEX_PATH.stat().st_size) if INDEX_PATH.exists() else None
        if _CACHE["key"] == key and _CACHE["index"] is not None:
            return _CACHE["index"]
        chunks = load_chunks()
        index = None
        if CACHE_PATH.exists():
            try:
                with CACHE_PATH.open("rb") as handle:
                    cached = pickle.load(handle)
                if cached.get("version") == CACHE_VERSION and cached.get("key") == key:
                    index = _Bm25Index.from_state(chunks, cached["state"])
            except Exception:
                index = None
        if index is None:
            index = _Bm25Index(chunks)
            try:
                with CACHE_PATH.open("wb") as handle:
                    pickle.dump({"version": CACHE_VERSION, "key": key, "state": index.state()}, handle)
            except Exception:
                pass
        _CACHE["index"] = index
        _CACHE["key"] = key
        return index


def list_subjects() -> list[str]:
    """返回当前索引中全部非空学科分类（去重排序）。"""
    index = bm25_index()
    return sorted({s for s in index.subjects if s})


def saturate(raw: float) -> float:
    """把无上限的 BM25 分数压到 0~1，便于融合和阈值判断。"""
    return raw / (raw + 4.0) if raw > 0 else 0.0


def score(query: str, content: str) -> float:
    """单篇内容的 BM25 分（用全局 idf 与平均长度），供混合检索与挑句使用。"""
    index = bm25_index()
    tokens = terms(clean_for_index(content))
    if not tokens:
        return 0.0
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    raw = 0.0
    for token in set(terms(query)):
        tf = counts.get(token)
        if not tf:
            continue
        denominator = tf + K1 * (1 - B + B * len(tokens) / index.avgdl)
        raw += index.idf(token) * tf * (K1 + 1) / denominator
    return saturate(raw)


def bm25_search(query: str, limit: int = 20, subject: str | None = None) -> list[tuple[int, dict, float]]:
    """独立的 BM25 倒排召回：返回 [(chunk 下标, chunk, BM25 原始分)]，支持按学科过滤。"""
    index = bm25_index()
    scores = index.raw_scores(query)
    subject_filter = (subject or "").strip()
    nonzero = [
        (scores[pos], pos)
        for pos in range(len(scores))
        if scores[pos] > 0 and (not subject_filter or index.subjects[pos] == subject_filter)
    ]
    top_pairs = heapq.nlargest(max(1, limit), nonzero, key=lambda pair: pair[0])
    return [(pos, index.chunks[pos], raw) for raw, pos in top_pairs]
