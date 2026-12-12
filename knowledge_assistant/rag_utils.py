"""问答与引用共享纯逻辑模块（无 FastAPI 应用副作用）。

包含提示词、意图分流、片段截取、HTML 表格清洗、引用生成/校验与基于 BM25 词频的证据判断。
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from build_local_index import find_pdf
from config import load_env
from retrieval import bm25_index, score, terms

load_env()

ROOT = Path(__file__).resolve().parents[1]
SOURCES_DIR = ROOT / "knowledge_base_output" / "markdown"

SYSTEM_PROMPT = (
    "你是严谨的银行考试知识库助手。只根据给定资料回答，不要补充资料以外的知识。"
    "每条结论后面用 [编号] 标注依据，编号必须来自资料；引用内容必须直接支持对应结论，不能只因主题相近就引用。"
    "资料不足时明确回答“资料中没有找到依据”，不要编造。"
    "同一概念只解释一次，按问题直接组织答案，不要把不同来源的重复定义堆叠起来。"
    "回答简明，重点通常不超过五条。列表统一使用连续的 1. 2. 3. 格式；公式写成可读的普通文本，不要输出 LaTeX 分隔符或转义反斜杠。"
    "当用户问“怎么理解”“是什么意思”等概念题，且概念涉及公式、比例或变化关系时，优先按“直觉解释—必要公式—一个简单例子—关键分类或例外”组织，最多四点。"
    "当问题询问“有哪些”“包括哪些”“核心义务”“哪几类”或要素关系时，逐条核对资料中的全部并列要点与核心因素，不要遗漏核心项。"
    "例子可用简单假设数字演示公式，但要明确写“假设举例”，并确保只是根据给定定义做的计算，不可把假设说成资料事实。"
    "公式只保留理解所需的简式，并用一句话解释变量或正负号；不要罗列多个等价推导式。"
)

# ---- 寒暄/自我介绍：不检索、不引用，直接短回复 ----
GREETING_RE = re.compile(
    r"^(你好|您好|hi|hello|hey|嗨|哈喽|在吗|早上好|上午好|下午好|晚上好|谢谢|谢谢你|感谢|多谢|再见|拜拜)"
    r"[\s!！。.？?~～、，,]*$",
    re.IGNORECASE,
)
INTRO_RE = re.compile(r"(你是谁|你叫什么|你是什么|你能做什么|你会什么|你可以做什么|怎么用|如何使用|使用说明|帮助)$")
INTRO_TEXT = (
    "我是本地知识库的问答助手：先在你导入的资料里检索，再基于命中内容回答，并给出引用。\n\n"
    "可以直接问银行考试相关的知识点，例如：\n"
    "- 杜邦分析法的核心公式是什么\n"
    "- 货币乘数怎么算\n"
    "- 商业银行的经营原则有哪些\n\n"
    "如果资料里没有，我会直接说“没有找到依据”，不会编造。"
)

# 资料型知识库不提供投资建议/选股这类请求
ADVICE_RE = re.compile(r"(推荐.{0,6}股票|股票.{0,4}推荐|值得买|该买|买哪|怎么买|投资建议|哪只股票|炒币|基金推荐)")

SENTENCE_RE = re.compile(r"(?<=[。！？；\n])")
HTML_TAG_RE = re.compile(r"<[^>]+>")
TABLE_RE = re.compile(r"<table[^>]*>(.*?)</table>", re.IGNORECASE | re.DOTALL)
TABLE_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TABLE_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
SPACE_RE = re.compile(r"\s+")
CITATION_RE = re.compile(r"\[(\d+)\]")


def chat_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    from openai import OpenAI

    return OpenAI(api_key=key, base_url=os.getenv("OPENAI_BASE_URL") or None)


def small_talk_reply(question: str) -> str | None:
    """识别寒暄、致谢、自我介绍类请求；返回固定回复，不进入检索。"""
    cleaned = (question or "").strip()
    if not cleaned:
        return "请直接输入你的问题，例如“杜邦分析法的核心公式是什么”。"
    if GREETING_RE.match(cleaned):
        if re.search(r"(谢谢|感谢|多谢)", cleaned):
            return "不客气。还有哪个知识点要查？"
        if re.search(r"(再见|拜拜)", cleaned):
            return "再见，随时回来查资料。"
        return "你好！我是这个知识库的问答助手，直接问银行考试相关的知识点就行，例如“杜邦分析法的核心公式是什么”。"
    if INTRO_RE.search(cleaned):
        return INTRO_TEXT
    return None


def make_snippet(content: str, question: str, preferred: set[str] | None = None, width: int = 150) -> str:
    """截取引用片段：优先从命中“罕见查询词”的位置开始，避免只看到无关碎片。"""
    flat = re.sub(r"\s+", " ", content or "")
    tokens = preferred or {token for token in set(terms(question)) if len(token) >= 2}
    positions = [flat.find(token) for token in tokens if len(token) >= 2]
    positions = [value for value in positions if value >= 0]
    if not positions:
        positions = [flat.find(token) for token in set(terms(question))]
        positions = [value for value in positions if value >= 0]
    if not positions:
        return flat[:width]
    start = max(0, min(positions) - 40)
    piece = flat[start:start + width]
    return ("…" if start > 0 else "") + piece + "…"


def best_sentence(text: str, query: str, width: int = 170) -> str:
    """从证据片段里挑与问题最相关的一句，作为引用摘要。

    直接截前 N 字容易错过答案所在句（例如“企业价值最大化”出现在小节末尾），
    所以按句子用 BM25 打分选最优句。
    """
    parts = [part.strip() for part in SENTENCE_RE.split(text or "") if part.strip()]
    # 只有标题（如“## 一、财务管理目标理论”）的句子信息量太低，优先用实体句子
    substantial = [part for part in parts if len(part) >= 20]
    candidates = substantial or parts
    if not candidates:
        return make_snippet(text, query)
    ranked = sorted(candidates, key=lambda part: score(query, part), reverse=True)
    best = ranked[0]
    # 以最优句为中心取一个窗口，避免答案落在紧邻的下一句时被截掉
    position = (text or "").find(best[:20])
    if position < 0:
        return best[:width] + ("…" if len(best) > width else "")
    start = max(0, position - 20)
    piece = (text or "")[start:start + width + 80]
    return ("…" if start > 0 else "") + piece + ("…" if len(piece) >= width else "")


def heading_from_content(content: str) -> str:
    """从子块正文里取第一个 Markdown 标题。

    合并过的小节，父块 heading 可能还是上一节的标题（如“4.营业利润增长率”），
    用子块自己的标题更准。
    """
    for line in (content or "").splitlines():
        match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if match:
            return match.group(2).strip()
    return ""


def table_to_text(html: str) -> str:
    """把 MinerU 输出的 HTML 表格转成“标签：内容；标签：内容”的可读文本。

    第一列通常是“含义/公式/特点”这类短标签，转成 `含义：…` 比直接删标签更易读。
    """
    rows: list[str] = []
    for row_html in TABLE_ROW_RE.findall(html or ""):
        cells = []
        for cell_html in TABLE_CELL_RE.findall(row_html):
            text = HTML_TAG_RE.sub(" ", cell_html)
            text = SPACE_RE.sub(" ", text).strip()
            if text:
                cells.append(text)
        if not cells:
            continue
        if len(cells) >= 2 and len(cells[0]) <= 10:
            rows.append(f"{cells[0]}：{' '.join(cells[1:])}")
        else:
            rows.append(" ".join(cells))
    return "；".join(rows)


def tables_to_text(text: str) -> str:
    """只做表格替换（不截断、不删标记），供挑句前使用，避免窗口切到半个表格。"""
    return TABLE_RE.sub(lambda match: " " + table_to_text(match.group(1)) + " ", text or "")


def clean_snippet(text: str, limit: int = 150) -> str:
    """把引用片段洗成适合展示的纯文本：表格转标签文本、去 Markdown 记号、合并空白。"""
    flat = TABLE_RE.sub(lambda match: " " + table_to_text(match.group(1)) + " ", text or "")
    flat = re.sub(r"<br\s*/?>", " ", flat, flags=re.IGNORECASE)
    flat = HTML_TAG_RE.sub(" ", flat)
    for token in ("**", "__", "`", "$$", "$", "<sub>", "</sub>", "<sup>", "</sup>"):
        flat = flat.replace(token, "")
    flat = SPACE_RE.sub(" ", flat).strip()
    # 表格里“标签 内容”被拆成两段时，补回冒号，避免片段出现“含义 杜邦分析法”
    flat = re.sub(
        r"(^|；)\s*(含义|公式|定义|特点|作用|分类|优点|缺点|注意|适用|条件|计算方式)\s+(?=\S)",
        r"\1\2：",
        flat,
    )
    # 合并小节后，正文里可能重复出现同一标题（如“（一）杜邦分析法 （一）杜邦分析法”）
    flat = re.sub(r"(.{4,40}?)(?:\s+\1)+", r"\1", flat).strip()
    if len(flat) <= limit:
        return flat
    cut = max(flat.rfind("。", 0, limit), flat.rfind("；", 0, limit), flat.rfind("！", 0, limit))
    if cut < limit * 0.5:
        cut = limit
    return flat[:cut].rstrip("，,、；; ") + "…"


def source_path_for(title: str) -> str:
    """返回引用对应的知识库文件路径（相对项目根目录）。"""
    return str((SOURCES_DIR / f"{title}.md").relative_to(ROOT))


def clean_evidence_text(text: str, limit: int = 1000) -> str:
    """清洗完整引用证据供前端按需展开查看，保留基本段落可读性。"""
    flat = TABLE_RE.sub(lambda match: "\n" + table_to_text(match.group(1)) + "\n", text or "")
    flat = re.sub(r"<br\s*/?>", " ", flat, flags=re.IGNORECASE)
    flat = HTML_TAG_RE.sub(" ", flat)
    for token in ("**", "__", "`", "$$", "$", "<sub>", "</sub>", "<sup>", "</sup>"):
        flat = flat.replace(token, "")
    lines = [SPACE_RE.sub(" ", line).strip() for line in flat.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    if len(cleaned) <= limit:
        return cleaned
    cut = max(cleaned.rfind("。", 0, limit), cleaned.rfind("\n", 0, limit), cleaned.rfind("；", 0, limit))
    if cut < limit * 0.6:
        cut = limit
    return cleaned[:cut].rstrip("，,、；; ") + "…"


def format_answer_markdown(answer: str) -> str:
    """Normalize common model formatting glitches without changing answer claims."""
    text = (answer or "").replace("\r\n", "\n").replace("\r", "\n")
    # Convert display-math blocks into one readable plain-text line.
    text = text.replace("\\\\[", "@@MATH_OPEN@@").replace("\\\\]", "@@MATH_CLOSE@@")
    text = text.replace("\\[", "@@MATH_OPEN@@").replace("\\]", "@@MATH_CLOSE@@")

    def plain_math(match: re.Match) -> str:
        formula = match.group(1).replace("\n", " ")
        formula = re.sub(r"\\text\{([^{}]*)\}", r"\1", formula)
        formula = re.sub(r"\\(Delta|delta)\b", "Δ", formula)
        formula = re.sub(r"\\cdot\b", "×", formula)
        formula = re.sub(r"\\(geq|ge)\b", "≥", formula)
        formula = re.sub(r"\\(leq|le)\b", "≤", formula)
        formula = re.sub(r"\\infty\b", "∞", formula)
        formula = formula.replace("\\_", "_").replace("\\left", "").replace("\\right", "")
        fraction = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
        while fraction.search(formula):
            formula = fraction.sub(r"(\1)/(\2)", formula)
        formula = re.sub(r"\s*=\s*", " = ", formula)
        return "`" + " ".join(formula.split()) + "`"

    text = re.sub(r"@@MATH_OPEN@@(.*?)@@MATH_CLOSE@@", plain_math, text, flags=re.DOTALL)
    # Models sometimes double-escape inline math; this UI renders equations as code.
    text = text.replace("\\\\(", "`").replace("\\\\)", "`")
    text = text.replace("\\(", "`").replace("\\)", "`")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(Delta|delta)\b", "Δ", text)
    text = re.sub(r"\\cdot\b", "×", text)
    text = re.sub(r"\\(geq|ge)\b", "≥", text)
    text = re.sub(r"\\(leq|le)\b", "≤", text)
    text = re.sub(r"\\infty\b", "∞", text)
    text = text.replace("\\_", "_").replace("\\left", "").replace("\\right", "")
    fraction = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    while fraction.search(text):
        text = fraction.sub(r"(\1)/(\2)", text)

    lines = text.split("\n")
    normalized: list[str] = []
    ordered_count = 0
    for index, line in enumerate(lines):
        if re.match(r"^\s*\d+[.)]\s*$", line):
            continue
        if not line.strip():
            previous = next((item for item in reversed(normalized) if item.strip()), "")
            following = next((item for item in lines[index + 1:] if item.strip()), "")
            if re.match(r"^\s*\d+[.)]\s+", previous) and re.match(r"^\s*\d+[.)]\s+", following):
                continue
            normalized.append("")
            continue
        match = re.match(r"^(\s*)\d+[.)]\s+(.*)$", line)
        if match:
            ordered_count += 1
            normalized.append(f"{match.group(1)}{ordered_count}. {match.group(2)}")
        else:
            normalized.append(line)
    return "\n".join(normalized).strip()


def check_citation_support(answer: str, citations: list[dict]) -> dict:
    """Flag answer sentences without citations or any lexical overlap with cited context."""
    # Markdown list renderers may place a citation marker on a line by itself.
    # Keep it attached to the preceding claim before treating line breaks as boundaries.
    answer = re.sub(r"\s*\n\s*(\[\d+\])", r" \1", answer or "")
    by_id = {int(item["id"]): item for item in citations}
    uncited: list[str] = []
    no_overlap: list[str] = []
    checked = 0
    sentence_breaks = r"(?<=[。！？!?])(?!(?:\s*\[\d+\]))\s*|[\r\n]+"
    for sentence in re.split(sentence_breaks, answer or ""):
        claim = re.sub(r"\[\d+\]", "", sentence).strip(" \t-*#")
        if any(phrase in claim for phrase in ("资料中没有找到足够依据", "资料中未能找到足够依据", "暂不作答")):
            continue
        if len(claim) < 8:
            continue
        ids = {int(value) for value in CITATION_RE.findall(sentence)} & by_id.keys()
        if not ids:
            uncited.append(claim[:100])
            continue
        checked += 1
        claim_terms = {token for token in terms(claim) if len(token) >= 2}
        evidence_terms_set = {
            token for citation_id in ids
            for token in terms(str(by_id[citation_id].get("text", "")))
            if len(token) >= 2
        }
        if claim_terms and not (claim_terms & evidence_terms_set):
            no_overlap.append(claim[:100])
    return {
        "status": "review" if uncited or no_overlap else ("checked" if checked else "not_checked"),
        "method": "sentence citation coverage and Jieba keyword overlap; not semantic verification",
        "checked_claims": checked,
        "uncited_claims": uncited,
        "no_overlap_claims": no_overlap,
    }


def validate_citations(answer: str, citations: list[dict]) -> tuple[str, list[dict], dict]:
    """校验答案里的 [编号]：删掉不存在的编号、丢弃没被引用的引用、重新编号。

    返回 (修正后的答案, 修正后的引用, 校验信息)。
    """
    if not citations:
        return answer, citations, {"mode": "no_citations", "cited": [], "removed_ids": [], "uncited": [],
                                  "support_check": {"status": "not_checked", "uncited_claims": [], "no_overlap_claims": []}}

    valid_ids = {item["id"] for item in citations}
    used_ids = {int(value) for value in CITATION_RE.findall(answer)}
    removed_ids = sorted(used_ids - valid_ids)
    for bad in removed_ids:
        answer = answer.replace(f"[{bad}]", "")

    cited = used_ids & valid_ids
    renumbered = False
    if cited:
        kept = [item for item in citations if item["id"] in cited]
        mapping = {item["id"]: position + 1 for position, item in enumerate(kept)}
        if any(old != new for old, new in mapping.items()):
            # 用占位符避免 [2]→[1]、[1]→[2] 这类连锁替换
            for old, new in sorted(mapping.items(), reverse=True):
                if old != new:
                    answer = answer.replace(f"[{old}]", f"\x00{new}\x00")
            answer = re.sub(r"\x00(\d+)\x00", lambda match: f"[{match.group(1)}]", answer)
            renumbered = True
        for item in kept:
            item["id"] = mapping[item["id"]]
        citations = kept
    else:
        citations = []

    citation_check = {
        "mode": "repaired" if (removed_ids or renumbered) else "ok",
        "cited_original": sorted(cited),
        "cited": [item["id"] for item in citations],
        "removed_ids": removed_ids,
        "renumbered": renumbered,
        "uncited": [] if cited else [item["id"] for item in citations],
    }
    citation_check["support_check"] = check_citation_support(answer, citations)
    return answer, citations, citation_check


def _bounded_parent_window(joined: str, parent_text: str, max_chars: int) -> str:
    """围绕命中子块截取受控长度的父上下文，确保命中子块自身不会被截掉。"""
    if len(parent_text) <= max_chars:
        return parent_text
    anchor = joined.strip()[:40]
    pos = parent_text.find(anchor) if anchor else -1
    if pos < 0 or pos + len(joined) <= max_chars:
        return parent_text[:max_chars]
    start = max(0, pos - max(0, (max_chars - len(joined)) // 2))
    return parent_text[start:start + max_chars]


@lru_cache(maxsize=512)
def _page_has_image(title: str, page: int | None) -> bool:
    """检查 PDF 指定页是否包含位图或较复杂的矢量图形（如思维导图/流程图）。"""
    if not title or not page or page < 1:
        return False
    pdf = find_pdf(title)
    if pdf is None:
        return False
    try:
        import pymupdf

        with pymupdf.open(pdf) as doc:
            if page > doc.page_count:
                return False
            pdf_page = doc[page - 1]
            if pdf_page.get_images():
                return True
            if len(pdf_page.get_drawings()) >= 15:
                return True
    except Exception:
        return False
    return False


def build_citations(records: list[dict], query: str, limit: int = 5) -> list[dict]:
    """按同节 parent_id 合并命中的子块，生成 [1..n] 的引用与生成上下文。

    重排模型偶尔会给不相关片段高分（尤其是表格碎片）。这里再用“稀有词重合”
    过滤一遍：只保留命中了罕见查询词（如“杜邦”“权益乘数”）的引用；
    若一条都没命中，说明是语义匹配，保留原样避免误杀。
    """
    index = bm25_index()
    query_tokens = set(terms(query))
    rare_limit = max(2, int(index.total * 0.05))
    rare_tokens = {token for token in query_tokens if 0 < index.df.get(token, 0) <= rare_limit}
    max_evidence_chars = max(500, int(os.getenv("MAX_EVIDENCE_CHARS", "1200")))

    groups: dict[str, dict] = {}
    order: list[str] = []
    for pos, record in enumerate(records):
        metadata = record.get("metadata") or {}
        parent_id = metadata.get("parent_id") or f"{record.get('title')}#?{pos}"
        content = record.get("content", "") or ""
        score_val = float(record.get("score", 0) or 0)
        page = metadata.get("page")
        page_end = metadata.get("page_end") or page
        page_est = bool(metadata.get("page_estimated"))

        if parent_id not in groups:
            if len(order) >= limit:
                continue
            groups[parent_id] = {
                "title": record.get("title", "本地知识库"),
                "parent_id": parent_id,
                "parent": metadata.get("parent", "") or "",
                "heading": heading_from_content(content) or metadata.get("heading", ""),
                "score": score_val,
                "contents": [content] if content else [],
                "seen_prefixes": {content[:80]} if content else set(),
                "pages": [page] if page is not None else [],
                "page_ends": [page_end] if page_end is not None else [],
                "page_estimated": page_est,
            }
            order.append(parent_id)
        else:
            group = groups[parent_id]
            group["score"] = max(group["score"], score_val)
            prefix = content[:80]
            if content and prefix not in group["seen_prefixes"]:
                group["contents"].append(content)
                group["seen_prefixes"].add(prefix)
            if not group["heading"]:
                group["heading"] = heading_from_content(content) or metadata.get("heading", "")
            if page is not None:
                group["pages"].append(page)
            if page_end is not None:
                group["page_ends"].append(page_end)
            group["page_estimated"] = group["page_estimated"] or page_est

    citations: list[dict] = []
    for parent_id in order:
        group = groups[parent_id]
        joined = "\n\n".join(group["contents"]).strip()
        parent_text = group["parent"]
        if joined and len(joined) < 500 and len(parent_text) > len(joined):
            evidence_text = _bounded_parent_window(joined, parent_text, max_evidence_chars)
        else:
            evidence_text = joined or parent_text
        heading_label = group["heading"]
        focus_source = joined or evidence_text
        # 标题单独展示，挑句前先去掉正文里的 Markdown 标题行，避免片段以 “## 标题” 开头
        plain_evidence = re.sub(r"^#{1,6}[^\n]*\n?", "", tables_to_text(focus_source), flags=re.MULTILINE)
        snippet = clean_snippet(best_sentence(plain_evidence, query))
        # 片段开头若重复了章节标题，去掉（标题已经在引用卡片上单独展示）
        stripped = snippet.lstrip("… ")
        if heading_label and stripped.startswith(heading_label):
            rest = stripped[len(heading_label):].lstrip(" ，,、；;")
            if len(rest) > 20:
                snippet = "… " + rest

        min_page = min(group["pages"]) if group["pages"] else None
        max_page_end = max(group["page_ends"]) if group["page_ends"] else min_page
        encoded_title = quote(group["title"], safe="")
        citations.append({
            "id": len(citations) + 1,
            "title": group["title"],
            "heading": heading_label,
            "score": round(group["score"], 4),
            "lexical": score(query, focus_source),
            "rare_hits": len(rare_tokens & set(terms(evidence_text))),
            "snippet": snippet,
            "full_text": clean_evidence_text(evidence_text),
            "source_path": source_path_for(group["title"]),
            "parent_id": parent_id,
            "page": min_page,
            "page_end": max_page_end,
            "page_estimated": group["page_estimated"],
            "pdf_url": (f"/source-pdf/{encoded_title}#page={min_page}" if min_page else ""),
            "page_image_url": (f"/source-page-image/{encoded_title}?page={min_page}" if min_page else ""),
            "has_image": _page_has_image(group["title"], min_page),
            "text": evidence_text,
        })

    if len(citations) > 1 and rare_tokens:
        strong = [item for item in citations if item["rare_hits"] > 0]
        if strong:
            citations = strong
    for position, item in enumerate(citations, 1):
        item["id"] = position
    return citations


def evidence_terms(query: str, limit: int = 2) -> list[str]:
    """问题里最有区分度的词（IDF 最高、且足够罕见），用于判断检索结果是否真有证据。"""
    index = bm25_index()
    tokens = set(terms(query))
    if not tokens:
        return []
    rare_limit = max(2, int(index.total * 0.05))
    ranked = sorted(tokens, key=lambda token: index.idf(token), reverse=True)
    return [token for token in ranked if index.df.get(token, 0) <= rare_limit][:limit]


def has_evidence(records: list[dict], query: str) -> bool:
    """命中的块（含父块）里，是否出现了问题中最罕见的词。"""
    rare = evidence_terms(query)
    if not rare:
        return True
    for record in records:
        metadata = record.get("metadata") or {}
        text = (record.get("content", "") or "") + " " + (metadata.get("parent") or "")
        if set(rare) & set(terms(text)):
            return True
    return False
