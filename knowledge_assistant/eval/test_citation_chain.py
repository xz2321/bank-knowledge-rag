"""Deterministic regressions for page routing and citation integrity."""
import asyncio
import base64
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

EVAL_DIR = Path(__file__).resolve().parent
APP_DIR = EVAL_DIR.parent
for _path in (str(EVAL_DIR), str(APP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from fastapi import HTTPException, UploadFile
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import apply_vision
import chat_store
import config
import expand_gold
import hybrid_retriever
import lc_qa_app
import lc_rag
import rag_utils
import rerank
import retrieval
import review_app
from build_knowledge_base import classify_page, clean_routed_markdown, make_markdown, split_page_runs
from build_local_index import (
    IMAGE_PLACEHOLDER,
    extract_subject,
    inline_image_notes,
    map_span_to_pages,
    split_children,
    split_sidecar_page_text,
)
from eval_rag import configured_judge, evaluate_item, load_gold, load_index, summarize, validate
from lc_rag import FusionRetriever, deduplicate_documents, expand_subqueries
from rag_utils import validate_citations


class PageRoutingRegressionTests(unittest.TestCase):
    def test_mineru_runs_are_contiguous_and_bounded(self):
        self.assertEqual(
            split_page_runs([0, 1, 2, 5, 6, 7, 8], max_pages=2),
            [[0, 1], [2], [5, 6], [7, 8]],
        )

    def test_plain_equations_and_prose_stay_with_text_extractor(self):
        text = "会计等式 资产 = 负债 + 所有者权益。" * 30
        words = [(i * 10, row * 12, i * 10 + 8, row * 12 + 8, "词", row, row, i)
                 for row in range(8) for i in range(6)]
        routed, reasons = classify_page(text, words)
        self.assertFalse(routed)
        self.assertEqual(reasons, set())

    def test_strong_formula_image_and_repeated_table_are_routed(self):
        self.assertIn("formula", classify_page("∑ √ ∫" + "公式内容" * 40, [])[1])
        self.assertIn("image", classify_page("图表说明" * 30, [], 0.03)[1])
        words = []
        for row in range(5):
            for col, x in enumerate((10, 160)):
                words.append((x, row * 15, x + 35, row * 15 + 8, f"单元{row}{col}", row * 2 + col, row, 0))
        self.assertIn("table", classify_page("表格内容" * 30, words)[1])

    def test_page_markers_and_repeated_footer_are_not_body_text(self):
        source = (
            "<!-- PyMuPDF page 3 -->\n正文第一段\n"
            "重点可视化 · 内容保真 · 非学习信息已清理 001 / 100\n\n"
            "<!-- MinerU pages 4-5 -->\n公式 A = B\n002 / 100\n"
        )
        cleaned, page_map = clean_routed_markdown(source)
        self.assertNotIn("<!--", cleaned)
        self.assertNotIn("001 / 100", cleaned)
        self.assertNotIn("002 / 100", cleaned)
        self.assertNotIn("重点可视化", cleaned)
        self.assertEqual(cleaned.strip(), "正文第一段\n\n公式 A = B")
        self.assertEqual(
            [(item["page_start"], item["page_end"]) for item in page_map], [(3, 3), (4, 5)]
        )
        self.assertEqual(cleaned[page_map[0]["start"]:page_map[0]["end"]], "正文第一段")

    def test_sidecar_page_ranges_preserve_index_citation_pages(self):
        text = "第一页正文\n\n第二页正文"
        with tempfile.TemporaryDirectory() as temp:
            sidecar = Path(temp) / "document.pages.json"
            sidecar.write_text(json.dumps([
                {"start": 0, "end": 5, "page_start": 1, "page_end": 1},
                {"start": 7, "end": 12, "page_start": 2, "page_end": 2},
            ]), encoding="utf-8")
            blocks = split_sidecar_page_text(text, sidecar)
        self.assertEqual(blocks, [(1, 1, "第一页正文"), (2, 2, "第二页正文")])

    def test_image_text_has_no_generated_labels_or_empty_placeholders(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "image.md"
            target.write_text(f"正文\n{IMAGE_PLACEHOLDER}\n后文", encoding="utf-8")
            inline_image_notes(target, {"image.jpg": "图中表格：资产 | 负债"})
            text = target.read_text(encoding="utf-8")
            self.assertIn("图中表格：资产 | 负债", text)
            self.assertNotIn("【图 1", text)
            self.assertNotIn(IMAGE_PLACEHOLDER, text)
            target.write_text(f"正文\n{IMAGE_PLACEHOLDER}\n后文", encoding="utf-8")
            inline_image_notes(target, {})
            self.assertNotIn(IMAGE_PLACEHOLDER, target.read_text(encoding="utf-8"))


class CitationChainRegressionTests(unittest.TestCase):
    def citation(self, citation_id, text):
        return {"id": citation_id, "text": text}

    def test_invalid_unused_ids_are_removed_and_remaining_ids_reindexed(self):
        answer, citations, check = validate_citations(
            "资产负债率反映偿债能力。[3]", [self.citation(1, "未引用材料"), self.citation(3, "资产负债率反映企业偿债能力。")]
        )
        self.assertIn("[1]", answer)
        self.assertEqual([item["id"] for item in citations], [1])
        self.assertEqual(check["mode"], "repaired")
        self.assertEqual(check["support_check"]["status"], "checked")


class EndToEndEvaluationRegressionTests(unittest.TestCase):
    def citation(self, citation_id, text):
        return {"id": citation_id, "text": text}

    @patch("eval_rag.judge_client")
    def test_answer_judge_is_not_initialized_by_default(self, judge_client):
        self.assertIsNone(configured_judge(False))
        judge_client.assert_not_called()

    def test_failed_closed_answer_is_counted_as_unsuccessful(self):
        item = {"id": "x1", "type": "answer", "question": "指标怎么算", "expect_any": ["权益乘数"]}
        reply = {
            "mode": "answer",
            "answer": "资料中未能为每项结论找到明确引用，暂不作答。",
            "citations": [],
            "retrieved": [{"content": "权益乘数=资产÷权益"}],
            "citation_check": {"support_review": "failed_closed_uncited", "support_check": {"status": "review"}},
        }
        row = evaluate_item(item, reply, 1.0)
        self.assertFalse(row["answered"])
        self.assertTrue(row["refused"])
        self.assertTrue(row["failed_closed"])
        summary = summarize([row])
        self.assertEqual(summary["answer_rate"], 0.0)
        self.assertEqual(summary["false_refusal_rate"], 1.0)
        self.assertEqual(summary["support_review_failed_closed"], 1)

    def test_citation_source_and_page_are_checked_against_expected_pdf(self):
        item = {"id": "x2", "type": "answer", "question": "问题", "expect_source": "财务管理"}
        reply = {
            "mode": "answer", "answer": "公式[1]",
            "citations": [{"id": 1, "title": "财务会计-财务管理.pdf", "page": 101, "snippet": "公式"}],
            "retrieved": [{"title": "财务会计-财务管理.pdf", "content": "公式"}],
        }
        row = evaluate_item(item, reply, 1.0, {"财务会计-财务管理.pdf": 100})
        self.assertTrue(row["source_hit"])
        self.assertEqual(row["invalid_citation_pages"][0]["reason"], "out_of_range")

    def test_expanded_gold_set_is_two_hundred_source_validated_questions(self):
        gold_path = Path(__file__).with_name("gold.json")
        if not gold_path.exists():
            self.skipTest("本地私有评测集 gold.json 未随公共仓库发布")
        gold = load_gold(gold_path)
        generated = [item for item in gold["items"] if item.get("generated_from") == "indexed_excerpt"]
        self.assertEqual(len(gold["items"]), 200)
        self.assertEqual(len(generated), 160)
        self.assertEqual(len({item["expect_source"] for item in generated}), 14)
        self.assertTrue(all(
            phrase in item.get("reference", "")
            for item in generated
            for phrase in item.get("expect_any", [])
        ))
        self.assertEqual(validate(gold, load_index()), [])

    def test_uncited_and_unrelated_claims_require_review(self):
        answer, _, check = validate_citations(
            "资产负债率反映偿债能力。[1]\n银行资本充足率越高，利润一定越高。",
            [self.citation(1, "资产负债率反映企业偿债能力。")],
        )
        self.assertTrue(answer)
        self.assertEqual(check["support_check"]["status"], "review")
        self.assertEqual(len(check["support_check"]["uncited_claims"]), 1)

    def test_cited_but_unrelated_claim_requires_review(self):
        _, _, check = validate_citations(
            "银行资本充足率越高，利润一定越高。[1]",
            [self.citation(1, "资产负债率反映企业长期偿债能力。")],
        )
        self.assertEqual(check["support_check"]["status"], "review")
        self.assertEqual(len(check["support_check"]["no_overlap_claims"]), 1)

    def test_newline_marker_and_semicolon_claim_are_kept_together(self):
        _, _, check = validate_citations(
            "资产负债率反映偿债能力；可用于分析长期偿债能力。\n[1]",
            [self.citation(1, "资产负债率可以反映企业偿债能力，可用于分析长期偿债能力。")],
        )
        self.assertEqual(check["support_check"]["status"], "checked")


class _StubRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return list(self.docs)


class BugfixRegressionTests(unittest.TestCase):
    def test_make_markdown_inlines_vision_notes_before_cleaning_and_keeps_page_offsets(self):
        png_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_md = root / "source.md"
            target_md = root / "out" / "doc.md"
            assets = root / "out" / "assets"
            source_md.write_text(
                f"<!-- PyMuPDF page 2 -->\n前文内容\n![图](data:image/png;base64,{png_b64})\n后文内容\n",
                encoding="utf-8",
            )
            with patch("build_knowledge_base.image_notes", return_value={"img_1.png": "公式：ROA = 净利润 / 资产总额"}):
                make_markdown(root / "doc.pdf", source_md, target_md, assets, describe_images=True)

            rendered = target_md.read_text(encoding="utf-8")
            self.assertIn("公式：ROA = 净利润 / 资产总额", rendered)
            self.assertNotIn(IMAGE_PLACEHOLDER, rendered)
            self.assertNotIn("<!--", rendered)
            pages = json.loads(target_md.with_suffix(".pages.json").read_text(encoding="utf-8"))
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0]["page_start"], 2)
            self.assertIn("公式：ROA = 净利润 / 资产总额", rendered[pages[0]["start"]:pages[0]["end"]])

    def test_review_app_path_validation_rebuild_count_and_pages_json_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / "review_workspace"
            kb_md = root / "markdown"
            job_id = "0123456789ab"
            job_md_dir = work / job_id / "markdown"
            job_md_dir.mkdir(parents=True)
            kb_md.mkdir(parents=True)

            sample_md = job_md_dir / "sample.md"
            sample_md.write_text("# 标题\n正文", encoding="utf-8")
            sample_pages = job_md_dir / "sample.pages.json"
            sample_pages.write_text('[{"start":0,"end":6,"page_start":1,"page_end":1}]', encoding="utf-8")

            with patch.object(review_app, "WORK", work), patch.object(review_app, "MARKDOWN_DIR", kb_md):
                self.assertEqual(review_app._resolve_job_markdown(job_id, "sample.md"), sample_md.resolve())
                with self.assertRaises(HTTPException) as bad_id:
                    review_app._resolve_job_markdown("../escape", "sample.md")
                self.assertEqual(bad_id.exception.status_code, 400)
                with self.assertRaises(HTTPException) as missing:
                    review_app._resolve_job_markdown(job_id, "missing.md")
                self.assertEqual(missing.exception.status_code, 404)

                with patch("review_app.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="已建立本地索引：123 个子块", stderr="")):
                    ok, _, count = review_app.rebuild_index()
                self.assertTrue(ok)
                self.assertEqual(count, 123)

                with patch("review_app.rebuild_index", return_value=(True, "", 123)), \
                     patch("review_app.sync_vectors", return_value=(True, "ok")):
                    review_app.ingest_processed_markdown(job_id, "sample.md")
                    self.assertTrue((kb_md / "sample.md").is_file())
                    self.assertTrue((kb_md / "sample.pages.json").is_file())

                    upload = UploadFile(filename="sample.md", file=io.BytesIO("人工修订后正文".encode("utf-8")))
                    asyncio.run(review_app.ingest_markdown(upload))
                    self.assertFalse((kb_md / "sample.pages.json").exists())

                    (kb_md / "sample.pages.json").write_text("[]", encoding="utf-8")
                    review_app.delete_kb_doc("sample.md")
                    self.assertFalse((kb_md / "sample.md").exists())
                    self.assertFalse((kb_md / "sample.pages.json").exists())

    def test_apply_vision_distinguishes_kb_dir_from_review_markdown(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "mineru_raw"
            kb_dir = root / "markdown"
            work_dir = root / "review_workspace"
            raw_dir.mkdir()
            kb_dir.mkdir()
            review_md_dir = work_dir / "abcdef123456" / "markdown"
            review_assets = review_md_dir / "assets"
            review_assets.mkdir(parents=True)
            (review_assets / "img_1.png").write_bytes(b"png")

            review_doc = review_md_dir / "doc.md"
            review_doc.write_text(f"审核前\n{IMAGE_PLACEHOLDER}\n审核后", encoding="utf-8")

            png_b64 = base64.b64encode(b"fake-png").decode("ascii")
            (raw_dir / "kb_doc.md").write_text(f"![图](data:image/png;base64,{png_b64})", encoding="utf-8")
            kb_doc = kb_dir / "kb_doc.md"
            kb_doc.write_text(f"知识库前\n{IMAGE_PLACEHOLDER}\n知识库后", encoding="utf-8")
            kb_pages = kb_doc.with_suffix(".pages.json")
            kb_pages.write_text("[]", encoding="utf-8")

            with patch.object(apply_vision, "RAW_DIR", raw_dir), \
                 patch.object(apply_vision, "KB_DIR", kb_dir), \
                 patch.object(apply_vision, "WORK_DIR", work_dir), \
                 patch("apply_vision.image_notes", return_value={"img_1.png": "图注内容"}):
                self.assertEqual(apply_vision.process(review_doc), 1)
                self.assertIn("图注内容", review_doc.read_text(encoding="utf-8"))

                self.assertEqual(apply_vision.process(kb_doc), 1)
                self.assertIn("图注内容", kb_doc.read_text(encoding="utf-8"))
                self.assertFalse(kb_pages.exists())

    def test_fusion_retriever_merges_bm25_score_when_both_branches_hit(self):
        content = "杜邦分析法核心公式是净资产收益率等于销售净利率乘以总资产周转率乘以权益乘数。"
        vec_doc = Document(
            page_content=content,
            metadata={"parent_id": "p1", "title": "财务管理", "vector_score": 0.8, "score": 0.8},
        )
        bm_doc = Document(
            page_content=content,
            metadata={"parent_id": "p1", "title": "财务管理", "bm25_raw": 6.0, "bm25_score": 0.6, "score": 0.6},
        )
        fusion = FusionRetriever(
            vector=_StubRetriever(docs=[vec_doc]),
            bm25=_StubRetriever(docs=[bm_doc]),
        )
        merged = fusion.invoke("杜邦分析法")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].metadata["bm25_score"], 0.6)
        self.assertAlmostEqual(merged[0].metadata["score"], 0.7 * 0.8 + 0.3 * 0.6, places=6)

    def test_rerank_enabled_respects_flag_and_qwen_keys_only(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai"}, clear=True):
            self.assertFalse(rerank.enabled())
        with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen"}, clear=True):
            self.assertTrue(rerank.enabled())
        with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen", "RERANK_ENABLED": "0"}, clear=True):
            self.assertFalse(rerank.enabled())

    def test_chat_store_migrates_legacy_db_and_persists_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            try:
                with conn:
                    conn.executescript(
                        """
                        CREATE TABLE sessions (
                            id TEXT PRIMARY KEY,
                            title TEXT NOT NULL DEFAULT '新对话',
                            created_at REAL NOT NULL,
                            updated_at REAL NOT NULL
                        );
                        CREATE TABLE messages (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            session_id TEXT NOT NULL,
                            role TEXT NOT NULL,
                            content TEXT NOT NULL,
                            citations TEXT,
                            created_at REAL NOT NULL
                        );
                        INSERT INTO sessions(id, title, created_at, updated_at) VALUES ('s1', '旧会话', 1.0, 1.0);
                        INSERT INTO messages(session_id, role, content, citations, created_at)
                        VALUES ('s1', 'assistant', '旧回答', '[]', 1.0);
                        """
                    )
            finally:
                conn.close()
            with patch.object(chat_store, "DB_PATH", db_path):
                chat_store.init()
                chat_store.add_message("s1", "assistant", "不提供投资建议。", mode="refuse")
                msgs = chat_store.get_messages("s1")
                self.assertEqual(len(msgs), 2)
                self.assertEqual(msgs[0]["mode"], "")
                self.assertEqual(msgs[1]["mode"], "refuse")

    def test_health_endpoint_for_lc_qa_app(self):
        fake_index = SimpleNamespace(chunks=[{"content": "a"}, {"content": "b"}], postings={"a": {0: 1}}, avgdl=1.0)
        with patch("lc_qa_app.bm25_index", return_value=fake_index):
            lc_health = lc_qa_app.health()
        self.assertEqual(lc_health["status"], "ok")
        self.assertEqual(lc_health["tokenizer"], "jieba_search")
        self.assertEqual(lc_health["chunks"], 2)
        self.assertEqual(lc_health["terms"], 1)
        self.assertEqual(lc_health["avgdl"], 1.0)
        self.assertIn("use_qdrant", lc_health)
        self.assertIn("model", lc_health)


class RetrievalAlgorithmTests(unittest.TestCase):
    def test_clean_for_index_and_embedding_text_and_extract_subject(self):
        raw = "<table><tr><td>含义</td><td>权益乘数</td></tr><tr><td>公式</td><td>资产总额/股东权益</td></tr></table>"
        self.assertEqual(retrieval.clean_for_index(raw), "含义 权益乘数 公式 资产总额/股东权益")
        ctx = retrieval.embedding_text({
            "title": "财务会计-财务管理",
            "content": raw,
            "metadata": {"subject": "财务会计", "heading": "杜邦分析法"},
        })
        self.assertTrue(ctx.startswith("[财务会计] 财务会计-财务管理 | 杜邦分析法\n"))
        self.assertIn("权益乘数", ctx)
        self.assertNotIn("<td>", ctx)
        self.assertEqual(extract_subject("银行招聘笔试·法律基础知识一本通.pdf"), "法律")
        self.assertEqual(extract_subject("经济金融-货币金融学(基础版).pdf"), "经济金融")

    def test_bm25_domain_terms_abbr_phrase_boost_and_subject_filter(self):
        chunks = [
            {
                "title": "经济金融-货币银行学",
                "content": "## 费雪方程式\nMV = PT 是费雪交易方程式的经典表达。",
                "metadata": {"subject": "经济金融", "heading": "费雪方程式"},
            },
            {
                "title": "财务会计-财务管理",
                "content": "## 杜邦分析法\n核心公式是净资产收益率 = 销售净利率 × 总资产周转率 × 权益乘数。",
                "metadata": {"subject": "财务会计", "heading": "杜邦分析法"},
            },
            {
                "title": "财务会计-财务管理",
                "content": "日常财务报表中也提到了杜邦体系和权益计算。",
                "metadata": {"subject": "财务会计", "heading": "其他章节"},
            },
        ]
        with tempfile.TemporaryDirectory() as temp:
            idx_path = Path(temp) / "local_index.json"
            cache_path = Path(temp) / "bm25_cache.pkl"
            idx_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
            with patch.object(retrieval, "INDEX_PATH", idx_path), \
                 patch.object(retrieval, "CACHE_PATH", cache_path), \
                 patch.dict(retrieval._CACHE, {"key": None, "index": None}):
                self.assertIn("权益乘数", retrieval.terms("权益乘数怎么计算"))
                self.assertIn("mv", retrieval.terms("MV=PT是什么"))
                hits = retrieval.bm25_search("杜邦分析法是什么", limit=5)
                self.assertEqual(hits[0][1]["metadata"]["heading"], "杜邦分析法")
                fin_hits = retrieval.bm25_search("杜邦分析法是什么", limit=5, subject="经济金融")
                self.assertEqual(fin_hits, [])
                mv_hits = retrieval.bm25_search("MV公式", limit=5, subject="经济金融")
                self.assertEqual(len(mv_hits), 1)
                self.assertEqual(retrieval.list_subjects(), ["经济金融", "财务会计"])

    def test_deduplicate_documents_defers_near_duplicates_and_backfills(self):
        base = "商业银行的经营原则包括安全性原则、流动性原则和效益性原则，三者既统一又矛盾。"
        dup = "商业银行的经营原则包括安全性原则、流动性原则和效益性原则，三者既对立又统一。"
        comp = "商业银行主要职能包括信用中介、支付中介、信用创造和金融服务。"
        docs = [
            Document(page_content=base, metadata={"id": 1}),
            Document(page_content=dup, metadata={"id": 2}),
            Document(page_content=comp, metadata={"id": 3}),
        ]
        reordered = deduplicate_documents(docs, top_k=2, threshold=0.65)
        self.assertEqual([d.metadata["id"] for d in reordered[:2]], [1, 3])
        self.assertEqual(reordered[2].metadata["id"], 2)

        # 不足 top_k 时从 deferred 顺序补回
        only_dups = deduplicate_documents(docs[:2], top_k=2, threshold=0.65)
        self.assertEqual([d.metadata["id"] for d in only_dups], [1, 2])

    def test_expand_subqueries_for_comparison_and_plain_queries(self):
        self.assertEqual(
            expand_subqueries("权责发生制和收付实现制有什么区别？"),
            ["权责发生制和收付实现制有什么区别？", "权责发生制", "收付实现制"],
        )
        self.assertEqual(
            expand_subqueries("杜邦分析法的核心公式是什么？"),
            ["杜邦分析法的核心公式是什么？"],
        )

    def test_hybrid_retriever_incremental_sync_and_model_change_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            idx_path = root / "local_index.json"
            qdrant_dir = root / "qdrant"
            base_chunks = [
                {
                    "title": "财务管理",
                    "content": "第一块内容：权益乘数公式。",
                    "metadata": {"source": "财务管理", "subject": "财务会计", "heading": "H1", "parent_id": "p1"},
                },
                {
                    "title": "货币金融",
                    "content": "第二块内容：货币乘数定义。",
                    "metadata": {"source": "货币金融", "subject": "经济金融", "heading": "H2", "parent_id": "p2"},
                },
            ]
            idx_path.write_text(json.dumps(base_chunks, ensure_ascii=False), encoding="utf-8")

            embed_calls: list[list[str]] = []

            def fake_embed(_client, texts):
                embed_calls.append(list(texts))
                return [[float(len(t) % 7 + 1), 0.5, 0.25, 0.125] for t in texts]

            with patch.object(retrieval, "INDEX_PATH", idx_path), \
                 patch.object(hybrid_retriever, "QDRANT_PATH", qdrant_dir), \
                 patch.object(hybrid_retriever, "COLLECTION", "test_kb"), \
                 patch.object(hybrid_retriever, "embedding_client", return_value=object()), \
                 patch.object(hybrid_retriever, "embed", side_effect=fake_embed), \
                 patch.dict(os.environ, {"EMBEDDING_MODEL": "model-v1"}):
                try:
                    # 1. 首次全量建库
                    stats1 = hybrid_retriever.build(incremental=True)
                    self.assertEqual(stats1["mode"], "full")
                    self.assertEqual(stats1["total"], 2)
                    self.assertEqual(len(embed_calls[-1]), 2)
                    self.assertIn("[财务会计] 财务管理 | H1", embed_calls[-1][0])

                    # 2. 新增 1 块：仅调用 1 次单条 embed
                    embed_calls.clear()
                    idx_path.write_text(json.dumps(base_chunks + [{
                        "title": "法律基础",
                        "content": "第三块内容：行政处罚原则。",
                        "metadata": {"source": "法律基础", "subject": "法律", "heading": "H3", "parent_id": "p3"},
                    }], ensure_ascii=False), encoding="utf-8")
                    stats2 = hybrid_retriever.build(incremental=True)
                    self.assertEqual(stats2, {"mode": "incremental", "total": 3, "added": 1, "removed": 0})
                    self.assertEqual(len(embed_calls), 1)
                    self.assertEqual(len(embed_calls[0]), 1)

                    # 3. 删除 1 块：0 次 embed 调用
                    embed_calls.clear()
                    idx_path.write_text(json.dumps(base_chunks, ensure_ascii=False), encoding="utf-8")
                    stats3 = hybrid_retriever.build(incremental=True)
                    self.assertEqual(stats3, {"mode": "incremental", "total": 2, "added": 0, "removed": 1})
                    self.assertEqual(embed_calls, [])

                    # 4. 变更 embedding 模型：自动触发全量重建
                    with patch.dict(os.environ, {"EMBEDDING_MODEL": "model-v2"}):
                        stats4 = hybrid_retriever.build(incremental=True)
                        self.assertEqual(stats4["mode"], "full")
                        self.assertEqual(stats4["total"], 2)
                finally:
                    if hybrid_retriever._CLIENT is not None:
                        hybrid_retriever._CLIENT.close()
                        hybrid_retriever._CLIENT = None

    def test_fusion_retriever_hybrid_scoring_and_lc_subjects_and_peak_confidence(self):
        vec_doc = Document(
            page_content="资产负债率等于负债总额除以资产总额。",
            metadata={"parent_id": "p1", "title": "财务管理", "vector_score": 0.9, "score": 0.9},
        )
        bm_doc = Document(
            page_content="资产负债率等于负债总额除以资产总额。",
            metadata={"parent_id": "p1", "title": "财务管理", "bm25_raw": 8.0, "bm25_score": 0.67, "score": 0.67},
        )
        other_bm = Document(
            page_content="流动比率是流动资产与流动负债之比。",
            metadata={"parent_id": "p2", "title": "财务管理", "bm25_raw": 4.0, "bm25_score": 0.5, "score": 0.5},
        )
        fusion = FusionRetriever(
            vector=_StubRetriever(docs=[vec_doc]),
            bm25=_StubRetriever(docs=[bm_doc, other_bm]),
            method="hybrid",
        )
        results = fusion.invoke("资产负债率计算公式")
        self.assertEqual(len(results), 2)
        self.assertIn("fusion_score", results[0].metadata)
        self.assertAlmostEqual(results[0].metadata["score"], 0.7 * 0.9 + 0.3 * 0.67, places=6)

        with patch("lc_qa_app.list_subjects", return_value=["法律", "经济金融", "财务会计"]):
            self.assertEqual(lc_qa_app.subjects(), {"subjects": ["法律", "经济金融", "财务会计"]})

        # 高置信尖峰（0.82 vs 第2条 0.35，差值 >= 0.15）即使无字面罕见词也不应被 weak_evidence 误拒
        peak_docs = [
            Document(page_content="常备借贷便利操作流程与利率传导机制。", metadata={"title": "货币金融", "parent_id": "p1", "relevance": 0.82}),
            Document(page_content="一般存款业务管理规范。", metadata={"title": "货币金融", "parent_id": "p2", "relevance": 0.35}),
        ]
        with patch("lc_rag.build_retriever", return_value=_StubRetriever(docs=peak_docs)), \
             patch("lc_rag.rerank_documents", side_effect=lambda payload: payload), \
             patch("lc_rag.has_evidence", return_value=False), \
             patch("lc_rag.build_citations", return_value=[{
                 "id": 1, "title": "货币金融", "heading": "货币政策工具", "score": 0.82,
                 "snippet": "常备借贷便利操作流程", "source_path": "a.md", "parent_id": "p1",
                 "page": 1, "page_end": 1, "page_estimated": False, "pdf_url": "",
                 "text": "常备借贷便利操作流程与利率传导机制。",
             }]), \
             patch.object(lc_rag, "answer_chain", SimpleNamespace(invoke=lambda _: "常备借贷便利是央行流动性工具。[1]")):
            reply = lc_rag.answer("银行找央行短期借钱的工具是什么")
        self.assertEqual(reply["mode"], "answer")
        self.assertTrue(reply["grounded"])


class NextStageOptimizationTests(unittest.TestCase):
    def test_build_citations_merges_same_parent_and_expands_short_context(self):
        parent_text = (
            "## 商业银行经营原则\n"
            "商业银行的经营原则包括安全性原则、流动性原则和效益性原则。\n"
            + ("安全性要求银行合理控制信用风险与市场风险，保持充足资本金。" * 10)
        )
        records = [
            {
                "title": "经济金融-货币金融学",
                "content": "安全性原则是商业银行生存的前提。",
                "score": 0.92,
                "metadata": {
                    "parent_id": "doc#p10-11#1",
                    "heading": "商业银行经营原则",
                    "parent": parent_text,
                    "page": 10,
                    "page_end": 10,
                },
            },
            {
                "title": "经济金融-货币金融学",
                "content": "流动性原则要求商业银行随时满足客户提存与合理贷款需求。",
                "score": 0.85,
                "metadata": {
                    "parent_id": "doc#p10-11#1",
                    "heading": "商业银行经营原则",
                    "parent": parent_text,
                    "page": 11,
                    "page_end": 11,
                },
            },
        ]
        with patch.object(rag_utils, "bm25_index", return_value=SimpleNamespace(total=100, df={})):
            cites = rag_utils.build_citations(records, "商业银行经营原则有哪些", limit=4)
        self.assertEqual(len(cites), 1)
        self.assertEqual(cites[0]["page"], 10)
        self.assertEqual(cites[0]["page_end"], 11)
        self.assertIn("效益性原则", cites[0]["text"])
        self.assertIn("商业银行的经营原则包括", cites[0]["full_text"])

    def test_lc_rag_answer_supports_cancel_event_during_stream(self):
        import threading

        cancel = threading.Event()
        docs = [
            Document(
                page_content="杜邦分析法核心公式：净资产收益率 = 销售净利率 × 总资产周转率 × 权益乘数。",
                metadata={"title": "财务管理", "parent_id": "p1", "relevance": 0.95},
            )
        ]

        class _SlowStream:
            def stream(self, _):
                yield "第一段"
                cancel.set()
                yield "第二段"

        with patch("lc_rag.build_retriever", return_value=_StubRetriever(docs=docs)), \
             patch("lc_rag.rerank_documents", side_effect=lambda payload: payload), \
             patch("lc_rag.has_evidence", return_value=True), \
             patch("lc_rag.build_citations", return_value=[{
                 "id": 1, "title": "财务管理", "heading": "杜邦分析法", "score": 0.95,
                 "snippet": "杜邦分析法核心公式", "full_text": "杜邦分析法核心公式",
                 "source_path": "a.md", "parent_id": "p1",
                 "page": 1, "page_end": 1, "page_estimated": False, "pdf_url": "",
                 "text": "杜邦分析法核心公式：净资产收益率 = 销售净利率 × 总资产周转率 × 权益乘数。",
             }]), \
             patch.object(lc_rag, "answer_chain", _SlowStream()):
            seen_tokens = []
            reply = lc_rag.answer("杜邦分析法公式", on_token=seen_tokens.append, cancel_event=cancel)
        self.assertEqual(reply["mode"], "cancelled")
        self.assertEqual(seen_tokens, ["第一段"])

    def test_review_app_rejects_bad_pdf_oversize_and_runs_async_queue(self):
        import time

        bad_pdf = UploadFile(filename="fake.pdf", file=io.BytesIO(b"not-a-pdf-header"))
        with self.assertRaises(HTTPException) as exc_bad:
            asyncio.run(review_app.process_pdf_async(bad_pdf))
        self.assertEqual(exc_bad.exception.status_code, 400)

        huge_pdf = UploadFile(filename="big.pdf", file=io.BytesIO(b"%PDF-" + b"0" * 100))
        with patch.object(review_app, "MAX_PDF_BYTES", 20):
            with self.assertRaises(HTTPException) as exc_big:
                asyncio.run(review_app.process_pdf_async(huge_pdf))
            self.assertEqual(exc_big.exception.status_code, 413)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = root / "review_workspace"
            work.mkdir()

            def fake_route(source, raw, tier):
                raw.mkdir(parents=True, exist_ok=True)
                md = raw / f"{source.stem}.md"
                md.write_text("<!-- PyMuPDF page 1 -->\n异步解析正文", encoding="utf-8")
                return md, {"pymupdf_pages": 1, "mineru_pages": 0, "mineru_runs": 0, "max_mineru_run_pages": 0}

            valid_pdf = UploadFile(filename="ok.pdf", file=io.BytesIO(b"%PDF-1.4\nbody"))
            with patch.object(review_app, "WORK", work), \
                 patch.object(review_app, "_JOB_STATES", {}), \
                 patch("review_app.route_pdf_pages", side_effect=fake_route):
                queued = asyncio.run(review_app.process_pdf_async(valid_pdf))
                self.assertEqual(queued["status"], "queued")
                job_id = queued["job_id"]
                status = None
                for _ in range(40):
                    status = review_app.job_status(job_id)
                    if status["status"] in {"done", "failed"}:
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(status)
                self.assertEqual(status["status"], "done")
                self.assertEqual(status["result"]["filename"], "ok.md")

    def test_expand_gold_filters_fragment_topics_and_keeps_valid_terms(self):
        bad_topics = ["【【【同比", "并划", "就得到了", "以全面", "二， 营业利润", "＞ 长期待摊费用", "但不"]
        for topic in bad_topics:
            ref = f"{topic}是一个在测试摘录中完整出现的测试文本片段用于检查过滤。"
            self.assertFalse(expand_gold.clean_candidate(topic, f"{topic}是什么？", ref), msg=topic)
        for good in ["权益乘数", "权责发生制", "商业银行"]:
            ref = f"{good}是指银行与财务管理中一个非常重要的核心基础概念。"
            self.assertTrue(expand_gold.clean_candidate(good, f"{good}是什么？", ref), msg=good)

    def test_review_app_delete_job_clears_state_and_sync_vectors_formats_incremental(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp) / "work"
            job_id = "0123456789ab"
            (work / job_id).mkdir(parents=True)
            with patch.object(review_app, "WORK", work), \
                 patch.object(review_app, "EXPORT_DIR", Path(temp) / "exports"), \
                 patch.object(review_app, "_JOB_STATES", {job_id: {"status": "done"}}):
                review_app.delete_job(job_id)
                self.assertNotIn(job_id, review_app._JOB_STATES)

        with patch.dict(os.environ, {"USE_QDRANT": "1"}), \
             patch("requests.post", return_value=SimpleNamespace(
                 raise_for_status=lambda: None,
                 json=lambda: {"mode": "incremental", "points": 100, "added": 3, "removed": 1},
             )):
            ok, msg = review_app.sync_vectors()
        self.assertTrue(ok)
        self.assertIn("新增 3 / 删除 1", msg)

    def test_lc_rag_answer_cancels_before_rerank_without_calling_rerank(self):
        import threading

        cancel = threading.Event()
        docs = [Document(page_content="内容", metadata={"title": "t", "parent_id": "p1", "score": 0.9})]

        def retrieve_and_cancel(_query):
            cancel.set()
            return docs

        with patch("lc_rag.build_retriever", return_value=SimpleNamespace(invoke=retrieve_and_cancel, k=36)), \
             patch("lc_rag.rerank_documents", side_effect=AssertionError("should not call rerank")):
            reply = lc_rag.answer("杜邦分析法公式", cancel_event=cancel)
        self.assertEqual(reply["mode"], "cancelled")

    def test_config_get_logger_is_idempotent_and_reads_env_helpers(self):
        import logging

        logger_a = config.get_logger("mod_a")
        logger_b = config.get_logger("mod_a")
        root_handlers = len(logging.getLogger("knowledge_assistant").handlers)
        logger_c = config.get_logger("mod_b")
        self.assertIs(logger_a, logger_b)
        self.assertEqual(len(logging.getLogger("knowledge_assistant").handlers), root_handlers)
        self.assertEqual(logger_c.name, "knowledge_assistant.mod_b")
        with patch.dict(os.environ, {"TEST_INT": "42", "TEST_BOOL": "true"}):
            self.assertEqual(config.env_int("TEST_INT", 1), 42)
            self.assertTrue(config.env_bool("TEST_BOOL", False))

    def test_build_citations_sets_page_image_url_and_has_image(self):
        records = [
            {
                "title": "经济金融-货币金融学",
                "content": "商业银行经营原则图解。",
                "score": 0.91,
                "metadata": {"parent_id": "p1", "heading": "经营原则", "page": 12, "page_end": 12},
            }
        ]
        with patch.object(rag_utils, "bm25_index", return_value=SimpleNamespace(total=100, df={})), \
             patch.object(rag_utils, "_page_has_image", return_value=True):
            cites = rag_utils.build_citations(records, "商业银行经营原则")
        self.assertEqual(len(cites), 1)
        self.assertEqual(cites[0]["page_image_url"], "/source-page-image/%E7%BB%8F%E6%B5%8E%E9%87%91%E8%9E%8D-%E8%B4%A7%E5%B8%81%E9%87%91%E8%9E%8D%E5%AD%A6?page=12")
        self.assertTrue(cites[0]["has_image"])

    def test_source_page_image_renders_and_caches_png(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pdf_path = root / "sample.pdf"
            cache_dir = root / "page_cache"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Bank Knowledge Test Page")
            doc.save(pdf_path)
            doc.close()

            with patch.object(lc_qa_app, "ROOT", root), \
                 patch.object(lc_qa_app, "PAGE_CACHE_DIR", cache_dir), \
                 patch("lc_qa_app.find_pdf", return_value=pdf_path):
                res = lc_qa_app.source_page_image("sample.pdf", page=1)
                self.assertEqual(res.media_type, "image/png")
                self.assertTrue(Path(res.path).is_file())
                self.assertGreater(Path(res.path).stat().st_size, 100)

                with self.assertRaises(HTTPException) as bad_page:
                    lc_qa_app.source_page_image("sample.pdf", page=0)
                self.assertEqual(bad_page.exception.status_code, 400)

                with self.assertRaises(HTTPException) as oob_page:
                    lc_qa_app.source_page_image("sample.pdf", page=2)
                self.assertEqual(oob_page.exception.status_code, 404)

    def test_needs_condense_skips_independent_long_questions(self):
        hist = [{"role": "user", "content": "杜邦分析法是什么"}, {"role": "assistant", "content": "介绍..."}]
        self.assertFalse(lc_rag.needs_condense([], "它怎么算"))
        self.assertFalse(lc_rag.needs_condense(hist, "商业银行的经营原则是什么？"))
        self.assertTrue(lc_rag.needs_condense(hist, "那它和权益乘数是什么关系"))
        self.assertTrue(lc_rag.needs_condense(hist, "怎么算"))

    def test_format_context_and_trim_history_respect_char_budgets(self):
        cites = [
            {"id": i, "title": "财务管理", "heading": f"节{i}", "text": "正文内容" * 150}
            for i in (1, 2, 3)
        ]
        ctx = lc_rag.format_context(cites, max_chars=900)
        self.assertLessEqual(len(ctx), 920)
        self.assertIn("[1]", ctx)
        self.assertNotIn("[3]", ctx)

        with patch.dict(os.environ, {"MAX_HISTORY_CHARS_PER_MSG": "100"}):
            trimmed = lc_rag._trim_history([{"role": "assistant", "content": "甲" * 200}])
        self.assertEqual(len(trimmed), 1)
        self.assertLessEqual(len(trimmed[0]["content"]), 101)

    def test_chat_llm_passes_max_output_tokens_when_configured(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test", "MAX_OUTPUT_TOKENS": "512"}):
            llm = lc_rag.chat_llm()
            self.assertEqual(llm.max_tokens, 512)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test", "MAX_OUTPUT_TOKENS": "0"}):
            llm_default = lc_rag.chat_llm()
            self.assertIsNone(llm_default.max_tokens)

    def test_qa_cache_hits_on_repeated_single_turn_query(self):
        docs = [
            Document(
                page_content="杜邦分析法核心公式：净资产收益率 = 销售净利率 × 总资产周转率 × 权益乘数。",
                metadata={"title": "财务管理", "parent_id": "p1", "relevance": 0.95},
            )
        ]
        lc_rag._QA_CACHE.clear()
        with patch("lc_rag.build_retriever", return_value=_StubRetriever(docs=docs)), \
             patch("lc_rag.rerank_documents", side_effect=lambda payload: payload), \
             patch("lc_rag.has_evidence", return_value=True), \
             patch("lc_rag.build_citations", return_value=[{
                 "id": 1, "title": "财务管理", "heading": "杜邦分析法", "score": 0.95,
                 "snippet": "杜邦分析法核心公式", "full_text": "杜邦分析法核心公式",
                 "source_path": "a.md", "parent_id": "p1",
                 "page": 1, "page_end": 1, "page_estimated": False, "pdf_url": "",
                 "page_image_url": "", "has_image": False,
                 "text": "杜邦分析法核心公式：净资产收益率 = 销售净利率 × 总资产周转率 × 权益乘数。",
             }]), \
             patch.object(lc_rag, "answer_chain", SimpleNamespace(invoke=lambda _: "核心公式如下[1]")):
            first = lc_rag.answer("杜邦分析法公式")
            self.assertEqual(first["mode"], "answer")

        with patch("lc_rag.build_retriever", side_effect=AssertionError("cache should bypass retrieval")):
            second = lc_rag.answer("杜邦分析法公式")
        self.assertEqual(second["answer"], first["answer"])
        lc_rag._QA_CACHE.clear()

    def test_split_children_preserves_tables_merges_short_tails_and_uses_sentence_overlap(self):
        rows = "".join(f"<tr><td>指标{i}</td><td>含义说明文字内容长度测试{i}</td></tr>" for i in range(10))
        table_html = f"<table><tr><th>项目</th><th>含义</th></tr>{rows}</table>"
        table_parts = split_children(table_html, size=200, overlap=40)
        self.assertGreaterEqual(len(table_parts), 2)
        for part in table_parts:
            self.assertEqual(part.count("<table"), 1)
            self.assertEqual(part.count("</table>"), 1)
            self.assertIn("<th>项目</th>", part)

        prose = (
            "第一句讲述货币政策工具的基本作用与传导机制。"
            "第二句说明存款准备金率调整对商业银行信贷供给的影响。\n\n"
            "第三段是主干定义，详细解释公开市场操作如何调节基础货币总量并影响市场利率水平。\n\n"
            "尾段仅有二十多个字的补充说明。"
        )
        chunks = split_children(prose, size=110, overlap=45)
        self.assertTrue(all(len(c) >= 50 for c in chunks))
        if len(chunks) >= 2:
            self.assertFalse(chunks[1].startswith("机制。"))

    def test_map_span_to_pages_resolves_cross_page_ranges(self):
        spans = [
            {"start": 0, "end": 80, "page_start": 1, "page_end": 1},
            {"start": 82, "end": 160, "page_start": 2, "page_end": 2},
        ]
        self.assertEqual(map_span_to_pages(10, 60, spans), (1, 1))
        self.assertEqual(map_span_to_pages(40, 120, spans), (1, 2))
        self.assertEqual(map_span_to_pages(200, 220, spans), (None, None))


if __name__ == "__main__":
    unittest.main()
