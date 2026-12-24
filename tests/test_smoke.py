import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import fitz

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient

from api.main import app, sanitize_collection_name
from ingestion.chunker import chunk_document
from ingestion.table_extractor import extract_tables, get_db, query_table
from ingestion.visual_extractor import (
    compute_chart_analytics,
    delete_collection_visuals,
    extract_visuals,
    resolve_visual_abs_path,
    visuals_to_chunks,
)
from llm.classifier import classify_query, is_visual_query


class SmokeTests(unittest.TestCase):
    def test_sanitize_collection_name(self):
        self.assertEqual(
            sanitize_collection_name("AIML Question Bank – Complete Worked Solutions.pdf"),
            "aiml_question_bank_complete_worked_solutions",
        )
        self.assertEqual(
            sanitize_collection_name("101410233_Unit-1_.pdf"),
            "101410233_unit-1",
        )
        self.assertEqual(sanitize_collection_name("a.pdf"), "a00")
        self.assertEqual(sanitize_collection_name("report_q4.docx"), "report_q4")
        self.assertEqual(sanitize_collection_name("metrics.xlsx"), "metrics")
        self.assertEqual(sanitize_collection_name("chart_fig1.png"), "chart_fig1")
        self.assertEqual(sanitize_collection_name("---.pdf"), "doc")
        self.assertLessEqual(len(sanitize_collection_name("x" * 600 + ".pdf")), 512)

    def test_health_endpoint(self):
        client = TestClient(app)
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("chromadb_dir", body["dependencies"])
        self.assertIn("groq_api_key_set", body["dependencies"])
        self.assertIn("openrouter_api_key_set", body["dependencies"])
        self.assertIn("visual_rag_enabled", body["dependencies"])
        self.assertIn("ollama", body["dependencies"])

    def test_upload_rejects_unsupported_file(self):
        client = TestClient(app)
        resp = client.post(
            "/upload",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        self.assertEqual(resp.status_code, 400)

    def test_ask_stream_uses_utf8_charset(self):
        client = TestClient(app)
        with patch("api.main.prepare_ask_stream", return_value=(iter(["δ — × ∈"]), [])):
            resp = client.post("/ask", json={"question": "test", "collection": "demo"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("charset=utf-8", resp.headers.get("content-type", "").lower())
        self.assertEqual(resp.text, "δ — × ∈")

    def test_visual_query_classification_and_analytics(self):
        self.assertTrue(is_visual_query("What does Figure 2 show?"))
        self.assertTrue(is_visual_query("Explain the system architecture diagram"))
        self.assertFalse(is_visual_query("What is the company headquarters address?"))
        self.assertEqual(classify_query("Compare values in the bar chart"), "hybrid")
        self.assertEqual(classify_query("Explain Table 7 in simple words"), "hybrid")

        stats = compute_chart_analytics(
            "| Year | Revenue |\n|---|---|\n| 2024 | $100 |\n| 2025 | $150 |\n"
        )
        self.assertIn("min=100 (2024)", stats)
        self.assertIn("max=150 (2025)", stats)
        self.assertIn("sum=250", stats)

    def test_docker_requirements_pins(self):
        req_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "requirements.docker.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            lines = [ln.strip().lower() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        pkgs = [ln.split("==")[0].split(">=")[0].split("<")[0] for ln in lines]
        self.assertIn("ollama", pkgs)
        self.assertIn("tokenizers==0.22.2", lines)

    def test_visual_path_traversal_and_chunks(self):
        self.assertEqual(resolve_visual_abs_path("../../etc/passwd"), "")
        client = TestClient(app)
        resp = client.get("/visual/nonexistent_col/missing.png")
        self.assertEqual(resp.status_code, 404)

        chunks = visuals_to_chunks(
            [
                {
                    "page_num": 3,
                    "fig_idx": 1,
                    "visual_type": "chart",
                    "figure_label": "Figure 1",
                    "title": "Revenue Growth",
                    "units": "$ billions",
                    "summary": "Revenue rose steadily.",
                    "data_table": "| Year | Revenue |\n|---|---|\n| 2024 | 80 |\n| 2025 | 100 |",
                    "computed_stats": "VERIFIED CHART STATS: Revenue: min=80",
                    "mermaid": "",
                    "equations_latex": "",
                    "key_facts": ["2025 revenue was 100"],
                    "ocr_text": "2024 80 2025 100",
                    "rel_image_path": "demo/page_3_fig_1.png",
                    "vlm_model": "mock",
                }
            ],
            "demo.pdf",
            "/tmp/demo.pdf",
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_type"], "visual")
        self.assertEqual(chunks[0]["page_num"], 3)
        self.assertIn("Extracted Chart Data Table", chunks[0]["text"])

    def test_synthetic_pdf_vector_chart_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "chart_test.pdf")
            doc = fitz.open()
            page = doc.new_page(width=612, height=792)
            # Draw a vector bar chart with axes and caption
            page.draw_line((80, 320), (420, 320), color=(0, 0, 0), width=2)
            page.draw_line((80, 120), (80, 320), color=(0, 0, 0), width=2)
            page.draw_rect(fitz.Rect(120, 220, 180, 320), color=(0, 0, 1), fill=(0.2, 0.4, 0.9))
            page.draw_rect(fitz.Rect(240, 160, 300, 320), color=(0, 0.5, 0), fill=(0.1, 0.7, 0.3))
            page.insert_text((135, 335), "2024", fontsize=11)
            page.insert_text((255, 335), "2025", fontsize=11)
            page.insert_text((80, 355), "Figure 1: Annual Revenue Chart ($ Billions)", fontsize=12)
            doc.save(pdf_path)
            doc.close()

            fake_vlm_json = json.dumps(
                {
                    "is_meaningful": True,
                    "visual_type": "chart",
                    "figure_label": "Figure 1",
                    "title": "Annual Revenue Chart",
                    "units": "$ Billions",
                    "summary": "Bar chart showing revenue growth from 2024 to 2025.",
                    "data_table": "| Year | Revenue |\n|---|---|\n| 2024 | 100 |\n| 2025 | 160 |",
                    "mermaid": "",
                    "equations_latex": "",
                    "key_facts": ["2025 is 60% higher than 2024"],
                }
            )
            col_name = "test_synthetic_chart_col"
            try:
                with patch("ingestion.visual_extractor.call_vlm", return_value=(fake_vlm_json, "mock-vlm")):
                    visuals = extract_visuals(pdf_path, col_name)
                self.assertEqual(len(visuals), 1)
                self.assertEqual(visuals[0]["visual_type"], "chart")
                self.assertTrue(os.path.exists(resolve_visual_abs_path(visuals[0]["rel_image_path"])))
                self.assertIn("VERIFIED CHART STATS", visuals[0]["computed_stats"])
            finally:
                delete_collection_visuals(col_name, pdf_path=pdf_path)

            # Verify ocr-fallback-only runs are not written as a persistent cache.
            fallback_col = "test_ocr_fallback_nocache"
            cache_file = f"{pdf_path}.{fallback_col}.visuals.cache.json"
            try:
                with patch("ingestion.visual_extractor.call_vlm", side_effect=RuntimeError("429")):
                    fb_visuals = extract_visuals(pdf_path, fallback_col)
                self.assertEqual(len(fb_visuals), 1)
                self.assertEqual(fb_visuals[0]["vlm_model"], "ocr-fallback")
                self.assertFalse(os.path.exists(cache_file))
            finally:
                delete_collection_visuals(fallback_col, pdf_path=pdf_path)

    def test_table_caption_page_chunking_and_sqlite_preserve(self):
        sample_md = (
            "[Page 19]\n"
            "Some analysis before table.\n\n"
            "| Methods | Recomputation Ratio | Mean Accuracy (%) |\n"
            "|---|---|---|\n"
            "| REPRISE (w = 256) | 0.1 | 29.00 |\n"
            "| LinearKV (w/ EPIC) | 0.2 | 27.33 |\n\n"
            "Table 7: Performance on BrowseComp-Plus with Qwen3.5-9B.\n"
        )
        parsed = {
            "filename": "paper.pdf",
            "filepath": "/tmp/paper.pdf",
            "content": sample_md,
            "method": "pymupdf4llm",
        }
        chunks = chunk_document(parsed)
        tbl_chunks = [c for c in chunks if c.get("chunk_type") == "table"]
        self.assertEqual(len(tbl_chunks), 1)
        self.assertEqual(tbl_chunks[0]["table_label"], "Table 7")
        self.assertEqual(tbl_chunks[0]["page_num"], 19)
        self.assertIn("REPRISE (w = 256)", tbl_chunks[0]["text"])
        self.assertIn("Table 7:", tbl_chunks[0]["text"])

        col = "test_table7_preserve_col"
        try:
            n1 = extract_tables(parsed, col, clear_existing=True)
            self.assertGreater(n1, 0)
            chart_parsed = {
                "filename": "charts.pdf",
                "content": "## Figure 1 Chart\n\n| Agent | Repeat Rate |\n|---|---|\n| Pi | 49.5% |\n",
            }
            n2 = extract_tables(chart_parsed, col, clear_existing=False)
            self.assertGreater(n2, 0)
            res = query_table("Explain Table 7 on which page number?", col)
            self.assertTrue(any("table 7" in r["table_name"].lower() for r in res))
        finally:
            conn = get_db()
            conn.execute("DELETE FROM financial_data WHERE collection_name = ?", (col,))
            conn.commit()
            conn.close()

    def test_per_session_memory_and_admin_delete_guard(self):
        from llm.generator import clear_history, get_history

        s1 = get_history("user_alpha")
        s2 = get_history("user_beta")
        s1.append({"role": "user", "content": "Hello from alpha"})
        s2.append({"role": "user", "content": "Hello from beta"})
        self.assertEqual(len(get_history("user_alpha")), 1)
        self.assertEqual(get_history("user_beta")[0]["content"], "Hello from beta")

        client = TestClient(app)
        resp = client.post("/reset_memory", json={"session_id": "user_alpha"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(get_history("user_alpha")), 0)
        self.assertEqual(len(get_history("user_beta")), 1)
        clear_history("user_beta")

        with patch.dict(os.environ, {"ADMIN_TOKEN": "super-secret-token"}):
            r_unauth = client.delete("/document/nonexistent_demo")
            self.assertEqual(r_unauth.status_code, 403)
            r_wrong = client.delete(
                "/document/nonexistent_demo", headers={"X-Admin-Token": "wrong"}
            )
            self.assertEqual(r_wrong.status_code, 403)
            r_auth = client.delete(
                "/document/nonexistent_demo",
                headers={"X-Admin-Token": "super-secret-token"},
            )
            self.assertEqual(r_auth.status_code, 404)

    def test_multiformat_parsing_docx_xlsx_csv_txt_and_image(self):
        import docx as py_docx
        import openpyxl
        from PIL import Image, ImageDraw
        from ingestion.parser import parse_document

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. TXT
            txt_p = os.path.join(tmpdir, "notes.txt")
            with open(txt_p, "w", encoding="utf-8") as f:
                f.write("RAGitus supports multi-format uploads.")
            res_txt = parse_document(txt_p)
            self.assertIn("[Page 1]", res_txt["content"])
            self.assertIn("multi-format uploads", res_txt["content"])

            # 2. CSV -> Markdown pipe table -> SQLite
            csv_p = os.path.join(tmpdir, "revenue.csv")
            with open(csv_p, "w", encoding="utf-8") as f:
                f.write("Segment,2024,2025\nCloud,1200,1850\n")
            res_csv = parse_document(csv_p)
            self.assertIn("| Segment | 2024 | 2025 |", res_csv["content"])
            col_csv = "test_csv_multiformat"
            try:
                n_rows = extract_tables(res_csv, col_csv, clear_existing=True)
                self.assertGreater(n_rows, 0)
            finally:
                conn = get_db()
                conn.execute("DELETE FROM financial_data WHERE collection_name = ?", (col_csv,))
                conn.commit()
                conn.close()

            # 3. XLSX
            xlsx_p = os.path.join(tmpdir, "metrics.xlsx")
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Summary"
            ws.append(["Method", "Accuracy"])
            ws.append(["REPRISE", 29])
            wb.save(xlsx_p)
            res_xlsx = parse_document(xlsx_p)
            self.assertIn("## Sheet: Summary", res_xlsx["content"])
            self.assertIn("| REPRISE | 29 |", res_xlsx["content"])

            # 4. DOCX
            docx_p = os.path.join(tmpdir, "spec.docx")
            d = py_docx.Document()
            d.add_heading("Architecture Overview", level=1)
            d.add_paragraph("Uses hybrid retrieval with SQLite.")
            tbl = d.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "Component"
            tbl.cell(0, 1).text = "Role"
            tbl.cell(1, 0).text = "SQLite"
            tbl.cell(1, 1).text = "Tables"
            d.save(docx_p)
            res_docx = parse_document(docx_p)
            self.assertIn("# Architecture Overview", res_docx["content"])
            self.assertIn("| SQLite | Tables |", res_docx["content"])

            # 5. PNG image visual extraction
            png_p = os.path.join(tmpdir, "chart.png")
            im = Image.new("RGB", (320, 200), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            dr.rectangle([40, 80, 100, 170], fill=(30, 90, 220))
            dr.rectangle([140, 40, 200, 170], fill=(16, 185, 129))
            im.save(png_p)
            col_img = "test_img_multiformat"
            try:
                with patch("ingestion.visual_extractor.call_vlm", side_effect=RuntimeError("mock offline")):
                    vis = extract_visuals(png_p, col_img)
                self.assertEqual(len(vis), 1)
                self.assertEqual(vis[0]["page_num"], 1)
            finally:
                delete_collection_visuals(col_img, pdf_path=png_p)

    def test_embed_provider_switch(self):
        from ingestion.embedder import _get_embedding_function

        with patch.dict(os.environ, {"EMBED_PROVIDER": "local_onnx"}):
            with patch("ingestion.embedder.embedding_functions.DefaultEmbeddingFunction", return_value="onnx_ef") as m_def:
                self.assertEqual(_get_embedding_function(), "onnx_ef")
                m_def.assert_called_once()

        with patch.dict(os.environ, {"EMBED_PROVIDER": "ollama"}):
            with patch("ingestion.embedder.embedding_functions.OllamaEmbeddingFunction", return_value="ollama_ef") as m_oll:
                self.assertEqual(_get_embedding_function(), "ollama_ef")
                m_oll.assert_called_once()

    def test_visual_routing_skips_vlm_on_text_and_respects_budget(self):
        from llm.generator import _collect_visual_evidence
        from llm.vlm_client import stream_vlm

        with tempfile.TemporaryDirectory() as tmpdir:
            img_p = os.path.join(tmpdir, "page_1_fig_1.png")
            with open(img_p, "wb") as f:
                f.write(b"fake")
            chunks = [
                {"text": "Cloud computing definition...", "metadata": {"chunk_type": "text"}},
                {
                    "text": "Diagram overview",
                    "metadata": {"chunk_type": "visual", "image_path": "demo/page_1_fig_1.png", "page_num": 1},
                },
                {"text": "Examples include IaaS...", "metadata": {"chunk_type": "text"}},
            ]
            with patch("llm.generator.resolve_visual_abs_path", return_value=img_p):
                # Pure text question should not trigger slow VLM image calls for an incidental visual chunk.
                src_text, paths_text = _collect_visual_evidence(chunks, "What is cloud computing?", "demo")
                self.assertEqual((src_text, paths_text), ([], []))
                # Explicit visual question still attaches the visual proof.
                src_vis, paths_vis = _collect_visual_evidence(chunks, "Explain Figure 1 diagram", "demo")
                self.assertEqual(len(src_vis), 1)
                self.assertEqual(paths_vis, [img_p])

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            with patch("llm.vlm_client._post_openrouter", side_effect=TimeoutError("stalled")) as m_post:
                with self.assertRaises(RuntimeError):
                    list(stream_vlm([{"role": "user", "content": "hi"}], timeout=5, total_budget=0.0))
                m_post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
