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

    def test_upload_rejects_non_pdf(self):
        client = TestClient(app)
        resp = client.post(
            "/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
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


if __name__ == "__main__":
    unittest.main()
