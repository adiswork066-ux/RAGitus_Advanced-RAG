import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from api.main import app, sanitize_collection_name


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
        self.assertIn("ollama", body["dependencies"])

    def test_upload_rejects_non_pdf(self):
        client = TestClient(app)
        resp = client.post(
            "/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
