import time
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from api import AnswerDraft, FALLBACK_NO_RESULTS, create_app


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results if results is not None else [{
            "text": "Employees can request paid leave through the People portal.",
            "metadata": {
                "source": "policies/leave_policy.pdf",
                "filename": "leave_policy.pdf",
                "locator": "page:4",
                "file_type": "pdf",
            },
        }]

    def search(self, query):
        return {"results": self.results}


def make_client(answerer=None, results=None, timeout=0.2, api_key="test-key"):
    return TestClient(create_app(FakeRetriever(results), answerer, api_key=api_key,
                                 llm_timeout_seconds=timeout))


class AskApiTests(unittest.TestCase):
    def test_health_and_swagger_demo_are_public(self):
        client = make_client()
        self.assertEqual(client.get("/health").json(), {"status": "ok"})
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/docs").status_code, 200)
        self.assertEqual(client.get("/openapi.json").status_code, 200)

    def test_ask_requires_api_key(self):
        client = make_client()
        self.assertEqual(client.post("/ask", json={"question": "How do I request leave?"}).status_code, 401)
        self.assertEqual(client.post("/ask", json={"question": "How do I request leave?"},
                                     headers={"X-API-Key": "wrong"}).status_code, 401)
        no_key_client = make_client(api_key=None)
        self.assertEqual(no_key_client.post("/ask", json={"question": "How do I request leave?"},
                                            headers={"X-API-Key": "anything"}).status_code, 503)

    def test_ask_returns_answer_and_valid_inline_citation(self):
        llm = Mock()
        llm.answer.return_value = AnswerDraft(
            "Employees request paid leave in the People portal [leave_policy.pdf, p.4].", 0.86)
        response = make_client(llm).post("/ask", json={"question": "How do I request leave?"},
                                         headers={"X-API-Key": "test-key"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("[leave_policy.pdf, p.4]", body["answer"])
        self.assertEqual(body["sources"][0]["file"], "leave_policy.pdf")
        self.assertEqual(body["sources"][0]["page"], 4)
        self.assertEqual(body["sources"][0]["snippet"], "Employees can request paid leave through the People portal.")
        self.assertEqual(body["confidence"], 0.86)

    def test_invalid_citation_is_replaced_with_valid_source_fallback(self):
        llm = Mock()
        llm.answer.return_value = AnswerDraft("Take leave [secret_policy.pdf, p.99].", 0.99)
        body = make_client(llm).post("/ask", json={"question": "How do I request leave?"},
                                     headers={"X-API-Key": "test-key"}).json()
        self.assertNotIn("secret_policy.pdf", body["answer"])
        self.assertIn("[leave_policy.pdf, p.4]", body["answer"])
        self.assertEqual(body["confidence"], 0.0)

    def test_no_results_returns_explicit_fallback(self):
        llm = Mock()
        response = make_client(llm).post("/ask", json={"question": "Does Neptune have moon ladders?"},
                                         headers={"X-API-Key": "test-key"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], FALLBACK_NO_RESULTS)
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(response.json()["confidence"], 0.0)
        llm.answer.assert_not_called()

        empty_client = make_client(llm, results=[])
        self.assertEqual(empty_client.post("/ask", json={"question": "What is the leave policy?"},
                                           headers={"X-API-Key": "test-key"}).json()["sources"], [])

    def test_llm_failure_and_timeout_return_cited_errors(self):
        failing_llm = Mock()
        failing_llm.answer.side_effect = RuntimeError("model unavailable")
        failure = make_client(failing_llm).post("/ask", json={"question": "How do I request leave?"},
                                                headers={"X-API-Key": "test-key"})
        self.assertEqual(failure.status_code, 502)
        self.assertEqual(failure.json()["error"], "llm_failure")
        self.assertIn("[leave_policy.pdf, p.4]", failure.json()["answer"])

        slow_llm = Mock()
        slow_llm.answer.side_effect = lambda *_: (time.sleep(0.1), AnswerDraft("late", 0.9))[1]
        timeout = make_client(slow_llm, timeout=0.01).post(
            "/ask", json={"question": "How do I request leave?"}, headers={"X-API-Key": "test-key"})
        self.assertEqual(timeout.status_code, 504)
        self.assertEqual(timeout.json()["error"], "llm_timeout")
        self.assertIn("[leave_policy.pdf, p.4]", timeout.json()["answer"])


if __name__ == "__main__":
    unittest.main()
