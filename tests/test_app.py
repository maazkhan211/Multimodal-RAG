import unittest
from unittest.mock import patch

import app
import local_models


class RetrievalAndAnswerTests(unittest.TestCase):
    def test_retrieval_ranks_relevant_record_first(self):
        records = [
            {"id": "a", "modality": "text", "page": 1, "content": "Q3 revenue chart", "embedding": [1.0, 0.0]},
            {"id": "b", "modality": "text", "page": 2, "content": "operating temperature", "embedding": [0.0, 1.0]},
        ]
        with patch.object(local_models, "embed", return_value=[[1.0, 0.0]]):
            evidence = app.retrieve(records, "revenue", limit=2)
        self.assertEqual(evidence[0]["id"], "a")

    def test_answer_uses_image_caption_text_not_raw_bytes(self):
        evidence = [{
            "id": "image-1-0", "modality": "image", "page": 1,
            "content": "Figure on page 1: A bar chart titled Quarterly Revenue: Q3 is highest.",
            "image_path": "does/not/matter.jpg",
        }]
        captured = {}

        def fake_chat(model, messages, options=None):
            captured["messages"] = messages
            from types import SimpleNamespace
            return SimpleNamespace(message=SimpleNamespace(content="Q3 has the highest revenue [Source 1]."))

        with patch.object(local_models, "_client") as client:
            client.chat.side_effect = fake_chat
            answer = local_models.generate_answer("Which quarter is highest?", evidence)

        self.assertIn("Q3", answer)
        prompt = client.chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("Q3 is highest", prompt)
        self.assertNotIn("images", client.chat.call_args.kwargs["messages"][0])

    def test_user_facing_error_for_missing_model(self):
        error = local_models.OllamaModelMissingError("pull moondream first")
        self.assertIn("pull moondream", local_models.user_facing_error(error))

    def test_merge_keeps_same_id_from_different_documents(self):
        first = [{"id": "text-1-0", "document_id": "a"}]
        second = [{"id": "text-1-0", "document_id": "b"}]
        merged = app.merge_records(first, second)
        self.assertEqual(len(merged), 2)
        self.assertEqual(app.merge_records(merged, second), merged)

    def test_evidence_location_prefers_page_then_url(self):
        self.assertEqual(app.evidence_location({"page": 3}), "page 3")
        self.assertEqual(app.evidence_location({"page": None, "url": "https://example.com/about"}), "https://example.com/about")
        self.assertEqual(app.evidence_location({}), "")


if __name__ == "__main__":
    unittest.main()
