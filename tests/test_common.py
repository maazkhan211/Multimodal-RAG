import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import common
import local_models
from tests.helpers import sample_pdf


class CommonTests(unittest.TestCase):
    def test_chunk_and_table_formatting(self):
        self.assertEqual(common.chunk_text("  hello\n world "), ["hello world"])
        markdown = common.table_to_markdown([["Quarter", "Revenue"], ["Q3", "$12m"]])
        self.assertIn("Quarter", markdown)
        self.assertIn("$12m", markdown)

    def test_extracts_text_table_and_image(self):
        with patch.object(local_models, "caption_image", return_value="A bar chart titled Quarterly Revenue: Q3 is highest."):
            with tempfile.TemporaryDirectory() as temporary:
                records = common.extract_pdf(sample_pdf(), "test", Path(temporary))

                self.assertTrue(any(record["modality"] == "text" for record in records))
                self.assertTrue(any(record["modality"] == "table" and "$12m" in record["content"] for record in records))
                figures = [record for record in records if record["modality"] == "image"]
                self.assertEqual(len(figures), 1)
                self.assertTrue(Path(figures[0]["image_path"]).exists())
                self.assertIn("Q3 is highest", figures[0]["content"])

    def test_index_pdf_bytes_is_hash_cached(self):
        with patch.object(local_models, "caption_image", return_value="caption"), \
             patch.object(local_models, "embed", side_effect=lambda texts: [[1.0, 0.0] for _ in texts]) as embed_mock:
            with tempfile.TemporaryDirectory() as temporary:
                data_dir = Path(temporary)
                pdf_bytes = sample_pdf()
                doc_id_1, records_1 = common.index_pdf_bytes(pdf_bytes, data_dir=data_dir)
                doc_id_2, records_2 = common.index_pdf_bytes(pdf_bytes, data_dir=data_dir)

        self.assertEqual(doc_id_1, doc_id_2)
        self.assertEqual(len(records_1), len(records_2))
        # Second call should hit the cache, not re-embed.
        self.assertEqual(embed_mock.call_count, 1)

    def test_read_index_skips_records_from_a_different_embedding_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            index_file = Path(temporary) / "index.json"
            common.write_index(index_file, [{"id": "a", "content": "x", "embedding": [1.0]}])
            with patch.object(local_models, "EMBED_MODEL", "a-different-model"):
                self.assertIsNone(common.read_index(index_file))
            self.assertIsNotNone(common.read_index(index_file))


if __name__ == "__main__":
    unittest.main()
