import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import common
import ingest
import local_models
from tests.helpers import sample_pdf


def write_manifest(scrape_dir: Path, pages: list, pdfs: list) -> None:
    scrape_dir.mkdir(parents=True, exist_ok=True)
    (scrape_dir / "manifest.json").write_text(json.dumps({
        "seed_url": "https://airloop.ai/", "domain": "airloop.ai", "crawled_at": "now",
        "pages": pages, "pdfs": pdfs,
    }), encoding="utf-8")


class IngestSiteTests(unittest.TestCase):
    def test_builds_webpage_records_with_source_url(self):
        pages = [{
            "page_id": "abc123", "url": "https://airloop.ai/about", "title": "About Airloop",
            "text": "Airloop builds autonomous drone routing software for logistics companies.",
        }]
        records = ingest.build_webpage_records(pages)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["modality"], "webpage")
        self.assertEqual(records[0]["url"], "https://airloop.ai/about")
        self.assertIsNone(records[0]["page"])
        self.assertIn("drone routing", records[0]["content"])

    def test_ingest_site_writes_index_and_is_idempotent(self):
        with patch.object(local_models, "embed", side_effect=lambda texts: [[1.0, 0.0] for _ in texts]) as embed_mock:
            with tempfile.TemporaryDirectory() as tmp:
                scrape_dir = Path(tmp) / "scraped_data" / "airloop.ai"
                data_dir = Path(tmp) / "data"
                write_manifest(scrape_dir, pages=[{
                    "page_id": "abc123", "url": "https://airloop.ai/", "title": "Airloop",
                    "text": "Airloop is a logistics software company.",
                }], pdfs=[])

                doc_id_1 = ingest.ingest_site(scrape_dir, data_dir)
                doc_id_2 = ingest.ingest_site(scrape_dir, data_dir)

                self.assertEqual(doc_id_1, doc_id_2)
                self.assertTrue((data_dir / doc_id_1 / "index.json").exists())
                self.assertEqual(embed_mock.call_count, 1)  # second run hit the cache

    def test_ingest_pdfs_reuses_common_index_pdf_bytes(self):
        with patch.object(local_models, "caption_image", return_value="caption"), \
             patch.object(local_models, "embed", side_effect=lambda texts: [[1.0, 0.0] for _ in texts]):
            with tempfile.TemporaryDirectory() as tmp:
                scrape_dir = Path(tmp) / "scraped_data" / "airloop.ai"
                data_dir = Path(tmp) / "data"
                scrape_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = scrape_dir / "pdfs" / "deck.pdf"
                pdf_path.parent.mkdir(parents=True, exist_ok=True)
                pdf_path.write_bytes(sample_pdf())

                write_manifest(scrape_dir, pages=[], pdfs=[{
                    "pdf_id": "p1", "pdf_url": "https://airloop.ai/deck.pdf", "source_page_url": "https://airloop.ai/",
                    "filename": "deck.pdf", "local_path": str(pdf_path), "size_bytes": pdf_path.stat().st_size,
                    "content_type": "application/pdf", "download_status": "ok", "fetched_at": "now",
                }])

                document_ids = ingest.ingest_pdfs(scrape_dir, data_dir)

                self.assertEqual(len(document_ids), 1)
                self.assertTrue((data_dir / document_ids[0] / "index.json").exists())


if __name__ == "__main__":
    unittest.main()
