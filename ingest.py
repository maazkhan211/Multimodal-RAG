"""Turn a scraper.py output directory (manifest.json + downloaded PDFs) into data/<id>/index.json.

Usage:
    python ingest.py --scrape-dir scraped_data/airloop.ai
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import common
import local_models
from common import DATA_DIR


def load_manifest(scrape_dir: Path) -> dict[str, Any]:
    manifest_path = scrape_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest.json found in {scrape_dir}. Run scraper.py first.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def build_webpage_records(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for page in pages:
        text = page.get("text", "")
        title = page.get("title") or page["url"]
        for chunk_index, chunk in enumerate(common.chunk_text(text)):
            records.append({
                "id": f"webpage-{page['page_id']}-{chunk_index}",
                "modality": "webpage",
                "page": None,
                "url": page["url"],
                "title": title,
                "content": f"{title}\n{chunk}",
                "image_path": None,
            })
    return records


def ingest_site(scrape_dir: Path, data_dir: Path = DATA_DIR) -> str | None:
    manifest = load_manifest(scrape_dir)
    records = build_webpage_records(manifest.get("pages", []))
    if not records:
        print("No page text found to ingest.")
        return None

    domain = manifest.get("domain", scrape_dir.name)
    domain_slug = "".join(char if char.isalnum() else "-" for char in domain).strip("-")
    manifest_hash = hashlib.sha256(json.dumps(manifest.get("pages", []), sort_keys=True).encode()).hexdigest()[:8]
    document_id = f"site-{domain_slug}-{manifest_hash}"
    output_dir = data_dir / document_id
    index_file = output_dir / "index.json"
    if index_file.exists() and common.read_index(index_file) is not None:
        print(f"Webpages already ingested at {index_file}, skipping (embedding model unchanged).")
        return document_id

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Embedding {len(records)} webpage chunks from {len(manifest.get('pages', []))} pages...")
    common.embed_records(records)
    common.write_index(index_file, records)
    print(f"Wrote {index_file}")
    return document_id


def ingest_pdfs(scrape_dir: Path, data_dir: Path = DATA_DIR) -> list[str]:
    manifest = load_manifest(scrape_dir)
    document_ids: list[str] = []
    for pdf in manifest.get("pdfs", []):
        if pdf.get("download_status") != "ok" or not pdf.get("local_path"):
            continue
        pdf_path = Path(pdf["local_path"])
        if not pdf_path.exists():
            print(f"Skipping missing file: {pdf_path}")
            continue
        try:
            print(f"Ingesting PDF: {pdf['pdf_url']}")
            document_id, records = common.index_pdf_bytes(pdf_path.read_bytes(), data_dir=data_dir)
            document_ids.append(document_id)
            print(f"  -> {data_dir / document_id / 'index.json'} ({len(records)} items)")
        except Exception as error:
            print(f"  Failed to ingest {pdf['pdf_url']}: {error}")
    return document_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a scraped site into the local RAG knowledge base.")
    parser.add_argument("--scrape-dir", required=True, type=Path)
    parser.add_argument("--data-dir", default=DATA_DIR, type=Path)
    args = parser.parse_args()

    local_models.ensure_ready()

    site_doc_id = ingest_site(args.scrape_dir, args.data_dir)
    pdf_doc_ids = ingest_pdfs(args.scrape_dir, args.data_dir)

    total = (1 if site_doc_id else 0) + len(pdf_doc_ids)
    print(f"\nIngested {total} document(s) into {args.data_dir}/.")


if __name__ == "__main__":
    main()
