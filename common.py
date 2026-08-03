"""Shared PDF extraction, chunking, and indexing logic used by app.py and ingest.py."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pandas as pd
import pdfplumber
from PIL import Image

import local_models

DATA_DIR = Path("data")
CHUNK_SIZE = 1_100
CHUNK_OVERLAP = 180


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def chunk_text(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + CHUNK_SIZE)
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def table_to_markdown(table: list[list[Any]]) -> str:
    rows = [[clean_text(str(cell or "")) for cell in row] for row in table]
    rows = [row for row in rows if any(row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    frame = pd.DataFrame(rows[1:], columns=rows[0])
    return frame.to_markdown(index=False)


def save_image(raw: bytes, target: Path) -> str | None:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.thumbnail((1800, 1800))
            image.convert("RGB").save(target, "JPEG", quality=90)
        return str(target)
    except Exception:
        return None


def extract_pdf(pdf_bytes: bytes, document_id: str, output_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pdf_path = output_dir / "source.pdf"
    pdf_path.write_bytes(pdf_bytes)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as plumber:
        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            page_text = page.get_text("text")
            for chunk_index, chunk in enumerate(chunk_text(page_text)):
                records.append({
                    "id": f"text-{page_number}-{chunk_index}", "modality": "text", "page": page_number,
                    "content": chunk, "image_path": None,
                })

            for table_index, table in enumerate(plumber.pages[page_index].extract_tables() or []):
                markdown = table_to_markdown(table)
                if markdown:
                    records.append({
                        "id": f"table-{page_number}-{table_index}", "modality": "table", "page": page_number,
                        "content": f"Table on page {page_number}:\n{markdown}", "raw_table": table,
                        "image_path": None,
                    })

            seen_xrefs: set[int] = set()
            for image_index, image_info in enumerate(page.get_images(full=True)):
                xref = image_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                extracted = doc.extract_image(xref)
                raw = extracted.get("image")
                width, height = image_info[2], image_info[3]
                if not raw or width < 64 or height < 64:
                    continue
                path = save_image(raw, output_dir / f"figure_p{page_number}_{image_index}.jpg")
                if not path:
                    continue
                caption = local_models.caption_image(path)
                records.append({
                    "id": f"image-{page_number}-{image_index}", "modality": "image", "page": page_number,
                    "content": f"Figure on page {page_number}: {caption}", "image_path": path,
                })
    doc.close()
    return records


def embed_records(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    vectors = local_models.embed([item["content"] for item in records])
    for record, vector in zip(records, vectors):
        record["embedding"] = vector


def write_index(path: Path, records: list[dict[str, Any]]) -> None:
    payload = {"embedding_model": local_models.EMBED_MODEL, "records": records}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def read_index(path: Path) -> list[dict[str, Any]] | None:
    """Returns None (and skips) if the file predates an embedding-model change."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        # Legacy bare-list format from before write_index() wrapped records.
        return payload
    if payload.get("embedding_model") != local_models.EMBED_MODEL:
        return None
    return payload.get("records", [])


def index_pdf_bytes(pdf_bytes: bytes, data_dir: Path = DATA_DIR) -> tuple[str, list[dict[str, Any]]]:
    """Hash-cached: extract + embed + persist a PDF's records under data_dir/<hash>/."""
    document_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    output_dir = data_dir / document_id
    index_file = output_dir / "index.json"
    if index_file.exists():
        cached = read_index(index_file)
        if cached is not None:
            return document_id, cached
    output_dir.mkdir(parents=True, exist_ok=True)
    records = extract_pdf(pdf_bytes, document_id, output_dir)
    if not records:
        raise RuntimeError("No text, tables, or embedded images could be extracted from this PDF.")
    embed_records(records)
    write_index(index_file, records)
    return document_id, records
