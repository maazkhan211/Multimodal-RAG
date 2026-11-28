"""Multimodal RAG demo: PDF text/tables/figures and scraped web pages, answered fully locally via Ollama."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

import common
import local_models
from common import DATA_DIR


def retrieve(records: list[dict[str, Any]], query: str, limit: int = 6) -> list[dict[str, Any]]:
    query_vector = np.array(local_models.embed([query])[0])
    scores = []
    for record in records:
        vector = np.array(record["embedding"])
        score = float(np.dot(query_vector, vector) / (np.linalg.norm(query_vector) * np.linalg.norm(vector)))
        scores.append((score, record))
    return [{**record, "score": score} for score, record in sorted(scores, reverse=True, key=lambda pair: pair[0])[:limit]]


def index_upload(uploaded_file: Any) -> tuple[str, list[dict[str, Any]]]:
    return common.index_pdf_bytes(uploaded_file.getvalue())


@st.cache_data(show_spinner=False)
def load_all_indexes(_cache_key: str) -> list[dict[str, Any]]:
    """Merge every data/*/index.json into one retrievable record set.

    _cache_key is derived from directory contents so Streamlit reruns don't re-parse
    JSON on every chat turn, but a newly ingested document still invalidates the cache.
    """
    merged: list[dict[str, Any]] = []
    for index_file in sorted(DATA_DIR.glob("*/index.json")):
        records = common.read_index(index_file)
        if not records:
            continue
        merged.extend({**record, "document_id": index_file.parent.name} for record in records)
    return merged


def knowledge_base_cache_key(data_dir: Path = DATA_DIR) -> str:
    stamps = sorted((str(path), path.stat().st_mtime_ns) for path in data_dir.glob("*/index.json"))
    return hashlib.sha256(repr(stamps).encode()).hexdigest()


def merge_records(current: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append records not already loaded. Record ids repeat across documents, so match on both ids."""
    existing = {(record["document_id"], record["id"]) for record in current}
    return current + [record for record in new if (record["document_id"], record["id"]) not in existing]


def evidence_location(item: dict[str, Any]) -> str:
    if item.get("page"):
        return f"page {item['page']}"
    if item.get("url"):
        return item["url"]
    return ""


def main() -> None:
    st.set_page_config(page_title="Multimodal RAG (local)", page_icon="📚", layout="wide")
    st.title("📚 Multimodal RAG — running fully locally via Ollama")
    st.caption("Retrieve text, tables, figures, and scraped web pages — answered by a local Ollama model, no cloud API calls.")

    if "records" not in st.session_state:
        st.session_state.records = []

    with st.sidebar:
        st.header("1. Load knowledge")
        if st.button("Load local knowledge base", use_container_width=True):
            try:
                base_records = load_all_indexes(knowledge_base_cache_key())
                st.session_state.records = merge_records(st.session_state.records, base_records)
                st.success(f"Loaded {len(base_records)} items from data/.")
            except Exception as error:
                st.error(local_models.user_facing_error(error))

        uploaded = st.file_uploader("...or upload a PDF", type="pdf")
        if uploaded and st.button("Extract and index", type="primary", use_container_width=True):
            try:
                with st.spinner("Extracting text, tables, and figures; captioning figures; creating embeddings…"):
                    doc_id, indexed = index_upload(uploaded)
                st.session_state.records = merge_records(
                    st.session_state.records, [{**record, "document_id": doc_id} for record in indexed]
                )
                st.success(f"Indexed {len(indexed)} items.")
            except Exception as error:
                st.error(local_models.user_facing_error(error))

        if st.session_state.records:
            counts = pd.Series([item["modality"] for item in st.session_state.records]).value_counts()
            st.caption("Current index")
            st.json(counts.to_dict())

    if not st.session_state.records:
        st.info(
            "Click **Load local knowledge base** to use the scraped/ingested data in `data/`, "
            "or upload a PDF, then click **Extract and index**. Requires a local Ollama server "
            f"running with `{local_models.CHAT_MODEL}`, `{local_models.EMBED_MODEL}`, and `{local_models.VISION_MODEL}` pulled."
        )
    else:
        st.header("2. Ask a question")
        question = st.chat_input("e.g., What does this company do?")
        if question:
            try:
                with st.spinner("Retrieving evidence and generating a grounded local answer… (can take a while on CPU)"):
                    evidence = retrieve(st.session_state.records, question)
                    answer = local_models.generate_answer(question, evidence)
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    st.markdown(answer)
                st.subheader("Retrieved evidence")
                for index, item in enumerate(evidence, 1):
                    label = f"Source {index} · {item['modality'].title()} · {evidence_location(item)} · relevance {item['score']:.3f}"
                    with st.expander(label):
                        st.code(item["content"], language="markdown")
                        if item.get("image_path"):
                            st.image(item["image_path"], caption=f"Original figure from page {item['page']}")
            except Exception as error:
                st.error(local_models.user_facing_error(error))


if __name__ == "__main__":
    main()
