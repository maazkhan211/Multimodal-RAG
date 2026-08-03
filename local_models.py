"""Thin wrapper around a local Ollama server: embeddings, image captions, and chat answers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ollama
from dotenv import load_dotenv

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "moondream")

# This machine's integrated GPU crashes the Ollama Vulkan backend on model load
# ("llama-server process has terminated: exit status 0xc0000005"). Forcing CPU-only
# inference avoids it; keep this on every call, not just the ones that failed in testing.
_CPU_ONLY_OPTIONS = {"num_gpu": 0}

_client = ollama.Client(host=OLLAMA_HOST)


class OllamaUnavailableError(RuntimeError):
    pass


class OllamaModelMissingError(RuntimeError):
    pass


def _installed_model_names() -> set[str]:
    try:
        response = _client.list()
    except ConnectionError as error:
        raise OllamaUnavailableError(
            f"Can't reach the local Ollama server at {OLLAMA_HOST}. Start it with `ollama serve` "
            "(or launch the Ollama app), then try again."
        ) from error
    return {model.model for model in response.models}


def ensure_ready() -> None:
    """Raise a clear, actionable error if Ollama isn't running or a required model is missing."""
    installed = _installed_model_names()
    required = {CHAT_MODEL, EMBED_MODEL, VISION_MODEL}
    missing = {name for name in required if not any(name == installed_name or installed_name.startswith(f"{name}:") for installed_name in installed)}
    if missing:
        pulls = "\n".join(f"  ollama pull {name}" for name in sorted(missing))
        raise OllamaModelMissingError(
            f"These Ollama models aren't pulled yet: {', '.join(sorted(missing))}.\nRun:\n{pulls}"
        )


def user_facing_error(error: Exception) -> str:
    """Turn local-model errors into actionable UI feedback."""
    if isinstance(error, (OllamaUnavailableError, OllamaModelMissingError)):
        return str(error)
    if isinstance(error, ConnectionError):
        return f"Can't reach the local Ollama server at {OLLAMA_HOST}. Start it with `ollama serve` and try again."
    return str(error)


def embed(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    """Embed a list of strings with the local embedding model, batched to keep requests small."""
    if not texts:
        return []
    vectors: list[list[float]] = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = _client.embed(model=EMBED_MODEL, input=batch, options=_CPU_ONLY_OPTIONS)
            vectors.extend(response.embeddings)
    except ConnectionError as error:
        raise OllamaUnavailableError(user_facing_error(error)) from error
    return vectors


def caption_image(image_path: str | Path) -> str:
    """Ask the local vision model to describe a figure/image for retrieval."""
    prompt = (
        "Describe this technical document figure for retrieval. Include title, chart type, "
        "labels, legend, important values, trends, comparisons, and any caveats. "
        "Do not invent unreadable values."
    )
    try:
        response = _client.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": prompt, "images": [str(image_path)]}],
            options=_CPU_ONLY_OPTIONS,
        )
    except ConnectionError as error:
        raise OllamaUnavailableError(user_facing_error(error)) from error
    return response.message.content.strip()


def generate_answer(question: str, evidence: list[dict[str, Any]]) -> str:
    """Generate a grounded answer from retrieved evidence using the local text model.

    llama3.1 has no vision input, so image evidence is represented by its stored
    caption text only (produced earlier by caption_image); raw image bytes are not
    re-attached here. The UI still displays the original images alongside the answer.
    """
    text_evidence = "\n\n".join(
        f"[Source {index + 1} | {item['modality']} | {_location(item)}]\n{item['content']}"
        for index, item in enumerate(evidence)
    )
    prompt = (
        "Answer only from the provided sources. Cite factual claims with [Source N]. "
        "If the evidence does not answer the question, say so. Image sources are represented "
        "by a caption describing the original figure.\n\n"
        f"Question: {question}\n\nRetrieved sources:\n{text_evidence}"
    )
    try:
        response = _client.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options=_CPU_ONLY_OPTIONS,
        )
    except ConnectionError as error:
        raise OllamaUnavailableError(user_facing_error(error)) from error
    return response.message.content.strip()


def _location(item: dict[str, Any]) -> str:
    if item.get("page"):
        return f"page {item['page']}"
    return item.get("url", "")
