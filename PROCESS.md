# Process report: website scraper + fully-local multimodal RAG

This documents what was built, in what order, and how it was verified that **no step
in the pipeline calls an online/cloud LLM**. Everything — scraping, embeddings, image
captioning, and answer generation — runs on this machine via [Ollama](https://ollama.com).

## 1. Starting point

The project began as a Streamlit "Multimodal PDF RAG" (`app.py`) that only accepted one
manually uploaded PDF per session and depended entirely on OpenAI's hosted API
(`OPENAI_API_KEY`) for embeddings, figure captioning, and answer generation.

## 2. What changed — file by file

| File | Role |
| --- | --- |
| [`local_models.py`](local_models.py) | Thin wrapper around a **local** Ollama server. All embedding, captioning, and answer calls go through here. No `openai` import anywhere in this project's own code. |
| [`common.py`](common.py) | Shared PDF extraction/chunking/indexing logic (moved out of `app.py`), calls `local_models` for captions/embeddings. |
| [`app.py`](app.py) | Streamlit UI. Dropped all OpenAI usage; retrieval and answers now go through `local_models`/`common`. Added a **"Load local knowledge base"** button that merges every `data/*/index.json` (scraped site + any uploaded PDFs) into one chat session. |
| [`scraper.py`](scraper.py) | Standalone crawler: same-domain BFS from a seed URL, `robots.txt`-respecting, rate-limited. Extracts page text/title/metadata and downloads any linked PDFs, verified by `Content-Type` before saving. |
| [`ingest.py`](ingest.py) | Turns a `scraper.py` output folder into `data/<id>/index.json` entries (same format/cache convention as manually uploaded PDFs), embedding everything locally. |
| `requirements.txt` / `.env.example` | `openai` package removed entirely; added `requests`, `beautifulsoup4`, `lxml`, `ollama`. Config is now `OLLAMA_HOST` / `OLLAMA_CHAT_MODEL` / `OLLAMA_EMBED_MODEL` / `OLLAMA_VISION_MODEL` — no API keys. |
| `tests/` | Rewritten to mock the local model layer (`local_models`) instead of the OpenAI SDK. 19 tests, all network-free. |

## 3. Local model stack (via Ollama)

| Purpose | Model | Size | Env var |
| --- | --- | --- | --- |
| Answer generation | `llama3.1` | 4.9 GB | `OLLAMA_CHAT_MODEL` |
| Embeddings | `nomic-embed-text` | 274 MB | `OLLAMA_EMBED_MODEL` |
| Image captioning | `moondream` | ~1.7 GB | `OLLAMA_VISION_MODEL` |

All three run against `http://localhost:11434` (Ollama's local HTTP API). `llama3.1`
has no vision input, so the final answer step reasons over each image's stored
`moondream` caption rather than raw image bytes — the UI still displays the original
figure image alongside the answer.

### Hardware issue found and fixed

This machine has no CUDA GPU (integrated AMD Radeon R7 M340 / Intel HD 620). Ollama's
Vulkan GPU-offload backend **crashed on model load** on this hardware:

```
llama-server process has terminated: exit status 0xc0000005:
The instruction at 0xp referenced memory at 0xp. The memory could not be s.
```

Fix: every Ollama call in `local_models.py` passes `options={"num_gpu": 0}`, forcing
CPU-only inference. This resolved the crash. Tradeoff: CPU-only `llama3.1` inference is
slow on this CPU (i7-7500U, dual-core) — roughly **1–6 minutes per answer** depending on
question/evidence size. See `RUN_AND_TEST.md` for how to swap in a smaller/faster model
if that's too slow for regular use.

## 4. Scraper run against airloop.ai

```
python scraper.py https://airloop.ai/ --output-dir scraped_data --max-pages 15
```

Result: the site converged to **13 unique pages** (a couple of extra fetches were an
`http://www.` duplicate of the homepage and a near-empty `/admin/public/home` login
redirect) — well within the page cap, so it's the full site, not a truncated crawl.
**0 PDF links** were found anywhere on the site; it's a pure marketing site with no
downloadable documents. Output:

- [`scraped_data/airloop.ai/pages.csv`](scraped_data/airloop.ai/pages.csv) — one row per page (URL, title, text length, link counts, etc.)
- `scraped_data/airloop.ai/pdfs.csv` — header only (no PDFs found)
- `scraped_data/airloop.ai/manifest.json` — full structured data, what `ingest.py` reads
- `scraped_data/airloop.ai/pages/*.txt` — full extracted text per page

## 5. Ingestion

```
python ingest.py --scrape-dir scraped_data/airloop.ai
```

Embedded 68 chunked webpage records locally with `nomic-embed-text` and wrote
`data/site-airloop-ai-bdc6bfe7/index.json`. No cloud calls — confirmed via the Ollama
server log, which shows the embedding requests hitting `127.0.0.1:11434`.

## 6. End-to-end verification

1. **Automated tests**: `python -m unittest discover -s tests -v` → **19/19 passed**, fully mocked, no network calls.
2. **Live browser test**: started `streamlit run app.py`, clicked **Load local knowledge base** (loaded 68 items), asked *"What does Airloop do?"* in the chat.
   - Got a correct, cited answer describing Airloop's drone/AI-based pavement and road-asset monitoring services, sourced from the scraped pages (`[Source 1]`, `[Source 5]`, etc., each linking back to a real page URL).
   - The Ollama server log showed the request landing on `127.0.0.1:11434` and completing in **5m20s** (`POST "/api/chat" 200`) — confirming inference happened locally, on-CPU, not over the network.
3. **No OpenAI dependency remains**: `pip show openai` → not installed; `grep -r "openai" *.py` across this project's own code → zero matches (only Streamlit's own internals reference the word, unrelated to this app).

## 7. How to reproduce / extend

See [`RUN_AND_TEST.md`](RUN_AND_TEST.md) for setup steps and [`README.md`](README.md) for
architecture notes. To point the scraper at a different site or add more PDFs, re-run
steps 4–5 with a new `--output-dir` / `--scrape-dir`, then click **Load local knowledge
base** again in the app (it merges every document under `data/` automatically).
