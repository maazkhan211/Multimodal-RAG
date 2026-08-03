# Multimodal RAG (fully local)

A Streamlit chatbot that treats PDF prose, tables, and figures — plus scraped website
content — as separate retrievable evidence. Everything runs locally through
[Ollama](https://ollama.com): no cloud API keys, no data leaves the machine.

## What it demonstrates

- Text is chunked independently.
- Tables are extracted to structured Markdown and retained verbatim for exact lookup.
- Embedded figures are saved as image files and captioned locally (`moondream`) for
  semantic retrieval; the original image is still shown in the UI as evidence.
- A standalone scraper (`scraper.py`) crawls a website, extracts page text/metadata,
  and downloads any linked PDFs into inspectable CSV/JSON files.
- `ingest.py` turns a scraped site into the same `data/<id>/index.json` format used by
  manually uploaded PDFs, so both become one merged local knowledge base.
- Each retrieved item retains its source (page number or URL) so the UI can cite it.

## Local models (via Ollama)

| Purpose | Model | Env var |
| --- | --- | --- |
| Answer generation | `llama3.1` | `OLLAMA_CHAT_MODEL` |
| Embeddings | `nomic-embed-text` | `OLLAMA_EMBED_MODEL` |
| Image captioning | `moondream` | `OLLAMA_VISION_MODEL` |

`llama3.1` has no vision input, so the final answer step reasons over each image's
stored `moondream` caption rather than the raw image bytes; the UI still displays the
original figure alongside the answer.

## Setup

1. Install and start [Ollama](https://ollama.com), then pull the models above:
   ```
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ollama pull moondream
   ```
2. Create and activate a virtual environment, then `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` if you need non-default Ollama host/model settings.
4. Run: `streamlit run app.py`

## Building a local knowledge base from a website

```
python scraper.py https://example.com/ --output-dir scraped_data --max-pages 150
python ingest.py --scrape-dir scraped_data/example.com
```

`scraper.py` writes `pages.csv`, `pdfs.csv`, and `manifest.json` under
`scraped_data/<domain>/` so you can inspect what was found before ingesting. It
respects `robots.txt`, rate-limits requests, and only downloads files whose
`Content-Type` confirms they're actually PDFs.

Then in the Streamlit sidebar, click **Load local knowledge base** to merge everything
under `data/` into the chat session (ad-hoc PDF upload still works alongside it).

## Notes

- CPU-only inference (no CUDA GPU) means answers can take a minute or more with
  `llama3.1`; swap `OLLAMA_CHAT_MODEL` for a smaller model if you want faster replies.
- PDF layout varies considerably. This starter extracts embedded raster figures and
  PDF tables; vector-only charts may only show up in the page text.
- A JavaScript-rendered (SPA) site won't yield useful page text from `scraper.py`,
  since it only fetches raw HTML — check `pages.csv`'s `text_chars` column after a
  crawl to confirm real content was captured.
