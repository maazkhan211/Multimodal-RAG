# Run and Test the Local Multimodal RAG App

## What you need

- Python 3.10 or newer
- [Ollama](https://ollama.com) installed and running locally (no API keys needed)

## 1. Open a terminal in the project folder

```powershell
cd "C:\Users\Maaz\Desktop\Multi model RAG"
```

## 2. Create and activate a virtual environment (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell prevents activation, run this once for the current terminal and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## 4. Pull the local models

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
ollama pull moondream
```

`.env` (copy from `.env.example`) only needs to change if you want a non-default
Ollama host or different model names:

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.1
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_VISION_MODEL=moondream
```

## 5. (Optional) Build a knowledge base from a website

```powershell
python scraper.py https://example.com/ --output-dir scraped_data --max-pages 150
python ingest.py --scrape-dir scraped_data/example.com
```

Inspect `scraped_data/example.com/pages.csv` and `pdfs.csv` before ingesting if you
want to sanity-check what was crawled.

## 6. Start the app

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`. Open it in a browser.

## 7. Test the app in the browser

1. Click **Load local knowledge base** (if you ran step 5), and/or upload a PDF and
   click **Extract and index**.
2. Confirm the sidebar shows counts per modality (`text`, `table`, `image`, `webpage`).
3. Ask a question in the chat box. On CPU-only hardware this can take a minute or more
   — that's expected with `llama3.1`.
4. Under **Retrieved evidence**, confirm the app shows the relevant source content —
   PDF sources show a page number, webpage sources show the source URL — and, for
   figure results, the original image.
5. Check that factual statements in the answer include citations such as `[Source 1]`.

## Run automated offline tests

These tests mock the local model layer and don't call Ollama or the network:

```powershell
python -m unittest discover -s tests -v
```

Expected result: `Ran 19 tests` / `OK`.

## Common issues

| Problem | What to do |
| --- | --- |
| `Can't reach the local Ollama server` | Start Ollama (`ollama serve`, or launch the Ollama app), then retry. |
| `These Ollama models aren't pulled yet` | Run the `ollama pull` commands from step 4 for the models listed. |
| Answers take a very long time | Expected on CPU-only hardware; try a smaller `OLLAMA_CHAT_MODEL` (e.g. `llama3.2:3b`) if you want faster replies. |
| No `image` items indexed | The PDF may contain vector-only figures rather than embedded raster images. |
| Scraped pages have very little text | The site may be a JavaScript-rendered SPA; plain HTML fetching won't see client-rendered content. |
| `streamlit` is not recognized | Use `python -m streamlit run app.py` while the virtual environment is active. |

## Stop the app

In the terminal where Streamlit is running, press `Ctrl+C`.
