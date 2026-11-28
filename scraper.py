"""Same-domain website crawler: extracts page text/metadata and downloads linked PDFs.

Usage:
    python scraper.py https://example.com/ --output-dir scraped_data --max-pages 150
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.robotparser
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_USER_AGENT = "MultimodalRAG-Scraper/0.1 (local research use)"
DEFAULT_MAX_PAGES = 150
DEFAULT_MAX_PDF_BYTES = 50_000_000
DEFAULT_DELAY = 0.75
DEFAULT_TIMEOUT = 15.0


@dataclass
class PageRecord:
    page_id: str
    url: str
    title: str
    meta_description: str
    text: str
    internal_links: list[str]
    pdf_links: list[str]
    status_code: int
    content_type: str
    depth: int
    fetched_at: str


@dataclass
class PdfRecord:
    pdf_id: str
    pdf_url: str
    source_page_url: str
    filename: str
    local_path: str
    size_bytes: int
    content_type: str
    download_status: str
    fetched_at: str
    sha256: str = ""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    return name.strip(" .") or "file"


def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    normalized = parsed._replace(netloc=parsed.netloc.lower(), path=path, fragment="")
    return urlunparse(normalized)


def is_same_domain(url: str, root_netloc: str) -> bool:
    netloc = urlparse(url).netloc.lower()
    root = root_netloc.lower()
    return netloc == root or netloc == f"www.{root}" or f"www.{netloc}" == root


def is_pdf_link(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf")


def make_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "HEAD"])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": user_agent})
    return session


def get_robots_parser(seed_url: str, session: requests.Session, timeout: float) -> urllib.robotparser.RobotFileParser:
    parsed = urlparse(seed_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = session.get(robots_url, timeout=timeout)
        parser.parse(response.text.splitlines() if response.status_code < 400 else [])
    except requests.RequestException:
        # Can't tell whether the site restricts crawling; don't silently block everything,
        # but this is logged so the caller can decide whether to proceed manually.
        print(f"Warning: could not fetch {robots_url}; proceeding without robots rules.")
        parser.parse([])
    return parser


def extract_page(html: str, page_url: str, root_netloc: str) -> tuple[str, str, str, list[str], list[str]]:
    soup = BeautifulSoup(html, "lxml")
    title = clean(soup.title.get_text()) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"})
    meta_description = clean(meta["content"]) if meta and meta.get("content") else ""

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = clean(soup.get_text(" "))

    internal_links: list[str] = []
    pdf_links: list[str] = []
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        absolute = normalize_url(urljoin(page_url, href))
        if absolute in seen or not absolute.startswith(("http://", "https://")):
            continue
        seen.add(absolute)
        if is_pdf_link(absolute):
            pdf_links.append(absolute)
        elif is_same_domain(absolute, root_netloc):
            internal_links.append(absolute)
    return title, meta_description, text, internal_links, pdf_links


def download_pdf(session: requests.Session, pdf_url: str, source_page_url: str, dest_dir: Path, timeout: float, max_bytes: int) -> PdfRecord:
    pdf_id = hashlib.sha256(pdf_url.encode()).hexdigest()[:16]
    filename = sanitize_filename(Path(urlparse(pdf_url).path).name or f"{pdf_id}.pdf")
    dest_path = dest_dir / f"{pdf_id}_{filename}"
    try:
        response = session.get(pdf_url, timeout=timeout, stream=True)
    except requests.RequestException as error:
        return PdfRecord(pdf_id, pdf_url, source_page_url, filename, "", 0, "", f"failed: {error}", now_iso())

    content_type = response.headers.get("Content-Type", "")
    if response.status_code >= 400:
        return PdfRecord(pdf_id, pdf_url, source_page_url, filename, "", 0, content_type, f"http_{response.status_code}", now_iso())
    data = bytearray()
    for chunk in response.iter_content(chunk_size=65536):
        data.extend(chunk)
        if len(data) > max_bytes:
            return PdfRecord(pdf_id, pdf_url, source_page_url, filename, "", len(data), content_type, "too_large", now_iso())
    # Check the bytes, not the URL or headers: error pages are often served at .pdf addresses.
    if b"%PDF-" not in data[:1024]:
        return PdfRecord(pdf_id, pdf_url, source_page_url, filename, "", len(data), content_type, "not_a_pdf", now_iso())
    dest_path.write_bytes(data)
    digest = hashlib.sha256(bytes(data)).hexdigest()
    return PdfRecord(pdf_id, pdf_url, source_page_url, filename, str(dest_path), len(data), content_type, "ok", now_iso(), digest)


def crawl_site(
    seed_url: str,
    output_dir: Path,
    *,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_depth: int | None = None,
    delay: float = DEFAULT_DELAY,
    timeout: float = DEFAULT_TIMEOUT,
    user_agent: str = DEFAULT_USER_AGENT,
    max_pdf_bytes: int = DEFAULT_MAX_PDF_BYTES,
    download_pdfs: bool = True,
) -> tuple[list[PageRecord], list[PdfRecord]]:
    root_netloc = urlparse(seed_url).netloc
    session = make_session(user_agent)
    robots = get_robots_parser(seed_url, session, timeout)
    crawl_delay = robots.crawl_delay(user_agent)
    effective_delay = max(delay, float(crawl_delay)) if crawl_delay else delay

    pages_dir = output_dir / "pages"
    pdfs_dir = output_dir / "pdfs"
    pages_dir.mkdir(parents=True, exist_ok=True)
    pdfs_dir.mkdir(parents=True, exist_ok=True)

    queue: deque[tuple[str, int]] = deque([(normalize_url(seed_url), 0)])
    visited: set[str] = set()
    seen_pdfs: set[str] = set()
    pages: list[PageRecord] = []
    pdfs: list[PdfRecord] = []

    while queue and len(pages) < max_pages:
        url, depth = queue.popleft()
        if url in visited or (max_depth is not None and depth > max_depth):
            continue
        visited.add(url)
        if not robots.can_fetch(user_agent, url):
            continue

        try:
            response = session.get(url, timeout=timeout)
        except requests.RequestException as error:
            print(f"Skipping {url}: {error}")
            continue
        time.sleep(effective_delay)

        content_type = response.headers.get("Content-Type", "")
        if response.status_code >= 400 or "text/html" not in content_type.lower():
            continue

        page_id = hashlib.sha256(url.encode()).hexdigest()[:16]
        title, meta_description, text, internal_links, pdf_links = extract_page(response.text, url, root_netloc)
        (pages_dir / f"{page_id}.txt").write_text(text, encoding="utf-8")

        pages.append(PageRecord(
            page_id=page_id, url=url, title=title, meta_description=meta_description, text=text,
            internal_links=internal_links, pdf_links=pdf_links, status_code=response.status_code,
            content_type=content_type, depth=depth, fetched_at=now_iso(),
        ))
        print(f"[{len(pages)}/{max_pages}] {url} ({len(text)} chars, {len(pdf_links)} pdf link(s))")

        for link in internal_links:
            if link not in visited:
                queue.append((link, depth + 1))

        for pdf_url in pdf_links:
            if pdf_url in seen_pdfs:
                continue
            seen_pdfs.add(pdf_url)
            filename = sanitize_filename(Path(urlparse(pdf_url).path).name or "file.pdf")
            pdf_id = hashlib.sha256(pdf_url.encode()).hexdigest()[:16]
            if not download_pdfs:
                pdfs.append(PdfRecord(pdf_id, pdf_url, url, filename, "", 0, "", "not_downloaded", now_iso()))
                continue
            if not robots.can_fetch(user_agent, pdf_url):
                pdfs.append(PdfRecord(pdf_id, pdf_url, url, filename, "", 0, "", "skipped_robots", now_iso()))
                continue
            record = download_pdf(session, pdf_url, url, pdfs_dir, timeout, max_pdf_bytes)
            pdfs.append(record)
            print(f"  PDF: {pdf_url} -> {record.download_status}")
            time.sleep(effective_delay)

    return pages, pdfs


def write_outputs(pages: list[PageRecord], pdfs: list[PdfRecord], output_dir: Path, seed_url: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "pages.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["page_id", "url", "title", "meta_description", "status_code", "content_type", "text_chars", "num_internal_links", "num_pdf_links", "depth", "fetched_at", "text_file"])
        for page in pages:
            writer.writerow([page.page_id, page.url, page.title, page.meta_description, page.status_code, page.content_type, len(page.text), len(page.internal_links), len(page.pdf_links), page.depth, page.fetched_at, f"pages/{page.page_id}.txt"])

    with open(output_dir / "pdfs.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdf_id", "pdf_url", "source_page_url", "filename", "local_path", "size_bytes", "content_type", "download_status", "fetched_at"])
        for pdf in pdfs:
            writer.writerow([pdf.pdf_id, pdf.pdf_url, pdf.source_page_url, pdf.filename, pdf.local_path, pdf.size_bytes, pdf.content_type, pdf.download_status, pdf.fetched_at])

    manifest = {
        "seed_url": seed_url,
        "domain": urlparse(seed_url).netloc,
        "crawled_at": now_iso(),
        "pages": [asdict(page) for page in pages],
        "pdfs": [asdict(pdf) for pdf in pdfs],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl a single website and extract text + PDFs.")
    parser.add_argument("seed_url")
    parser.add_argument("--output-dir", default="scraped_data")
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--max-pdf-bytes", type=int, default=DEFAULT_MAX_PDF_BYTES)
    parser.add_argument("--no-download-pdfs", action="store_true", help="Discover PDF links but don't download them (dry run).")
    args = parser.parse_args()

    domain = urlparse(args.seed_url).netloc
    output_dir = Path(args.output_dir) / domain

    pages, pdfs = crawl_site(
        args.seed_url, output_dir, max_pages=args.max_pages, max_depth=args.max_depth, delay=args.delay,
        timeout=args.timeout, user_agent=args.user_agent, max_pdf_bytes=args.max_pdf_bytes,
        download_pdfs=not args.no_download_pdfs,
    )
    write_outputs(pages, pdfs, output_dir, args.seed_url)

    downloaded = sum(1 for pdf in pdfs if pdf.download_status == "ok")
    print(f"\nCrawled {len(pages)} pages, found {len(pdfs)} PDF link(s) ({downloaded} downloaded).")
    print(f"Output written to {output_dir}")


if __name__ == "__main__":
    main()
