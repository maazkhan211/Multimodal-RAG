import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import scraper

SAMPLE_HTML = """
<html>
<head>
  <title>  Airloop -   Home  </title>
  <meta name="description" content="  Airloop builds cool stuff.  ">
</head>
<body>
  <script>console.log('ignore me')</script>
  <p>Welcome to Airloop. We build things.</p>
  <a href="/about">About</a>
  <a href="https://airloop.ai/pricing/">Pricing</a>
  <a href="https://www.airloop.ai/careers">Careers (www)</a>
  <a href="https://other.com/page">External</a>
  <a href="/whitepaper.PDF">Whitepaper</a>
  <a href="https://cdn.example.com/deck.pdf">Deck on a CDN</a>
  <a href="mailto:hello@airloop.ai">Email us</a>
  <a href="tel:+10000000">Call us</a>
  <a href="#section">Jump link</a>
</body>
</html>
"""


class ParsePageTests(unittest.TestCase):
    def test_extracts_title_description_text_and_links(self):
        title, meta_description, text, internal_links, pdf_links = scraper.extract_page(
            SAMPLE_HTML, "https://airloop.ai/", "airloop.ai"
        )
        self.assertEqual(title, "Airloop - Home")
        self.assertEqual(meta_description, "Airloop builds cool stuff.")
        self.assertIn("Welcome to Airloop", text)
        self.assertNotIn("console.log", text)

        self.assertIn("https://airloop.ai/about", internal_links)
        self.assertIn("https://airloop.ai/pricing", internal_links)
        self.assertIn("https://www.airloop.ai/careers", internal_links)
        self.assertNotIn("https://other.com/page", internal_links)

        self.assertIn("https://airloop.ai/whitepaper.PDF", pdf_links)
        self.assertIn("https://cdn.example.com/deck.pdf", pdf_links)
        self.assertFalse(any("mailto" in link or "tel:" in link for link in internal_links + pdf_links))


class UrlHelperTests(unittest.TestCase):
    def test_is_same_domain_handles_www(self):
        self.assertTrue(scraper.is_same_domain("https://www.airloop.ai/x", "airloop.ai"))
        self.assertTrue(scraper.is_same_domain("https://airloop.ai/x", "www.airloop.ai"))
        self.assertFalse(scraper.is_same_domain("https://notairloop.ai/x", "airloop.ai"))

    def test_is_pdf_link_is_case_insensitive_and_ignores_query(self):
        self.assertTrue(scraper.is_pdf_link("https://a.com/x.pdf"))
        self.assertTrue(scraper.is_pdf_link("https://a.com/X.PDF"))
        self.assertTrue(scraper.is_pdf_link("https://a.com/x.pdf?v=1"))
        self.assertFalse(scraper.is_pdf_link("https://a.com/x.html"))

    def test_normalize_url_strips_fragment_and_trailing_slash(self):
        self.assertEqual(scraper.normalize_url("https://A.com/x/#frag"), "https://a.com/x")
        self.assertEqual(scraper.normalize_url("https://a.com/"), "https://a.com/")

    def test_sanitize_filename_strips_illegal_windows_characters(self):
        self.assertEqual(scraper.sanitize_filename('a<b>c:d"e/f\\g|h?i*j.pdf'), "a_b_c_d_e_f_g_h_i_j.pdf")


class RobotsTests(unittest.TestCase):
    def test_disallowed_path_is_not_fetched(self):
        session = MagicMock()
        session.get.return_value = MagicMock(status_code=200, text="User-agent: *\nDisallow: /private/\n")
        robots = scraper.get_robots_parser("https://airloop.ai/", session, timeout=5.0)
        self.assertFalse(robots.can_fetch(scraper.DEFAULT_USER_AGENT, "https://airloop.ai/private/x"))
        self.assertTrue(robots.can_fetch(scraper.DEFAULT_USER_AGENT, "https://airloop.ai/public/x"))

    def test_robots_fetch_failure_defaults_to_allow(self):
        session = MagicMock()
        session.get.side_effect = scraper.requests.RequestException("boom")
        robots = scraper.get_robots_parser("https://airloop.ai/", session, timeout=5.0)
        self.assertTrue(robots.can_fetch(scraper.DEFAULT_USER_AGENT, "https://airloop.ai/anything"))


class DownloadPdfTests(unittest.TestCase):
    def download(self, body, content_type):
        response = MagicMock(status_code=200, headers={"Content-Type": content_type})
        response.iter_content.return_value = [body]
        session = MagicMock()
        session.get.return_value = response
        with tempfile.TemporaryDirectory() as tmp:
            return scraper.download_pdf(session, "https://airloop.ai/a.pdf", "https://airloop.ai/", Path(tmp), 5.0, 1000)

    def test_html_at_pdf_url_is_rejected(self):
        for content_type in ("text/html", "application/pdf"):
            record = self.download(b"<html>Not found</html>", content_type)
            self.assertEqual(record.download_status, "not_a_pdf")
            self.assertEqual(record.local_path, "")

    def test_real_pdf_is_saved_even_with_generic_content_type(self):
        record = self.download(b"%PDF-1.7 body", "application/octet-stream")
        self.assertEqual(record.download_status, "ok")


class CrawlSiteCapTests(unittest.TestCase):
    def test_crawl_stops_at_max_pages(self):
        def fake_get(url, timeout=None, stream=None):
            index = int(url.rsplit("/", 1)[-1]) if url.rstrip("/").rsplit("/", 1)[-1].isdigit() else 0
            html = f'<html><body><a href="/page/{index + 1}">next</a></body></html>'
            return MagicMock(status_code=200, headers={"Content-Type": "text/html"}, text=html)

        with patch.object(scraper, "make_session") as make_session, \
             patch.object(scraper.time, "sleep"):
            session = MagicMock()
            session.get.side_effect = fake_get
            make_session.return_value = session
            with patch.object(scraper, "get_robots_parser") as get_robots:
                robots = MagicMock()
                robots.can_fetch.return_value = True
                robots.crawl_delay.return_value = None
                get_robots.return_value = robots

                with tempfile.TemporaryDirectory() as tmp:
                    pages, pdfs = scraper.crawl_site(
                        "https://airloop.ai/page/0", Path(tmp), max_pages=5, delay=0, download_pdfs=False
                    )
        self.assertEqual(len(pages), 5)


if __name__ == "__main__":
    unittest.main()
