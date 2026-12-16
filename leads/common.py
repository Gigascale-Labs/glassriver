"""Helpers shared by the scrapers, the drafter and the checks. Never execute fetched content.

Copied from model-organism-zoo (scripts/collect.py, audit.py, evidence_check.py) when the catalogs moved here.
"""
import html
import re
import urllib.request
from urllib.parse import urlsplit

# The only hosts the fetch tool and the evidence check read.
HOSTS = {"export.arxiv.org", "huggingface.co", "api.github.com", "alignment.anthropic.com",
         "www.lesswrong.com", "www.anthropic.com", "openai.com", "github.com", "arxiv.org",
         "aclanthology.org", "proceedings.neurips.cc", "proceedings.mlr.press",
         # GR 105: the hosts of developer model cards and system cards. Read only. Most of them are PDF files.
         "cdn.openai.com", "assets.anthropic.com", "www-cdn.anthropic.com", "assets.claude.com", "deepmind.google", "ai.google.dev",
         "modelcards.withgoogle.com", "storage.googleapis.com"}
# A shared bucket host: only these paths. Google keeps its model cards under them.
PATH_PREFIXES = {"storage.googleapis.com": ("/model-cards/", "/deepmind-media/model-cards/")}
PDF_LIMIT = 30_000_000
PDF_PAGES = 250


def allowed(url):
    """True for an https URL on an approved host (and, for a shared bucket host, an approved path)."""
    parts = urlsplit(url)
    prefixes = PATH_PREFIXES.get(parts.netloc)
    return (parts.scheme == "https" and parts.netloc in HOSTS
            and not (prefixes and not parts.path.lower().startswith(prefixes)))


class Direct(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another approved URL, so a page cannot send the reader to a host outside HOSTS.
    A developer CDN moves a card between hosts (www-cdn.anthropic.com to assets.claude.com)."""
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def canonical(url):
    """One form for each URL: arXiv abstract pages, GitHub repositories without .git, no trailing slash."""
    match = re.fullmatch(r'https?://(?:www\.)?(?:arxiv.org/(?:pdf|abs)|huggingface.co/papers)/(\d{4}\.\d+)(?:v\d+)?(?:\.pdf)?', url.rstrip("/"))
    if match:
        return "https://arxiv.org/abs/" + match[1]
    if url.startswith("https://github.com/"):
        return url.rstrip("/").removesuffix(".git")
    return url.rstrip("/")


def pdf_text(body, pages=PDF_PAGES):
    """The text of the first pages of a PDF file, or ValueError. Needs pymupdf (a glassriver dependency). Reads only: no link is followed."""
    try:
        import pymupdf
    except ImportError:
        raise ValueError("no PDF reader installed") from None
    try:
        with pymupdf.open(stream=body, filetype="pdf") as document:
            return "\n".join(page.get_text() for _, page in zip(range(pages), document))
    except Exception as error:  # noqa: BLE001 - a broken file is an unreadable page, whatever pymupdf raises
        raise ValueError(f"unreadable PDF: {type(error).__name__}") from None


def get(url):
    """Read one public page from an approved host, with no redirects. HTML and text: at most 4 MB.
    A PDF file (from any approved host): at most 30 MB, returned as text."""
    if not allowed(url):
        raise ValueError("outside metadata hosts")
    request = urllib.request.Request(url, headers={"User-Agent": "GlassBay-reader/1"})
    with urllib.request.build_opener(Direct).open(request, timeout=30) as response:
        body = response.read(4000001)
        if body[:5] == b"%PDF-":
            body += response.read(PDF_LIMIT + 1 - len(body))
            if len(body) > PDF_LIMIT:
                raise ValueError("response too large")
            return pdf_text(body)
        if len(body) > 4000000:
            raise ValueError("response too large")
        return body.decode()


def visible(body):
    """The visible text of an HTML page, lower case, with scripts and styles removed."""
    body = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', ' ', body, flags=re.S | re.I)
    return " ".join(html.unescape(re.sub("<[^>]*>", " ", body)).split()).casefold()


def words(s):
    """Distinct words of five or more letters, less a few that every page has."""
    return set(re.findall(r"[a-z]{5,}", s.lower())) - set("model models these which their results training".split())
