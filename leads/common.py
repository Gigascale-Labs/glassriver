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
         "aclanthology.org", "proceedings.neurips.cc", "proceedings.mlr.press"}


class Direct(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so a page cannot send the reader to a host outside HOSTS."""
    def redirect_request(self, *args):
        return None


def canonical(url):
    """One form for each URL: arXiv abstract pages, GitHub repositories without .git, no trailing slash."""
    match = re.fullmatch(r'https?://(?:www\.)?(?:arxiv.org/(?:pdf|abs)|huggingface.co/papers)/(\d{4}\.\d+)(?:v\d+)?(?:\.pdf)?', url.rstrip("/"))
    if match:
        return "https://arxiv.org/abs/" + match[1]
    if url.startswith("https://github.com/"):
        return url.rstrip("/").removesuffix(".git")
    return url.rstrip("/")


def get(url):
    """Read one public page from an approved host, at most 4 MB, with no redirects."""
    if urlsplit(url).netloc not in HOSTS or not url.startswith("https://"):
        raise ValueError("outside metadata hosts")
    request = urllib.request.Request(url, headers={"User-Agent": "GlassBay-reader/1"})
    with urllib.request.build_opener(Direct).open(request, timeout=10) as response:
        body = response.read(4000001)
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
