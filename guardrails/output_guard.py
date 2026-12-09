from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
PHONE_RE = re.compile(r"(?:\+91[-\s]?)?\b[6-9]\d{9}\b")
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _filter_url(match: re.Match[str]) -> str:
    url = match.group(0)
    trailing = ""
    while url and url[-1] in ".,;:!?":
        trailing = url[-1] + trailing
        url = url[:-1]
    domain = urlparse(url).netloc.lower()
    if domain in ALLOWED_DOMAINS:
        return url + trailing
    return "[REMOVED_LINK]" + trailing


def sanitize_output(text: str) -> str:
    """Mask PII (emails, 10-digit mobile numbers, 16-digit card numbers) and strip non-allowlisted URLs."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = CARD_RE.sub("[REDACTED_CARD]", cleaned)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = URL_RE.sub(_filter_url, cleaned)
    return cleaned