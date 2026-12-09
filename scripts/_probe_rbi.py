"""Temporary probe: list PDF links from an RBI HTML page."""

from __future__ import annotations

import re
import sys
import urllib.request

url = sys.argv[1]
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
print("len", len(html))
hrefs = re.findall(r'href=["\']([^"\']+)["\']', html, flags=re.I)
pdfs = [h for h in hrefs if ".pdf" in h.lower()]
print("hrefs", len(hrefs), "pdfs", len(pdfs))
for h in pdfs[:30]:
    print("PDF", h[:250])
print("--- anchors ---")
for href, inner in re.findall(
    r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, flags=re.I | re.S
)[:25]:
    text = re.sub(r"<[^>]+>", "", inner)
    text = re.sub(r"\s+", " ", text).strip()[:100]
    print(href[:140], "|", text)
