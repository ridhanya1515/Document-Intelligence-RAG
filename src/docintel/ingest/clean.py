"""Light cleaning that keeps the words a citation must point at.

Regulatory PDFs often break a word across lines with a hyphen, and they
insert extra spaces from the PDF layout. We fix those without deleting
headers: a repeated header can still contain the circular name.
"""

from __future__ import annotations

import re

# Join "regula-\ntion" into "regulation". Digits are excluded so
# "2024-\n25" stays two tokens instead of becoming "202425".
_HYPHEN_BREAK = re.compile(r"([A-Za-z])-\n([A-Za-z])")
_SPACES = re.compile(r"[ \t]+")
_BLANK_RUNS = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Return text with broken layout removed and paragraph breaks kept."""
    if not text:
        return ""

    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HYPHEN_BREAK.sub(r"\1\2", cleaned)
    cleaned = _SPACES.sub(" ", cleaned)
    cleaned = _BLANK_RUNS.sub("\n\n", cleaned)

    lines = [line.strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()
