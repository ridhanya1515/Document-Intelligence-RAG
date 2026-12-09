"""Extract one PDF or TXT file and write a JSONL page file.

Usage (from the repository root, with the venv active):

    python scripts/extract_one.py data/raw/rbi_kyc_master_direction_2016.pdf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python scripts/extract_one.py` without an editable install.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docintel.config import PROCESSED_DIR  # noqa: E402
from docintel.ingest.extract import extract_document  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pages from one document.")
    parser.add_argument("path", type=Path, help="Path to a .pdf or .txt file")
    args = parser.parse_args()

    pages = extract_document(args.path)
    if not pages:
        raise SystemExit(f"No text extracted from {args.path}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / f"{args.path.stem}.pages.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(
                json.dumps(
                    {
                        "file_name": page.file_name,
                        "page_number": page.page_number,
                        "char_count": page.char_count,
                        "text": page.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    total_chars = sum(page.char_count for page in pages)
    preview = pages[0].text[:400].replace("\n", " ")
    print(f"file:        {pages[0].file_name}")
    print(f"pages:       {len(pages)} with text")
    print(f"characters:  {total_chars}")
    print(f"wrote:       {out_path}")
    print(f"page 1:      {preview}")


if __name__ == "__main__":
    main()
