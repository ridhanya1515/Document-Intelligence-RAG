"""Ingest a local PDF or TXT file into ChromaDB and SQLite for immediate QA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docintel.config import RAW_DIR, get_settings  # noqa: E402
from docintel.runtime import build_services  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a document into ChromaDB + SQLite.")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=RAW_DIR / "rbi_kyc_master_direction_2016.pdf",
        help="Path to PDF or TXT file",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    services = build_services(get_settings())
    result = services.ingestion_pipeline.ingest_file(
        args.path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        persist_raw=False,
    )
    print(f"document_id:   {result.metadata.document_id}")
    print(f"file_name:     {result.metadata.file_name}")
    print(f"pages:         {result.metadata.page_count}")
    print(f"chunks:        {result.metadata.chunk_count}")
    print(f"duplicate:     {result.duplicate}")
    print(f"vector_count:  {services.vector_store.count()}")


if __name__ == "__main__":
    main()
