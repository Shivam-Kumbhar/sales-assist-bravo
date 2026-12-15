"""CLI entry point for repeatable filing ingestion: `python -m app.ingestion`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.ingestion.extractor import DEFAULT_MARKDOWNS_DIR
from app.ingestion.inventory import DEFAULT_RAW_FILES_DIR
from app.ingestion.pipeline import DEFAULT_INDEX_VERSION, run_ingestion


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.ingestion",
        description="Extract, chunk, embed, and publish SEC pilot filings to PostgreSQL.",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_FILES_DIR)
    parser.add_argument("--markdowns-dir", type=Path, default=DEFAULT_MARKDOWNS_DIR)
    parser.add_argument(
        "--all-forms",
        action="store_true",
        help="Include non-10-K/10-Q files (8-Ks, earnings, annual reports).",
    )
    parser.add_argument("--year", type=int, action="append", dest="years")
    parser.add_argument("--file", action="append", dest="files", help="Filter by filename or relative path.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--index-version", default=DEFAULT_INDEX_VERSION)
    parser.add_argument("--force", action="store_true", help="Re-embed and re-upsert published filings.")
    parser.add_argument("--extract-only", action="store_true", help="Write markdowns and skip embeddings/DB.")
    parser.add_argument("--dry-run", action="store_true", help="Extract and chunk without writing files or DB.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    results = asyncio.run(
        run_ingestion(
            raw_root=args.raw_dir,
            markdowns_dir=args.markdowns_dir,
            eligible_only=not args.all_forms,
            years=set(args.years) if args.years else None,
            files=set(args.files) if args.files else None,
            limit=args.limit,
            batch_size=args.batch_size,
            index_version=args.index_version,
            force=args.force,
            extract_only=args.extract_only,
            dry_run=args.dry_run,
        )
    )
    for res in results:
        if res.status == "failed":
            print(f"[FAILED] {res.file_path}: {res.error}", file=sys.stderr)
        else:
            print(
                f"[{res.status.upper()}] {res.file_path} "
                f"(pages={res.pages}, chunks={res.chunks}, embedded={res.embedded_chunks})"
            )
    failed = sum(1 for r in results if r.status == "failed")
    print(f"Processed {len(results)} filing(s); {failed} failed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
