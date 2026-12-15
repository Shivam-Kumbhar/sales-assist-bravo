"""Corpus discovery and normalized metadata extraction for SEC pilot filings."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from docling_parse.pdf_parser import DoclingPdfParser

DEFAULT_RAW_FILES_DIR = Path("backend/database/raw-files")
ELIGIBLE_FORMS = frozenset({"10-K", "10-Q"})

COMPANY_ALIASES: dict[str, tuple[str, str]] = {
    "ACTIVISIONBLIZZARD": ("Activision Blizzard", "ATVI"),
    "ACTIVSIONBLIZZARD": ("Activision Blizzard", "ATVI"),
    "ADOBE": ("Adobe", "ADBE"),
    "AMD": ("AMD", "AMD"),
    "APPLE": ("Apple", "AAPL"),
    "BOEING": ("Boeing", "BA"),
    "COCACOLA": ("Coca-Cola", "KO"),
    "COSTCO": ("Costco", "COST"),
    "EBAY": ("eBay", "EBAY"),
    "INTEL": ("Intel", "INTC"),
    "MICROSOFT": ("Microsoft", "MSFT"),
    "NETFLIX": ("Netflix", "NFLX"),
    "ORACLE": ("Oracle", "ORCL"),
    "VERIZON": ("Verizon", "VZ"),
    "WALMART": ("Walmart", "WMT"),
}

_FILENAME_RE = re.compile(
    r"^(?P<prefix>[A-Z]+)_(?P<year>\d{4})(?:(?P<quarter>Q[1-4]))?_(?P<kind>[A-Za-z0-9-]+)(?:_dated-(?P<dated>\d{4}-\d{2}-\d{2}))?$"
)
_PERIOD_ENDED_RE = re.compile(
    r"(?:for\s+the\s+(?:fiscal\s+year|quarterly\s+period|annual\s+period)\s+ended|ended)\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class FilingMetadata:
    """Normalized metadata for a single source PDF."""

    source_path: Path
    file_path: str
    company: str
    ticker: str
    form_type: str
    fiscal_year: int
    fiscal_period: str
    document_date: date
    sha256: str
    is_eligible: bool


def compute_sha256(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_form(kind: str) -> str:
    upper = kind.upper()
    if upper == "10K":
        return "10-K"
    if upper == "10Q":
        return "10-Q"
    if upper == "8K":
        return "8-K"
    if upper == "ANNUALREPORT":
        return "ANNUAL_REPORT"
    return upper


def _extract_cover_date(path: Path, parser: DoclingPdfParser | None = None) -> date | None:
    own_parser = parser is None
    pdf_parser = parser or DoclingPdfParser()
    doc = pdf_parser.load(path)
    try:
        for page_no in range(1, min(3, doc.number_of_pages() + 1)):
            page = doc.get_page(page_no)
            text = " ".join(cell.text for cell in page.textline_cells)
            if match := _PERIOD_ENDED_RE.search(text):
                raw_date = " ".join(match.group(1).split())
                for fmt in ("%B %d, %Y", "%b %d, %Y"):
                    try:
                        return datetime.strptime(raw_date, fmt).date()
                    except ValueError:
                        continue
    finally:
        doc.unload()
        if own_parser:
            del pdf_parser
    return None


def parse_filing_metadata(
    path: Path,
    raw_root: Path = DEFAULT_RAW_FILES_DIR,
    parser: DoclingPdfParser | None = None,
) -> FilingMetadata:
    """Derive canonical metadata from a raw PDF path and its cover page."""
    match = _FILENAME_RE.match(path.stem)
    if match is None:
        raise ValueError(f"Unrecognized filing filename format: {path.name}")

    prefix = match.group("prefix")
    if prefix not in COMPANY_ALIASES:
        raise ValueError(f"Unknown company prefix {prefix!r} in {path.name}")
    company, ticker = COMPANY_ALIASES[prefix]

    fiscal_year = int(match.group("year"))
    fiscal_period = match.group("quarter") or "FY"
    form_type = _normalize_form(match.group("kind"))
    is_eligible = form_type in ELIGIBLE_FORMS

    doc_date: date | None = None
    if dated := match.group("dated"):
        doc_date = date.fromisoformat(dated)
    elif is_eligible:
        doc_date = _extract_cover_date(path, parser=parser)

    if doc_date is None:
        doc_date = date(fiscal_year, 12, 31)

    rel_path = path.relative_to(raw_root).as_posix()
    return FilingMetadata(
        source_path=path,
        file_path=rel_path,
        company=company,
        ticker=ticker,
        form_type=form_type,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        document_date=doc_date,
        sha256=compute_sha256(path),
        is_eligible=is_eligible,
    )


def discover_filings(
    raw_root: Path = DEFAULT_RAW_FILES_DIR,
    *,
    eligible_only: bool = True,
    years: set[int] | None = None,
    files: set[str] | None = None,
) -> list[FilingMetadata]:
    """Walk raw-files year folders and return sorted filing metadata."""
    parser = DoclingPdfParser()
    discovered: list[FilingMetadata] = []
    for pdf_path in sorted(raw_root.rglob("*.pdf")):
        if files and pdf_path.name not in files and pdf_path.relative_to(raw_root).as_posix() not in files:
            continue
        meta = parse_filing_metadata(pdf_path, raw_root=raw_root, parser=parser)
        if eligible_only and not meta.is_eligible:
            continue
        if years and meta.fiscal_year not in years:
            continue
        discovered.append(meta)
    return discovered
