"""Page-by-page PDF extraction using docling-parse with Markdown table preservation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docling_parse.pdf_parser import DoclingPdfParser

DEFAULT_MARKDOWNS_DIR = Path("backend/database/markdowns")

logger = logging.getLogger(__name__)

_FOOTER_PAGE_RE = re.compile(r"\|\s*([ivxlcdm]+|\d+|[A-Z]-\d+)\s*$", re.IGNORECASE)
_STANDALONE_PAGE_RE = re.compile(r"^(?:page\s+)?([ivxlcdm]+|\d+|[A-Z]-\d+)$", re.IGNORECASE)
_ITEM_HEADING_RE = re.compile(r"^(?:PART\s+[IVX]+|ITEM\s+\d+[A-Z]?\.?|Note\s+\d+)\b", re.IGNORECASE)
_YEAR_OR_UNIT_RE = re.compile(
    r"(?:\b20\d{2}\b|\bdollars\s+in\b|\bin\s+millions\b|\bin\s+thousands\b|\bchange\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PageBlock:
    """Logical narrative, heading, or table block on a physical PDF page."""

    kind: str  # "heading" | "narrative" | "table"
    text: str
    section: str | None


@dataclass(frozen=True, slots=True)
class ExtractedPage:
    """Extracted representation of a single 1-based physical PDF page."""

    pdf_page: int
    printed_page_label: str | None
    section: str | None
    blocks: tuple[PageBlock, ...]

    @property
    def markdown(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text.strip())


@dataclass(frozen=True, slots=True)
class _CellSpan:
    x0: float
    x2: float
    y0: float
    y2: float
    text: str
    font_name: str
    font_size: float


def _merge_words_into_columns(words: list[Any], col_gap: float = 12.0) -> list[_CellSpan]:
    """Merge adjacent word cells on the same visual line unless separated by a column gap."""
    ordered = sorted(words, key=lambda cell: cell.rect.r_x0)
    spans: list[_CellSpan] = []
    for word in ordered:
        text = word.text.strip()
        if not text:
            continue
        x0, x2 = float(word.rect.r_x0), float(word.rect.r_x2)
        y0, y2 = float(word.rect.r_y0), float(word.rect.r_y2)
        font_name = str(getattr(word, "font_name", ""))
        font_size = round(y2 - y0, 1)

        starts_currency_col = (
            text in {"$", "€", "£"}
            and bool(spans)
            and spans[-1].text[-1] in "%0123456789)"
        )
        max_gap = 32.0 if spans and spans[-1].text in {"$", "€", "£"} else col_gap
        if spans and not starts_currency_col and (x0 - spans[-1].x2) < max_gap:
            prev = spans[-1]
            spans[-1] = _CellSpan(
                x0=prev.x0,
                x2=max(prev.x2, x2),
                y0=min(prev.y0, y0),
                y2=max(prev.y2, y2),
                text=f"{prev.text} {text}",
                font_name=prev.font_name,
                font_size=max(prev.font_size, font_size),
            )
        else:
            spans.append(_CellSpan(x0, x2, y0, y2, text, font_name, font_size))
    return spans


def _group_rows(word_cells: list[Any], y_tol: float = 3.0) -> list[list[_CellSpan]]:
    """Group word cells into top-to-bottom visual rows, keeping superscripts on their line."""
    if not word_cells:
        return []
    ordered = sorted(
        word_cells,
        key=lambda c: (-((float(c.rect.r_y0) + float(c.rect.r_y2)) / 2.0), float(c.rect.r_x0)),
    )
    raw_rows: list[list[Any]] = []
    row_y0: float = 0.0
    row_y2: float = 0.0
    for cell in ordered:
        if not cell.text.strip():
            continue
        cy0, cy2 = float(cell.rect.r_y0), float(cell.rect.r_y2)
        cy_mid = (cy0 + cy2) / 2.0
        if not raw_rows:
            raw_rows.append([cell])
            row_y0, row_y2 = cy0, cy2
            continue
        overlaps = cy_mid >= (row_y0 - y_tol) and cy_mid <= (row_y2 + y_tol)
        if overlaps:
            raw_rows[-1].append(cell)
            row_y0 = min(row_y0, cy0)
            row_y2 = max(row_y2, cy2)
        else:
            raw_rows.append([cell])
            row_y0, row_y2 = cy0, cy2
    return [_merge_words_into_columns(row) for row in raw_rows if row]


def _extract_printed_page_label(
    rows: list[list[_CellSpan]], page_height: float
) -> tuple[str | None, set[int]]:
    """Identify running header/footer page numbers and return label + row indices to strip."""
    if not rows:
        return None, set()
    strip_indices: set[int] = set()
    label: str | None = None

    for idx in (0, len(rows) - 1):
        row = rows[idx]
        line = " ".join(span.text for span in row).strip()
        avg_y = sum(span.y0 for span in row) / len(row)
        is_margin = avg_y < page_height * 0.14 or avg_y > page_height * 0.90

        if idx == 0 and line.lower() == "table of contents":
            strip_indices.add(idx)
            continue

        if (
            is_margin
            and len(line) <= 80
            and (
                (match := _FOOTER_PAGE_RE.search(line))
                or (match := _STANDALONE_PAGE_RE.match(line))
            )
        ):
            label = match.group(1)
            strip_indices.add(idx)
    return label, strip_indices


def _is_heading_row(row: list[_CellSpan]) -> bool:
    if len(row) != 1:
        return False
    span = row[0]
    text = span.text.strip()
    if len(text) > 140 or text.endswith((".", ",", ";")) and not _ITEM_HEADING_RE.match(text):
        return False
    if _ITEM_HEADING_RE.match(text):
        return True
    font_lower = span.font_name.lower()
    is_bold = "bold" in font_lower or "black" in font_lower or "heavy" in font_lower
    is_italic_short = "obl" in font_lower or "ital" in font_lower
    if is_bold and len(text.split()) <= 16:
        return True
    if is_italic_short and len(text.split()) <= 6 and not any(ch.isdigit() for ch in text):
        return True
    return text.isupper() and 3 <= len(text) <= 90


def _is_table_row(row: list[_CellSpan]) -> bool:
    if len(row) < 2:
        return False
    joined = " ".join(span.text for span in row)
    has_numeric = any(ch.isdigit() for ch in joined)
    return has_numeric or _YEAR_OR_UNIT_RE.search(joined) is not None


def _render_markdown_table(table_rows: list[list[_CellSpan]]) -> str:
    """Align multi-column spans by horizontal bounding-box overlap and format as Markdown."""
    col_bounds: list[tuple[float, float]] = []
    for row in sorted(table_rows, key=len, reverse=True):
        for span in row:
            matched = False
            for idx, (bx0, bx2) in enumerate(col_bounds):
                if min(bx2, span.x2) - max(bx0, span.x0) >= -2.0:
                    col_bounds[idx] = (min(bx0, span.x0), max(bx2, span.x2))
                    matched = True
                    break
            if not matched:
                col_bounds.append((span.x0, span.x2))
    col_bounds.sort(key=lambda b: b[0])
    if len(col_bounds) <= 1:
        return "\n".join(" ".join(s.text for s in row) for row in table_rows)

    grid: list[list[str]] = []
    for row in table_rows:
        cells = [""] * len(col_bounds)
        for span in row:
            center = (span.x0 + span.x2) / 2.0
            best_idx = max(
                range(len(col_bounds)),
                key=lambda i: (
                    min(col_bounds[i][1], span.x2) - max(col_bounds[i][0], span.x0),
                    -abs(((col_bounds[i][0] + col_bounds[i][1]) / 2.0) - center),
                ),
            )
            cleaned = span.text.replace("|", "\\|").strip()
            cells[best_idx] = (
                f"{cells[best_idx]} {cleaned}".strip() if cells[best_idx] else cleaned
            )
        if any(cells):
            grid.append(cells)

    if not grid:
        return ""
    header = grid[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row_cells in grid[1:]:
        lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(lines)


def _blocks_from_rows(
    rows: list[list[_CellSpan]], active_section: str | None
) -> tuple[list[PageBlock], str | None]:
    blocks: list[PageBlock] = []
    narrative_lines: list[str] = []
    section = active_section
    idx = 0

    def flush_narrative() -> None:
        if narrative_lines:
            blocks.append(PageBlock(kind="narrative", text="\n".join(narrative_lines), section=section))
            narrative_lines.clear()

    while idx < len(rows):
        row = rows[idx]
        if _is_table_row(row):
            end = idx + 1
            while end < len(rows) and (_is_table_row(rows[end]) or (len(rows[end]) == 1 and rows[end][0].text.strip().endswith(":"))):
                end += 1
            if end - idx >= 2:
                flush_narrative()
                table_md = _render_markdown_table(rows[idx:end])
                if table_md:
                    blocks.append(PageBlock(kind="table", text=table_md, section=section))
                idx = end
                continue

        line = " ".join(span.text for span in row).strip()
        if not line:
            idx += 1
            continue

        if _is_heading_row(row):
            flush_narrative()
            section = line
            blocks.append(PageBlock(kind="heading", text=f"## {line}", section=section))
        else:
            narrative_lines.append(line)
        idx += 1

    flush_narrative()
    return blocks, section


def extract_pdf_pages(
    path: Path,
    *,
    parser: DoclingPdfParser | None = None,
    markdown_output_path: Path | None = None,
) -> list[ExtractedPage]:
    """Extract every physical 1-based PDF page cleanly and optionally write page-bounded Markdown."""
    own_parser = parser is None
    pdf_parser = parser or DoclingPdfParser()
    doc = pdf_parser.load(path)
    pages: list[ExtractedPage] = []
    active_section: str | None = None

    try:
        total_pages = doc.number_of_pages()
        for page_no in range(1, total_pages + 1):
            try:
                page = doc.get_page(page_no)
                page_height = float(page.dimension.rect.r_y2 or 792.0)
                rows = _group_rows(list(page.word_cells))
                printed_label, strip_rows = _extract_printed_page_label(rows, page_height)
                filtered_rows = [row for i, row in enumerate(rows) if i not in strip_rows]
                blocks, active_section = _blocks_from_rows(filtered_rows, active_section)
                pages.append(
                    ExtractedPage(
                        pdf_page=page_no,
                        printed_page_label=printed_label,
                        section=active_section,
                        blocks=tuple(blocks),
                    )
                )
            except Exception as exc:
                logger.error(
                    "Page extraction failed",
                    extra={"extra_data": {"file": str(path), "pdf_page": page_no, "error": str(exc)}},
                )
                raise RuntimeError(f"Extraction failed for {path} at pdf_page={page_no}: {exc}") from exc
    finally:
        doc.unload()
        if own_parser:
            del pdf_parser

    if markdown_output_path is not None:
        write_page_bounded_markdown(pages, markdown_output_path)
    return pages


def write_page_bounded_markdown(pages: list[ExtractedPage], output_path: Path) -> None:
    """Persist extracted pages with explicit 1-based physical PDF page boundary markers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []
    for page in pages:
        marker = (
            f"<!-- pdf_page: {page.pdf_page} | "
            f"printed_page: {page.printed_page_label or ''} | "
            f"section: {page.section or ''} -->"
        )
        body = page.markdown.strip()
        sections.append(f"{marker}\n{body}" if body else marker)
    output_path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
