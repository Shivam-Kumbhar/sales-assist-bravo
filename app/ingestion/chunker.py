"""Page-bound, section-aware chunking with atomic financial table preservation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.ingestion.extractor import ExtractedPage


@dataclass(frozen=True, slots=True)
class PassageChunk:
    """Single passage ready for embedding and DB upsert."""

    passage_index: int
    pdf_page: int
    printed_page_label: str | None
    section: str | None
    content: str
    checksum: str


def text_checksum(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _split_oversized_piece(piece: str, max_chars: int) -> list[str]:
    """Recursively split a single oversized block on sentence or word boundaries."""
    text = piece.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    for sep in ("\n", ". ", "; ", ", ", " "):
        if sep not in text:
            continue
        parts = text.split(sep)
        chunks: list[str] = []
        current = ""
        for part in parts:
            piece_part = part.strip()
            if not piece_part:
                continue
            candidate = f"{current}{sep}{piece_part}".strip() if current else piece_part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(piece_part) > max_chars:
                    chunks.extend(_split_oversized_piece(piece_part, max_chars))
                    current = ""
                else:
                    current = piece_part
        if current:
            chunks.append(current)
        if chunks:
            return chunks

    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _split_narrative(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split narrative text into bounded chunks with same-page/same-section overlap."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            units.append(paragraph)
        else:
            units.extend(_split_oversized_piece(paragraph, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if overlap_chars > 0 and chunks:
                tail = chunks[-1][-overlap_chars:].lstrip()
                if " " in tail:
                    tail = tail.split(" ", 1)[1]
                overlap_candidate = f"{tail}\n\n{unit}".strip() if tail else unit
                current = overlap_candidate if len(overlap_candidate) <= max_chars else unit
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def _split_oversized_table(table_text: str, max_table_chars: int) -> list[str]:
    """Keep tables atomic unless they exceed max_table_chars; if split, repeat headers."""
    text = table_text.strip()
    if len(text) <= max_table_chars:
        return [text] if text else []

    lines = text.splitlines()
    table_start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("|")), -1)
    if table_start < 0 or table_start + 2 >= len(lines):
        return _split_narrative(text, max_table_chars, overlap_chars=0)

    prefix = lines[: table_start + 2]
    body_rows = lines[table_start + 2 :]
    prefix_text = "\n".join(prefix)
    parts: list[str] = []
    current_rows: list[str] = []

    for row in body_rows:
        candidate = "\n".join([prefix_text, *current_rows, row])
        if len(candidate) <= max_table_chars or not current_rows:
            current_rows.append(row)
        else:
            parts.append("\n".join([prefix_text, *current_rows]))
            current_rows = [row]
    if current_rows:
        parts.append("\n".join([prefix_text, *current_rows]))
    return parts


def _pop_table_caption(narrative_buf: list[str]) -> str | None:
    """If the last narrative line introduces a table (ends with ':'), attach it to the table."""
    if not narrative_buf:
        return None
    last_block = narrative_buf[-1].strip()
    lines = last_block.splitlines()
    if lines and lines[-1].strip().endswith(":") and len(lines[-1].strip()) <= 220:
        caption = lines.pop().strip()
        if lines:
            narrative_buf[-1] = "\n".join(lines).strip()
        else:
            narrative_buf.pop()
        return caption
    return None


def _chunk_single_page(
    page: ExtractedPage,
    start_index: int,
    *,
    max_chars: int,
    overlap_chars: int,
    max_table_chars: int,
) -> list[PassageChunk]:
    chunks: list[PassageChunk] = []
    narrative_buf: list[str] = []
    current_section: str | None = page.section

    def emit_text(text: str, section: str | None) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        chunks.append(
            PassageChunk(
                passage_index=start_index + len(chunks),
                pdf_page=page.pdf_page,
                printed_page_label=page.printed_page_label,
                section=section,
                content=cleaned,
                checksum=text_checksum(cleaned),
            )
        )

    def flush_narrative(section: str | None) -> None:
        combined = "\n\n".join(part for part in narrative_buf if part.strip()).strip()
        narrative_buf.clear()
        if not combined:
            return
        for part in _split_narrative(combined, max_chars=max_chars, overlap_chars=overlap_chars):
            emit_text(part, section)

    for block in page.blocks:
        block_section = block.section or current_section
        if block.kind in {"heading", "narrative"}:
            if block_section != current_section and narrative_buf:
                flush_narrative(current_section)
            current_section = block_section
            narrative_buf.append(block.text)
        elif block.kind == "table":
            caption = _pop_table_caption(narrative_buf)
            flush_narrative(current_section)
            current_section = block_section
            table_content = f"{caption}\n\n{block.text}" if caption else block.text
            for table_part in _split_oversized_table(table_content, max_table_chars):
                emit_text(table_part, current_section)

    flush_narrative(current_section)
    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    *,
    max_chars: int = 1600,
    overlap_chars: int = 200,
    max_table_chars: int = 5000,
) -> list[PassageChunk]:
    """Chunk extracted pages into page-bound, section-aware passages."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")

    chunks: list[PassageChunk] = []
    for page in pages:
        chunks.extend(
            _chunk_single_page(
                page,
                len(chunks),
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                max_table_chars=max_table_chars,
            )
        )
    return chunks
