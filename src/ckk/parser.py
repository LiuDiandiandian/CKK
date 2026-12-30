"""Parse source blocks with reproducible text offsets and page anchors."""

import hashlib
import re
from pathlib import Path

from .models import SourceAnchor


def _text_blocks(text: str):
    headings: list[tuple[int, str]] = []
    for match in re.finditer(r"[^\n]+(?:\n(?=[^\n])[^\n]+)*", text):
        cursor = match.start()
        pending_start = cursor
        pending = []
        for line in match.group().splitlines(keepends=True):
            header = re.fullmatch(r"(#{1,6})[ \t]+(.+)", line.rstrip("\r\n"))
            if header:
                if pending:
                    yield pending_start, "".join(pending).rstrip("\r\n"), headings.copy()
                    pending.clear()
                level = len(header[1])
                headings = [(depth, name) for depth, name in headings if depth < level]
                headings.append((level, header[2].strip()))
                pending_start = cursor + len(line)
            else:
                if not pending:
                    pending_start = cursor
                pending.append(line)
            cursor += len(line)
        if pending:
            yield pending_start, "".join(pending), headings.copy()


def _source_pages(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        for number, page in enumerate(PdfReader(path).pages, start=1):
            yield number, page.extract_text(extraction_mode="layout")
    elif suffix == ".docx":
        from docx import Document
        from docx.table import Table

        sections = []
        for block in Document(path).iter_inner_content():
            if isinstance(block, Table):
                sections.append("\n".join(
                    "| " + " | ".join(cell.text.replace("\n", " ") for cell in row.cells) + " |"
                    for row in block.rows
                ))
            else:
                name = block.style.name if block.style else ""
                heading = re.fullmatch(r"Heading ([1-6])", name)
                sections.append("#" * int(heading[1]) + " " + block.text if heading else block.text)
        yield None, "\n\n".join(sections)
    elif suffix in {".md", ".txt", ".markdown"}:
        yield None, path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported source extension: {suffix}")


def parse_source(path: Path) -> list[SourceAnchor]:
    anchors = []
    for page, text in _source_pages(path):
        for start, block, headings in _text_blocks(text):
            if block.strip():
                anchors.append(SourceAnchor(
                    doc_file=path.name, section_path=" / ".join(title for _, title in headings) or "正文",
                    page=page, span_start=start, span_end=start + len(block), verbatim_quote=block,
                    quote_sha256=hashlib.sha256(block.encode("utf-8")).hexdigest(),
                ))
    if not anchors:
        raise ValueError(f"No extractable text in {path}; obtain searchable text before parsing.")
    return anchors
