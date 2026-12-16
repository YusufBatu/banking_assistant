from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List
import pdfplumber

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Text and metadata extracted from a single PDF page."""

    page_number: int
    text: str
    is_scanned: bool


def extract_pdf_pages(pdf_path: Path) -> List[ExtractedPage]:
    """Extract text page-by-page from a PDF, preserving 1-based page numbers."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: List[ExtractedPage] = []
    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            try:
                raw_text = (page.extract_text() or "").strip()
                is_scanned = len(raw_text) == 0
                if is_scanned:
                    logger.warning("Page %d of '%s' has no extractable text (possibly scanned).", idx, pdf_path.name)
                pages.append(ExtractedPage(page_number=idx, text=raw_text, is_scanned=is_scanned))
            except Exception as exc:
                logger.error("Failed to extract text from page %d of '%s': %s", idx, pdf_path.name, exc)
                raise
    return pages
