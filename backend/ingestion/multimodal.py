"""Local PDF scanned-page OCR and embedded image extraction with sha256 dedup."""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from ingestion.parsers import ParsedUnit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedVisual:
    """An extracted PDF page scan or embedded image with provenance and hash."""

    page_number: int | None
    element_type: str
    content_hash: str
    extracted_text: str | None = None
    image_bytes: bytes | None = None


def _ocr_image_bytes(image_bytes: bytes) -> str | None:
    """Run local Tesseract OCR on image bytes, falling back cleanly on error."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            raw_text = pytesseract.image_to_string(img)
    except pytesseract.TesseractNotFoundError:
        logger.warning("Tesseract binary not found; skipping OCR.")
        return None
    except Exception as exc:
        logger.warning("OCR failed (%s); skipping page.", type(exc).__name__)
        return None

    cleaned = " ".join(raw_text.split())
    return cleaned or None


def _is_valid_image(image_bytes: bytes) -> bool:
    """Return True if bytes decode as a valid raster image."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        return True
    except Exception:
        return False


def extract_pdf_multimodal(
    file_path: str | Path,
    units: list[ParsedUnit],
) -> tuple[list[ParsedUnit], list[ExtractedVisual]]:
    """Run OCR on low-text PDF pages and extract deduplicated embedded images.

    Digital pages with sufficient text skip OCR. Missing Tesseract binaries,
    render failures, or corrupt embedded images degrade gracefully without
    crashing ingestion.
    """
    try:
        doc = pymupdf.open(str(file_path))
    except Exception as exc:
        logger.warning(
            "Could not open PDF for multimodal extraction (%s).",
            type(exc).__name__,
        )
        return units, []

    try:
        if doc.needs_pass:
            return units, []

        unit_by_page = {
            u.page_number: u for u in units if u.page_number is not None
        }
        enriched_units: list[ParsedUnit] = [
            u for u in units if u.page_number is None
        ]
        visuals: list[ExtractedVisual] = []
        seen_hashes: set[str] = set()

        for page_idx, page in enumerate(doc, start=1):
            unit = unit_by_page.get(page_idx)
            if unit is not None and unit.metadata.get("needs_ocr"):
                try:
                    pix = page.get_pixmap(dpi=150)
                    png_bytes = pix.tobytes("png")
                except Exception as exc:
                    logger.warning(
                        "Failed to render PDF page %s (%s); skipping OCR.",
                        page_idx,
                        type(exc).__name__,
                    )
                    png_bytes = b""

                if png_bytes:
                    page_hash = hashlib.sha256(png_bytes).hexdigest()
                    ocr_text = _ocr_image_bytes(png_bytes)
                    if page_hash not in seen_hashes:
                        seen_hashes.add(page_hash)
                        visuals.append(
                            ExtractedVisual(
                                page_number=page_idx,
                                element_type="page_scan",
                                content_hash=page_hash,
                                extracted_text=ocr_text,
                                image_bytes=png_bytes,
                            )
                        )
                    if ocr_text:
                        enriched_units.append(
                            ParsedUnit(
                                text=ocr_text,
                                page_number=page_idx,
                                section_heading=unit.section_heading,
                                metadata={**unit.metadata, "ocr_extracted": True},
                            )
                        )
                    else:
                        enriched_units.append(unit)
                else:
                    enriched_units.append(unit)
            elif unit is not None:
                enriched_units.append(unit)

            # Extract embedded images across all pages, deduplicated by sha256
            try:
                images = page.get_images(full=True)
            except Exception:
                images = []

            for img_info in images:
                xref = img_info[0]
                try:
                    extracted = doc.extract_image(xref)
                    img_bytes = extracted.get("image") if extracted else None
                except Exception:
                    continue

                if not img_bytes or not _is_valid_image(img_bytes):
                    continue

                img_hash = hashlib.sha256(img_bytes).hexdigest()
                if img_hash in seen_hashes:
                    continue
                seen_hashes.add(img_hash)

                visuals.append(
                    ExtractedVisual(
                        page_number=page_idx,
                        element_type="image",
                        content_hash=img_hash,
                        extracted_text=None,
                        image_bytes=img_bytes,
                    )
                )

        return enriched_units, visuals
    finally:
        doc.close()
