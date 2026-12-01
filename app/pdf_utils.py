"""Utilities for rendering PDF sheet music pages to PNG images."""

from pathlib import Path
from typing import List
import pymupdf


def render_pdf_to_images(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 250,
    max_pages: int | None = None,
    max_side_px: int = 4200,
) -> List[Path]:
    """Render each page of a PDF file to a PNG image in output_dir."""
    pdf_file = Path(pdf_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_zoom = dpi / 72.0
    image_paths: List[Path] = []

    with pymupdf.open(pdf_file) as doc:
        total = len(doc) if max_pages is None else min(len(doc), max_pages)
        for page_idx in range(total):
            page = doc.load_page(page_idx)
            rect = page.rect
            longest = max(1.0, float(rect.width), float(rect.height))
            zoom = min(base_zoom, max_side_px / longest)
            matrix = pymupdf.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = out_dir / f"page_{page_idx + 1:03d}.png"
            pix.save(str(out_path))
            image_paths.append(out_path)

    return image_paths
