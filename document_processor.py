"""
document_processor.py
---------------------
Document Normalization Module

Accepts both image files (.jpg, .png, .tiff, etc.) and PDF files.
PDF pages are converted to PIL Images via pdf2image at a minimum of 300 DPI
to ensure that Persian diacritics and dots are preserved accurately.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Supported raster image extensions
_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
)

# Minimum DPI required to capture fine Persian script details
MIN_DPI: int = 300


def load_document(file_path: str | Path) -> List[np.ndarray]:
    """
    Load a document (image or PDF) and return a list of pages as NumPy arrays
    in BGR colour order (OpenCV-compatible).

    Parameters
    ----------
    file_path : str | Path
        Absolute or relative path to the input file.

    Returns
    -------
    List[np.ndarray]
        One NumPy array per page/image (H x W x 3, dtype=uint8, BGR).

    Raises
    ------
    FileNotFoundError
        If the given path does not exist.
    ValueError
        If the file extension is not supported.
    RuntimeError
        If the file cannot be decoded.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(path)
    elif suffix in _IMAGE_EXTENSIONS:
        return _load_image(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported types: PDF, {', '.join(sorted(_IMAGE_EXTENSIONS))}"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_pdf(path: Path) -> List[np.ndarray]:
    """
    Convert each page of a PDF to an image at MIN_DPI.

    Uses pdf2image (which wraps pdftoppm / poppler) for the conversion.
    """
    try:
        from pdf2image import convert_from_path
    except ImportError as exc:
        raise ImportError(
            "pdf2image is required for PDF support. "
            "Install it with: pip install pdf2image"
        ) from exc

    logger.info("Converting PDF '%s' at %d DPI …", path.name, MIN_DPI)

    try:
        pil_pages: list[Image.Image] = convert_from_path(
            str(path),
            dpi=MIN_DPI,
            fmt="RGB",
            thread_count=4,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to convert PDF '{path}': {exc}") from exc

    if not pil_pages:
        raise RuntimeError(f"PDF '{path}' produced no pages.")

    logger.info("Converted %d page(s) from '%s'.", len(pil_pages), path.name)
    return [_pil_to_bgr(img) for img in pil_pages]


def _load_image(path: Path) -> List[np.ndarray]:
    """
    Load a raster image file and ensure it meets the minimum DPI requirement.

    When DPI metadata is absent (common for scanned images), we assume the
    image already satisfies the constraint and log a warning instead of
    raising an error, because many scanners do not embed DPI tags.
    """
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Cannot open image '{path}': {exc}") from exc

    _check_dpi(img, path)
    logger.info("Loaded image '%s' (%dx%d px).", path.name, img.width, img.height)
    return [_pil_to_bgr(img)]


def _check_dpi(img: Image.Image, path: Path) -> None:
    """Warn (or raise) when the image DPI is below the required minimum."""
    dpi_info = img.info.get("dpi")
    if dpi_info is None:
        logger.warning(
            "Image '%s' has no embedded DPI metadata. "
            "Assuming ≥ %d DPI. Quality may be degraded if the assumption is wrong.",
            path.name,
            MIN_DPI,
        )
        return

    # dpi_info can be a tuple (x_dpi, y_dpi) or a single number
    x_dpi = dpi_info[0] if isinstance(dpi_info, (tuple, list)) else dpi_info
    if x_dpi < MIN_DPI:
        logger.warning(
            "Image '%s' has DPI=%.0f, which is below the recommended %d DPI. "
            "OCR accuracy for Persian script may be reduced.",
            path.name,
            x_dpi,
            MIN_DPI,
        )


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to an OpenCV-compatible BGR NumPy array."""
    rgb_array = np.array(img, dtype=np.uint8)
    # PIL is RGB → OpenCV expects BGR
    return rgb_array[:, :, ::-1].copy()
