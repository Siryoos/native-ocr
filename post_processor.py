"""
post_processor.py
-----------------
Post-processing utilities for OCR output text.

Currently provides Persian character normalisation to fix the widespread
Arabic ↔ Persian Kaf/Ye Unicode confusion produced by OCR engines.

Without normalisation, the same visual character can appear as two different
Unicode code points — breaking database searches, deduplication, and string
comparisons on Persian text.

Also provides a BiDi visual-reordering function for engines (like PdfPlumber)
that extract RTL text in logical order rather than display order.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Arabic → Persian character mapping
# ---------------------------------------------------------------------------
#
# Arabic Kaf (ك U+0643) → Persian Kaf (ک U+06A9)
# Arabic Ye  (ي U+064A) → Persian Ye  (ی U+06CC)
# Arabic Ye Farsi variant (ى U+0649) → Persian Ye (ی U+06CC)
#
# These three substitutions cover the vast majority of Arabic/Persian
# homoglyph confusion in OCR output.

_PERSIAN_CHAR_MAP: dict[str, str] = {
    "\u0643": "\u06a9",  # Arabic Kaf  → Persian Kaf
    "\u064a": "\u06cc",  # Arabic Ye   → Persian Ye
    "\u0649": "\u06cc",  # Arabic Alef Maqsurah (Ye without dots) → Persian Ye
}

_TRANSLATION_TABLE = str.maketrans(_PERSIAN_CHAR_MAP)


def normalize_persian_text(text: str) -> str:
    """
    Normalise Arabic-codepoint characters to their Persian equivalents.

    Replaces:
        - Arabic Kaf  (\\u0643) → Persian Kaf  (\\u06A9)
        - Arabic Ye   (\\u064A) → Persian Ye   (\\u06CC)
        - Arabic Ye*  (\\u0649) → Persian Ye   (\\u06CC)

    Parameters
    ----------
    text : str
        Raw OCR output string (may contain mixed Arabic/Persian code points).

    Returns
    -------
    str
        Text with all Arabic homoglyphs replaced by their Persian equivalents.
    """
    if not text:
        return text
    return text.translate(_TRANSLATION_TABLE)


# ---------------------------------------------------------------------------
# BiDi visual reordering
# ---------------------------------------------------------------------------

_bidi_warning_issued: bool = False


def _warn_bidi_missing() -> None:
    global _bidi_warning_issued
    if not _bidi_warning_issued:
        logger.warning(
            "python-bidi is not installed. Persian/Arabic visual reordering "
            "will be skipped. Install it with: pip install python-bidi"
        )
        _bidi_warning_issued = True


def apply_bidi(text: str) -> str:
    """
    Apply the Unicode BiDi algorithm to *text* for correct visual ordering.

    Uses ``python-bidi`` when available. Falls back to returning the text
    unchanged when the library is not installed (with a one-time warning).

    This is needed for engines like PdfPlumber that extract RTL text in
    logical (backward) order rather than visual (display) order.

    Parameters
    ----------
    text : str
        Raw extracted text that may contain RTL characters.

    Returns
    -------
    str
        Text with BiDi algorithm applied for correct visual rendering.
    """
    try:
        from bidi.algorithm import get_display
        return get_display(text)
    except ImportError:
        _warn_bidi_missing()
        return text
