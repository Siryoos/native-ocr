# ADR-002: The VLM Paradigm Shift — Legacy CV → Qwen2-VL Native Markdown

| Field       | Value                        |
|-------------|------------------------------|
| **Status**  | Accepted                     |
| **Date**    | 2026-05-02                   |
| **Authors** | Pipeline Engineering Team    |

---

## Context

Following ADR-001 (PaddleOCR → Hezar AI), the pipeline had accumulated a multi-stage Computer Vision pre-processing chain and Python-based layout heuristics:

### Legacy Architecture (pre-ADR-002)

```
image_enhancer.py      →  Hough-line deskew, Otsu binarization, morphological denoising
ocr_engine.py          →  HezarEngine (CRAFT + CRNN), TesseractEngine, QwenVLEngine
layout_reconstructor.py →  Gutter-check table detection, spatial BiDi grouping, word merging
```

### Observed Failures

1. **Image binarization destroyed VLM performance** — Otsu thresholding and morphological denoising converted rich RGB document images into degraded binary (black-and-white) arrays. Vision-Language Models like Qwen2-VL are designed to reason over raw, unaltered RGB images. Feeding them binarized input stripped away colour, shading, and visual context that the VLM uses to infer document structure, table boundaries, and reading order.

2. **Layout heuristics produced fragmented output** — The Python-based `layout_reconstructor.py` used spatial heuristics (gutter-check, density-check, word merging by character width) to classify regions as "text" or "table". These heuristics over-triggered on standard text with normal word spacing, resulting in:
   - **Word-salad Markdown tables** — ordinary sentences fragmented into single-cell-per-word table rows.
   - **Loss of semantic reading order** — BiDi spatial reordering based on bounding box coordinates conflicted with the VLM's native understanding of document flow.
   - **False table positives** — the density-check heuristic (< 0.85 horizontal density → table) classified normal paragraphs with short lines as tabular data.

3. **Legacy CV engines (Hezar, Tesseract) were redundant** — With Qwen2-VL handling complex layouts, decorative fonts, and mixed-script documents natively, the specialised CRAFT + CRNN pipeline and Tesseract became maintenance burdens without accuracy advantages.

4. **Dependency bloat** — The legacy architecture required `opencv-python`, `scipy`, `hezar`, and `tesseract-ocr` system packages, adding ~500 MB of dependencies and complicating deployment in air-gapped environments.

---

## Decision

### 1. Delete All Legacy CV Engines

Remove `HezarEngine` (CRAFT + CRNN) and `TesseractEngine` from `ocr_engine.py`. The only remaining engines are:
- **`QwenVLEngine`** — Vision-Language Model for scanned documents and images.
- **`PdfPlumberEngine`** — Native PDF text extraction for digital PDFs.

### 2. Delete Image Pre-processing

Remove `image_enhancer.py` entirely. VLMs operate on raw RGB images — no deskewing, binarization, or denoising. Raw images from `document_processor.py` are passed directly to the engines.

### 3. Delete Python-based Layout Reconstruction

Remove `layout_reconstructor.py` entirely. Layout understanding is now handled by:
- **Qwen2-VL** — natively understands document structure, tables, and BiDi text from the image. Returns clean Markdown with tables rendered as Markdown tables.
- **PdfPlumber** — uses `extract_text(layout=True)` for spatial-layout-preserving text extraction from digital PDFs.

### 4. Simplify Engine Return Type

Both engines now return `str` (extracted text) instead of `List[OCRResult]`. The `OCRResult` dataclass (with bounding boxes, confidence scores, and spatial coordinates) is deleted — it was only needed to feed the layout reconstructor's spatial heuristics.

### 5. Preserve BiDi Fix for PdfPlumber

PdfPlumber's `layout=True` mode extracts RTL text in logical (backward) order. The `_apply_bidi()` function from `layout_reconstructor.py` is rescued and moved to `post_processor.py` as `apply_bidi()`. It is applied **only** to PdfPlumber output — Qwen2-VL handles RTL natively.

### 6. Updated Prompt Strategy

The QwenVLEngine prompt changes from requesting structured JSON (text + bbox arrays) to a simple instruction:

> *"Extract all text from this document image. Format the output as clean Markdown, preserving the original reading order. Render any tables as Markdown tables. Do not add commentary."*

This leverages the VLM's native document understanding rather than forcing it to produce coordinates for a downstream Python layout engine.

---

## Consequences

### Positive

- **Higher accuracy** — VLM reasons over the full visual context of the document, producing semantically coherent output instead of spatially-fragmented boxes.
- **Eliminated false table detection** — No more word-salad Markdown tables from heuristic over-triggering.
- **Correct BiDi reading order** — VLM produces text in natural reading order; no spatial coordinate gymnastics.
- **Reduced dependencies** — Removed `opencv-python`, `scipy`, `hezar`, and `tesseract-ocr` system packages.
- **Simpler codebase** — Deleted 3 modules (`image_enhancer.py`, `layout_reconstructor.py`, legacy engines) totalling ~850 lines of heuristic code.

### Negative

- **No bounding-box output** — Applications that require word-level spatial coordinates can no longer get them from the pipeline. If needed in the future, Qwen2-VL can be re-prompted to include coordinates.
- **VLM speed** — Qwen2-VL on CPU is slower than Hezar's lightweight CRNN for simple documents. The trade-off is accuracy over speed.

### Neutral

- **PdfPlumber unchanged in purpose** — Still serves as the fast path for digital PDFs with native text layers.
- **`--engine all` benchmark mode** — Still compares Qwen2-VL vs PdfPlumber output page-by-page.

---

## Alternatives Considered

| Alternative | Reason for Rejection |
|-------------|---------------------|
| **Keep image_enhancer for PdfPlumber** | PdfPlumber reads native PDF text layers directly; image pre-processing is irrelevant |
| **Keep layout_reconstructor for PdfPlumber** | PdfPlumber's `extract_text(layout=True)` handles spatial layout natively |
| **Keep OCRResult for future use** | YAGNI — if bounding boxes are needed later, the VLM can be re-prompted; dead code hurts maintainability |
| **Prompt VLM for JSON + bbox** | Produces worse text quality (VLM optimises for the output format requested); Markdown prompt yields best reading-order fidelity |
