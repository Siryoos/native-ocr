# ADR-001: OCR Engine Selection — PaddleOCR → Hezar AI

| Field       | Value                        |
|-------------|------------------------------|
| **Status**  | Accepted                     |
| **Date**    | 2026-04-28                   |
| **Authors** | Pipeline Engineering Team    |

---

## Context

Our bilingual Persian / English OCR pipeline originally used **PaddleOCR PP-OCRv4** with the generic Arabic (`ar`) language model. During production benchmarking against real-world Iranian documents (government forms, invoices, web-captured PDFs), we identified critical accuracy failures:

### Observed Failures

1. **Persian-specific characters** — The Arabic model lacks dedicated glyphs for:
   - **Pe** (پ) — confused with Ba (ب)
   - **Che** (چ) — confused with Jim (ج)
   - **Zhe** (ژ) — confused with Ze (ز)
   - **Gaf** (گ) — confused with Kaf (ک)

2. **Ligature hallucination** — Iranian web fonts (e.g., IRANSans, Vazirmatn) use complex OpenType ligatures and contextual alternates. PaddleOCR's Arabic model was trained on standard Naskh fonts and produced "semantic jumble" when encountering these ligatures — recognising individual glyph fragments rather than complete words.

3. **Dot-stripping** — The morphological denoising pipeline (OpenCV opening kernel) occasionally stripped the distinguishing dots from Pe/Che/Zhe, compounding the recognition error. This was partially mitigated by the `--clean-doc` flag but the root cause remained in the recognition model itself.

### Benchmark Results

| Character | PaddleOCR (Arabic) | Tesseract (fas) | Hezar (crnn-fa-v2) |
|-----------|-------------------|-----------------|---------------------|
| پ (Pe)    | ب (wrong)         | پ (correct)     | پ (correct)         |
| چ (Che)   | ج (wrong)         | چ (correct)     | چ (correct)         |
| ژ (Zhe)   | ز (wrong)         | ژ (mostly)      | ژ (correct)         |
| گ (Gaf)   | ک (wrong)         | گ (correct)     | گ (correct)         |
| Ligatures | Fragmented        | Partial         | Correct             |

---

## Decision

Replace PaddleOCR with a two-model architecture:

### 1. Hezar AI (Primary OCR)

- **Text Detection:** `hezarai/CRAFT` — Character Region Awareness for Text detection.
- **Text Recognition:** `hezarai/crnn-base-fa-v2` — CRNN model fine-tuned specifically on printed Persian text, including Iranian web fonts and government document fonts.
- **Advantage:** Purpose-built for Farsi. Handles all four Persian-specific characters and complex ligatures correctly.

### 2. Qwen2-VL (Semantic Fallback)

- **Model:** `Qwen/Qwen2-VL-2B-Instruct` — 2B parameter vision-language model.
- **Role:** Handles decorative layouts, artistic fonts, and mixed-media documents where conventional OCR fails.
- **CPU Optimisation:** Forced to CPU with `bfloat16` precision, all-core threading via `torch.set_num_threads()`, and optional Intel IPEX acceleration.

### 3. Layout Intelligence

- **Region Classification:** Heuristic-based gutter-check algorithm classifies page regions as "text" or "table" based on column structure and row consistency.
- **Table Reconstruction:** Table regions are rendered as Markdown tables rather than flat text.

### 4. CPU-Only Architecture

- All models force `device="cpu"`.
- Page-level parallelism via `ProcessPoolExecutor` with memory-safe worker capping (`min(cpu_count, available_ram_gb // 2)`).
- Qwen2-VL runs sequentially to avoid OOM from its 2B+ parameter footprint.

### 5. Persian Character Normalisation

OCR engines (including Tesseract and Hezar) frequently emit Arabic Unicode code points for characters that are visually identical in Persian script.  The two most common confusions are **Kaf** and **Ye**:

| Visual Glyph | Arabic Code Point | Persian Code Point | Action |
|:---:|:---:|:---:|---|
| ک (Kaf) | U+0643 | **U+06A9** | Replace Arabic → Persian |
| ی (Ye)  | U+064A | **U+06CC** | Replace Arabic → Persian |
| ی (Ye without dots) | U+0649 | **U+06CC** | Replace Arabic → Persian |

**Why this matters:**  If both code points co-exist in a database, exact-match queries (`WHERE name = 'شرکت'`) silently miss rows stored with the alternative code point.  Full-text search indexes, deduplication pipelines, and hash-based lookups all break.

**Implementation:**  A lightweight `post_processor.normalize_persian_text()` function applies `str.translate()` with a static mapping table.  It runs after OCR extraction and before layout reconstruction on every detected text box, in both the parallel and sequential processing paths.

---

## Consequences

### Positive

- **Accuracy:** Correct recognition of all Persian-specific characters (Pe, Che, Zhe, Gaf) and complex ligatures.
- **Offline:** Fully offline after initial model download; models cached locally at `~/.cache/hezar/`.
- **Layout awareness:** Tables are now detected and reconstructed as structured Markdown.
- **Deterministic CPU scaling:** Memory-safe parallelism prevents OOM on resource-constrained systems.

### Negative

- **No GPU acceleration:** PaddleOCR's CUDA support is removed. CPU-only inference is slower for large documents.
- **Model download:** Initial run requires internet to download Hezar models (~500 MB). Subsequent runs are fully offline.
- **Memory footprint:** Each parallel worker loads its own model instance (~1-2 GB). Worker count is capped by available RAM.

### Neutral

- **Tesseract and PdfPlumber** remain available as alternative engines. The `--engine all` benchmark mode now includes `hezar`, `tesseract`, and `pdfplumber`.

---

## Alternatives Considered

| Alternative | Reason for Rejection |
|-------------|---------------------|
| **PaddleOCR (Arabic model)** | Failed on Persian-specific characters and ligatures |
| **EasyOCR** | Arabic model shares same limitations as PaddleOCR; no Persian-specific fine-tuning |
| **Tesseract (fas)** | Better than PaddleOCR but still struggles with web font ligatures; kept as secondary engine |
| **LayoutParser / Detectron2** | Heavyweight (~2 GB models); overkill for heuristic-detectable table layouts |
| **PaddleOCR PPStructure** | Would require keeping PaddlePaddle dependency; layout detection available via simpler heuristics |
