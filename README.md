# 🔍 Bilingual Persian / English OCR Pipeline

A **100 % offline**, hardware-aware OCR system that extracts and structurally reconstructs text from documents containing mixed **Persian (Farsi) / Arabic** and **English** content.

Built on **Qwen2-VL** (vision-language model) and **PdfPlumber** (native PDF text extraction) — no cloud APIs, no API keys. Automatically detects and utilises the best available accelerator (NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU, or CPU).

---

## Project Structure

```
ocr/
├── document_processor.py   # Module 1 – PDF & image loading (≥ 300 DPI)
├── ocr_engine.py           # Module 2 – Strategy pattern: Qwen2-VL / PdfPlumber
├── post_processor.py       # Module 3 – Persian normalisation (Kaf/Ye) & BiDi fix
├── main.py                 # Entry point – CLI & multi-process pipeline orchestration
├── requirements.txt        # Pinned dependencies
├── scripts/
│   └── bootstrap.py        # Pre-download all model weights for offline deployment
└── docs/adr/
    ├── 001-engine-selection.md  # ADR: PaddleOCR → Hezar AI migration (historical)
    └── 002-vlm-paradigm-shift.md # ADR: VLM Paradigm Shift (current)
```

---

## Architecture Overview

```
Input File (PDF / Image)
        │
        ▼
┌───────────────────┐
│ document_processor│  • pdf2image at 300 DPI
│  load_document()  │  • PIL → BGR NumPy array
└────────┬──────────┘
         │  List[np.ndarray]  (one per page)
         ▼
┌───────────────────┐
│   ocr_engine      │  • Factory: get_ocr_engine()
│ QwenVLEngine      │  • Qwen2-VL → native Markdown (tables + reading order)
│ PdfPlumberEngine  │  • pdfplumber → extract_text(layout=True)
└────────┬──────────┘
         │  str  (extracted text per page)
         ▼
┌───────────────────┐
│  post_processor   │  • normalize_persian_text()
│                   │  • apply_bidi() (PdfPlumber only)
└────────┬──────────┘
         │  str  (normalised)
         ▼
   Output File (.md / .txt)
```

**Multi-process pipeline:** Pages are processed in parallel via `ProcessPoolExecutor` with memory-safe worker capping (`min(cpu_count, available_ram_gb ÷ 2)`).

---

## Prerequisites

### System Dependencies

```bash
# Ubuntu / Debian
sudo apt-get update
sudo apt-get install -y poppler-utils

# Fedora / RHEL
sudo dnf install poppler-utils
```

`poppler-utils` is required by `pdf2image`.

### Python

Python **3.10 or later** is required.

---

## Installation

```bash
# 1. Clone / copy the project directory
cd /path/to/ocr

# 2. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Optional: Intel CPU acceleration (2-3× speed-up)
pip install intel-extension-for-pytorch
# 5. Optional: AMD CPU acceleration (2-3× speed-up)
pip install zentorch
```

> **First run:** Qwen2-VL model weights (~4 GB) are downloaded automatically on first
> inference and cached at `~/.cache/huggingface/`. All subsequent runs are fully offline.

---

## Usage

### Command-Line Interface

```bash
# Basic usage (Qwen2-VL — default)
python main.py --input document.pdf --output results/output.md

# Trigger benchmarking mode to compare all engines page-by-page
python main.py -i document.pdf -o output.md --engine all

# Extract native text from digital PDFs directly (fastest, no VLM overhead)
python main.py -i report.pdf -o output.md --engine pdfplumber

# Use Qwen2-VL for scanned documents and complex layouts
python main.py -i complex_font.jpg -o output.md --engine qwen_vl

# Control parallel workers (default: auto based on CPU count and RAM)
python main.py -i document.pdf -o output.md --threads 4

# Verbose debug output
python main.py -i document.pdf -o output.md --log-level DEBUG
```

### All CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `-i / --input` | *(required)* | Input file path (PDF, JPG, PNG, TIFF, …) |
| `-o / --output` | *(required)* | Output file path (`.md` or `.txt`) |
| `-e / --engine` | `qwen_vl` | OCR backend: `pdfplumber`, `qwen_vl`, or `all` |
| `--threads` | auto | Max parallel worker processes (capped by available RAM) |
| `--lang` | `ar` | Language code |
| `--log-level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

### Python API

```python
from main import run_pipeline

output = run_pipeline(
    input_path="invoice.pdf",
    output_path="invoice_extracted.md",
    engine_name="qwen_vl",
    threads=4,
)
print(f"Saved to: {output}")
```

---

## Module Details

### `document_processor.py`

| Function | Description |
|----------|-------------|
| `load_document(path)` | Dispatcher: routes to `_load_pdf` or `_load_image` |
| `_load_pdf(path)` | Converts PDF pages via `pdf2image` at 300 DPI |
| `_load_image(path)` | Opens raster images and validates DPI metadata |

Returns `List[np.ndarray]` — one BGR array per page.

---

### `ocr_engine.py`

| Component | Description |
|-----------|-------------|
| `BaseOCREngine` | Abstract base class enforcing `.run(image) -> str` |
| `QwenVLEngine` | Qwen2-VL VLM — hardware-aware (auto-detects GPU/CPU, selects optimal dtype, optional IPEX). Returns native Markdown with tables and correct reading order. |
| `PdfPlumberEngine` | Native PDF text extraction via `extract_text(layout=True)` |
| `get_ocr_engine(name, **kwargs)` | Factory function to instantiate engines by string name |
| `get_optimal_hardware()` | Dynamic hardware router — returns `(device, dtype)` for the best available accelerator |

---

### `post_processor.py`

| Function | Description |
|----------|-------------|
| `normalize_persian_text(text)` | Replaces Arabic Kaf/Ye → Persian equivalents |
| `apply_bidi(text)` | Applies Unicode BiDi algorithm (UAX#9) for correct RTL visual ordering. Used for PdfPlumber output only. |

---

### `scripts/bootstrap.py`

| Function | Description |
|----------|-------------|
| `bootstrap_qwen_vl()` | Downloads and caches Qwen2-VL processor + model weights |

---

## Output Format

The Markdown output is structured as:

```markdown
# OCR Extraction: `document.pdf`

> Source: `/absolute/path/to/document.pdf`
> Pages: 3

---

## Page 1

سلام دنیا Hello World این یک آزمایش است

| ردیف | نام | مبلغ |
| --- | --- | --- |
| ۱ | محصول الف | ۱۰۰,۰۰۰ |

---

## Page 2

...
```

---

## Offline / Air-Gapped Deployment

Pre-download all model weights on a machine with internet access:

```bash
python scripts/bootstrap.py
```

This caches Qwen2-VL models into `~/.cache/huggingface/`.  Copy this
directory to the target system for fully offline operation.

---

## Hardware Acceleration

The pipeline **automatically detects** the best available accelerator at startup via the `get_optimal_hardware()` router in `ocr_engine.py`.  No manual configuration is needed — just install the correct PyTorch build for your hardware.

### Automatic Detection Order

| Priority | Hardware | Device | Precision | Detection Check |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **NVIDIA GPU** (CUDA) | `cuda` | `bfloat16` / `float16` | `torch.cuda.is_available()` |
| 2 | **AMD GPU** (ROCm) | `cuda` | `bfloat16` / `float16` | `torch.cuda.is_available()` (ROCm exposes CUDA API) |
| 3 | **Apple Silicon** (MPS) | `mps` | `float16` | `torch.backends.mps.is_available()` |
| 4 | **Intel GPU** (XPU) | `xpu` | `bfloat16` | `torch.xpu.is_available()` |
| 5 | **CPU** (fallback) | `cpu` | `bfloat16` / `float32` | Always available |

> **Note:** On CUDA devices, `bfloat16` is preferred when supported (Ampere+); otherwise `float16` is used automatically.

### Installing GPU-Specific PyTorch Builds

**NVIDIA (CUDA)** — the default `pip install torch` includes CUDA support:
```bash
pip install torch torchvision
```

**AMD (ROCm)** — you **must** install the ROCm-specific build:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0
```

**Intel (XPU)** — install `intel-extension-for-pytorch` alongside PyTorch:
```bash
pip install intel-extension-for-pytorch
```

**Apple Silicon (MPS)** — MPS is included in the default macOS PyTorch build (no extra install required).

### CPU-Only Optimisations

When no GPU is available, the pipeline falls back to CPU with optional acceleration:

1.  **Intel Processors (IPEX):** Automatically applied when detected.
    ```bash
    pip install intel-extension-for-pytorch
    ```
2.  **AMD Processors (ZenTorch):**
    ```bash
    pip install zentorch
    ```
3.  **Cross-Platform (`torch.compile`):**
    Hardware-agnostic 2-3× speed-ups using PyTorch 2.0+ Triton/OpenMP.

### GPU Multiprocessing Safety

When `QwenVLEngine` runs on a GPU, pages are processed **sequentially** (not via `ProcessPoolExecutor`).  This avoids CUDA/MPS context-sharing issues across forked processes.  Sequential GPU execution is not a performance penalty — the GPU is fully utilised on each page.  `ProcessPoolExecutor` parallelism is still used for CPU-only engines like `pdfplumber`.

### Quick Reference

| Optimization Level | Intel Path | AMD Path | NVIDIA Path | Apple Path |
| :--- | :--- | :--- | :--- | :--- |
| **CPU Specific** | `intel-extension-for-pytorch` | `zentorch` | — | — |
| **GPU Specific** | `ipex` (Arc/Data Center) | ROCm PyTorch build | CUDA (default) | MPS (built-in) |
| **Cross-Platform** | `torch.compile` | `torch.compile` | `torch.compile` | `torch.compile` |

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `pdftoppm: command not found` | Poppler not installed | `sudo apt install poppler-utils` |
| Models downloading on every run | Cache permissions issue | Check `~/.cache/huggingface/` ownership |
| Low Persian accuracy | Input DPI < 300 | Re-scan at 300+ DPI |
| English words in Persian lines garbled | BiDi library missing | `pip install python-bidi` |
| OOM crash with many pages | Too many parallel workers | Use `--threads 2` to reduce parallelism |
| Slow Qwen2-VL inference | CPU-only VLM is inherently slow | Install `intel-extension-for-pytorch` (Intel) or `zentorch` (AMD) |

---

## License

All libraries used are open-source:

| Library | License |
|---------|---------|
| PyTorch | BSD-3-Clause |
| Transformers | Apache 2.0 |
| pdf2image | MIT |
| python-bidi | LGPLv3 |
| Pillow | HPND |
| NumPy | BSD-3-Clause |
