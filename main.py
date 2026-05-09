"""
main.py
-------
Pipeline Entry Point — Hardware-Aware, VLM-Native

Chains modules together:
  document_processor  →  Qwen2-VL / PdfPlumber  →  Output

Hardware acceleration is detected automatically by the engine layer
(NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU, or CPU fallback).

Multi-process page parallelism via ProcessPoolExecutor is used *only*
for non-GPU engines (e.g. pdfplumber).  GPU-backed engines (Qwen2-VL)
run sequentially to avoid CUDA/MPS context-sharing issues across
forked worker processes.

Usage (CLI)
-----------
    python main.py --input /path/to/document.pdf --output results/output.md

    # Switch OCR engine:
    python main.py -i scan.jpg -o out.md -e pdfplumber

    # Control parallelism:
    python main.py -i document.pdf -o out.md --threads 4
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# ---------------------------------------------------------------------------
# Hugging Face authentication (secure — never hardcode tokens!)
# ---------------------------------------------------------------------------
# Token is injected via:
#   1. Docker:  environment variable in docker-compose.yml
#   2. Local:   export HF_TOKEN=hf_xxx  OR  place in a .env file
# If no token is found, the pipeline proceeds without auth
# (sufficient for public models like Qwen2-VL).
# ---------------------------------------------------------------------------
_hf_token = os.getenv("HF_TOKEN")
if _hf_token:
    os.environ["HF_TOKEN"] = _hf_token
    # Also set the newer HUGGING_FACE_HUB_TOKEN for legacy compatibility
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", _hf_token)

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Logging setup (before any local import so sub-modules inherit the config)
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ocr_pipeline")

# ---------------------------------------------------------------------------
# Local module imports (after logging is configured)
# ---------------------------------------------------------------------------

from document_processor import load_document
from ocr_engine import get_ocr_engine
from post_processor import apply_bidi, normalize_persian_text


# ---------------------------------------------------------------------------
# Memory-safe worker count
# ---------------------------------------------------------------------------


def _safe_max_workers(requested: int, engine_name: str = "") -> int:
    """
    Return a memory-safe worker count.

    Caps *requested* at ``available_ram_gb // 2`` to prevent OOM crashes
    when each worker loads its own model instance (~1-2 GB per process).

    Falls back to *requested* if memory introspection is unavailable.
    """
    try:
        import shutil
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
                        avail_gb = avail_kb / (1024 * 1024)

                        mem_cap = max(1, int(avail_gb // 2))

                        capped = min(requested, mem_cap)
                        if capped < requested:
                            logger.warning(
                                "Capping workers from %d to %d (%.1f GB RAM available).",
                                requested, capped, avail_gb,
                            )
                        return capped
        except (OSError, ValueError):
            pass
    except Exception:
        pass
    return requested


# ---------------------------------------------------------------------------
# Single-page worker (runs in child process)
# ---------------------------------------------------------------------------


def _process_single_page(
    page_data: Tuple[int, Any, str, Dict[str, Any]],
) -> Tuple[int, str]:
    """
    Process a single page: OCR extraction → post-processing.

    Parameters
    ----------
    page_data : tuple
        (page_index, page_image_or_none, engine_name, engine_kwargs)

    Returns
    -------
    Tuple[int, str]
        (page_index, extracted_text)
    """
    page_idx, page_img, engine_name, engine_kwargs = page_data

    # Each worker creates its own engine instance (models are not picklable)
    engine = get_ocr_engine(engine_name, **engine_kwargs)

    page_text: str = engine.run(
        image=page_img,
        file_path=engine_kwargs.get("_file_path", ""),
        page_index=page_idx,
    )

    if not page_text:
        return page_idx, ""

    # Post-process
    page_text = normalize_persian_text(page_text)
    if engine_name == "pdfplumber":
        page_text = apply_bidi(page_text)

    return page_idx, page_text


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    engine_name: str = "qwen_vl",
    lang: str = "ar",
    threads: int = 0,
) -> Path:
    """
    Full OCR pipeline from raw document to formatted output file.

    Parameters
    ----------
    input_path : str | Path
        Path to the source document (PDF, JPG, PNG, TIFF, …).
    output_path : str | Path
        Path for the output file (.md or .txt are recommended).
    engine_name : str
        OCR backend to use (``'pdfplumber'``, ``'qwen_vl'``, or ``'all'``).
    lang : str
        Language code passed to the OCR backend.
    threads : int
        Max parallel workers.  0 → auto (memory-safe CPU count).

    Returns
    -------
    Path
        Absolute path to the written output file.

    Raises
    ------
    FileNotFoundError
        If *input_path* does not exist.
    ValueError
        If the file type is not supported or the engine name is unknown.
    """
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    # Resolve thread count
    max_threads = threads if threads > 0 else (os.cpu_count() or 4)
    max_threads = _safe_max_workers(max_threads, engine_name=engine_name)

    logger.info("═══ OCR Pipeline Start ═══")
    logger.info("Input   : %s", input_path)
    logger.info("Output  : %s", output_path)
    logger.info("Threads : %d", max_threads)

    # Determine engines to run
    engines_to_run = (
        ["qwen_vl", "pdfplumber"]
        if engine_name == "all"
        else [engine_name]
    )

    # ── Step 1: Document loading ─────────────────────────────────────────
    needs_images = any(e in ["qwen_vl"] for e in engines_to_run)

    raw_pages: List[Any] = []
    num_pages = 0

    if needs_images:
        logger.info("[1/3] Loading document for image-based engines …")
        raw_pages = load_document(input_path)
        num_pages = len(raw_pages)
        logger.info("      Loaded %d page(s).", num_pages)
    else:
        # Only pdfplumber is running
        logger.info("[1/3] Skipping image load (pdfplumber uses native PDF) …")
        import pdfplumber

        try:
            with pdfplumber.open(input_path) as pdf:
                num_pages = len(pdf.pages)
        except Exception as e:
            logger.error("Failed to open PDF with pdfplumber: %s", e)
            raise ValueError(f"Could not open {input_path} as PDF.") from e
        raw_pages = [None] * num_pages

    # ── Step 2: OCR extraction ───────────────────────────────────────────

    results_by_engine: Dict[str, List[str]] = {e: [] for e in engines_to_run}

    for current_engine_name in engines_to_run:
        logger.info("[2/3] Running OCR engine (%s) …", current_engine_name)

        engine_kwargs: dict = {
            "lang": lang,
            "_file_path": str(input_path),
        }
        if current_engine_name == "qwen_vl":
            engine_kwargs["threads"] = max_threads

        # GPU Context Safety: PyTorch cannot share CUDA/MPS/XPU contexts
        # across forked ProcessPoolExecutor workers without VRAM exhaustion
        # or re-initialisation errors.  Qwen2-VL (which may now run on GPU)
        # must therefore always process pages sequentially.  This is not a
        # performance penalty — the GPU is fully utilised on each page.
        use_parallel = current_engine_name not in ("qwen_vl",) and num_pages > 1

        if use_parallel and max_threads > 1:
            logger.info("      [%s] Pre-loading models in main process …", current_engine_name)
            get_ocr_engine(current_engine_name, **engine_kwargs).preload()
            all_page_texts = _run_parallel(
                raw_pages, current_engine_name, engine_kwargs,
                max_threads, num_pages,
            )
        else:
            all_page_texts = _run_sequential(
                raw_pages, current_engine_name, engine_kwargs,
                input_path, num_pages,
            )

        results_by_engine[current_engine_name] = all_page_texts

    # ── Write output ─────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if engine_name == "all":
        for e in engines_to_run:
            individual_path = output_path.with_name(
                f"{output_path.stem}_{e}{output_path.suffix}"
            )
            _write_output(individual_path, input_path, results_by_engine[e])
            logger.info("Wrote individual output for %s to '%s'.", e, individual_path.name)

        comparison_path = output_path.with_name(
            f"{output_path.stem}_comparison.md"
        )
        _write_comparison_output(
            comparison_path, input_path, engines_to_run,
            results_by_engine, num_pages,
        )
        logger.info("Wrote comparison output to '%s'.", comparison_path.name)
    else:
        _write_output(output_path, input_path, results_by_engine[engine_name])

    logger.info("═══ Pipeline Complete ═══")
    return output_path


# ---------------------------------------------------------------------------
# Parallel / Sequential execution helpers
# ---------------------------------------------------------------------------


def _run_parallel(
    raw_pages: List[Any],
    engine_name: str,
    engine_kwargs: dict,
    max_workers: int,
    num_pages: int,
) -> List[str]:
    """Process pages in parallel using ProcessPoolExecutor."""
    logger.info(
        "      Using parallel processing (%d workers, %d pages).",
        max_workers, num_pages,
    )

    page_tasks = [
        (idx, img, engine_name, engine_kwargs)
        for idx, img in enumerate(raw_pages)
    ]

    page_texts: List[Optional[str]] = [None] * num_pages

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_process_single_page, task): task[0]
            for task in page_tasks
        }

        for future in as_completed(futures):
            page_idx = futures[future]
            try:
                idx, text = future.result()
                page_texts[idx] = text
                logger.info(
                    "      [%s] Page %d / %d complete.",
                    engine_name, idx + 1, num_pages,
                )
            except Exception as exc:
                logger.error(
                    "      [%s] Page %d failed: %s",
                    engine_name, page_idx + 1, exc,
                )
                page_texts[page_idx] = ""

    return [t if t is not None else "" for t in page_texts]


def _run_sequential(
    raw_pages: List[Any],
    engine_name: str,
    engine_kwargs: dict,
    input_path: Path,
    num_pages: int,
) -> List[str]:
    """Process pages sequentially (for memory-heavy engines like Qwen2-VL)."""
    # Strip internal keys before constructing the engine
    public_kwargs = {k: v for k, v in engine_kwargs.items() if not k.startswith("_")}
    engine = get_ocr_engine(engine_name, **public_kwargs)

    all_page_texts: List[str] = []
    for page_idx, page_img in enumerate(raw_pages, start=1):
        logger.info(
            "      [%s] Processing page %d / %d …",
            engine_name, page_idx, num_pages,
        )

        page_text: str = engine.run(
            image=page_img,
            file_path=str(input_path),
            page_index=page_idx - 1,
        )

        if not page_text:
            logger.warning(
                "      [%s] Page %d produced no text.",
                engine_name, page_idx,
            )
            all_page_texts.append("")
            continue

        # Post-process
        page_text = normalize_persian_text(page_text)
        if engine_name == "pdfplumber":
            page_text = apply_bidi(page_text)

        all_page_texts.append(page_text)

    return all_page_texts


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _write_output(
    output_path: Path,
    source_path: Path,
    page_texts: List[str],
) -> None:
    """Format and write the extracted text to a Markdown or plain-text file."""
    suffix = output_path.suffix.lower()
    is_markdown = suffix in {".md", ".markdown"} or suffix == ""

    lines: List[str] = []

    if is_markdown:
        lines.append(f"# OCR Extraction: `{source_path.name}`\n")
        lines.append(
            f"> Source: `{source_path}`  \n"
            f"> Pages: {len(page_texts)}\n"
        )
        lines.append("---\n")

    for idx, text in enumerate(page_texts, start=1):
        if is_markdown:
            lines.append(f"## Page {idx}\n")
            if text.strip():
                for row in text.splitlines():
                    lines.append(row)
                lines.append("")
            else:
                lines.append("*[No text detected on this page]*\n")
            lines.append("---\n")
        else:
            lines.append(f"=== Page {idx} ===")
            lines.append(text if text.strip() else "[No text detected]")
            lines.append("")

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")
    logger.info(
        "Wrote %d characters to '%s'.", len(content), output_path.name
    )


def _write_comparison_output(
    output_path: Path,
    source_path: Path,
    engines: List[str],
    results_by_engine: dict,
    num_pages: int,
) -> None:
    """Format and write a page-by-page comparison of multiple engines."""
    lines: List[str] = []

    lines.append(f"# OCR Benchmark Comparison: `{source_path.name}`\n")
    lines.append(
        f"> Source: `{source_path}`  \n"
        f"> Pages: {num_pages}  \n"
        f"> Engines: {', '.join(engines)}\n"
    )
    lines.append("---\n")

    for page_idx in range(num_pages):
        lines.append(f"## Page {page_idx + 1}\n")

        for engine in engines:
            lines.append(f"### {engine.capitalize()} Output\n")
            text = results_by_engine[engine][page_idx]
            if text.strip():
                for row in text.splitlines():
                    lines.append(row)
                lines.append("")
            else:
                lines.append("*[No text detected by this engine]*\n")
        lines.append("---\n")

    content = "\n".join(lines)
    output_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr_pipeline",
        description=(
            "Offline bilingual Persian/English OCR pipeline.\n"
            "Supports PDF and image files (JPG, PNG, TIFF, …)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        metavar="FILE",
        help="Path to the input document (PDF or image).",
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        metavar="FILE",
        help="Path for the output file (.md or .txt).",
    )
    parser.add_argument(
        "-e", "--engine",
        choices=["pdfplumber", "qwen_vl", "all"],
        default="qwen_vl",
        help="OCR backend to use (default: qwen_vl). Use 'all' for benchmark mode.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Max parallel worker processes (default: auto). "
            "Capped by available RAM to prevent OOM."
        ),
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="ar",
        metavar="LANG",
        help="OCR language code (default: ar).",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Adjust log level from CLI flag
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            engine_name=args.engine,
            lang=args.lang,
            threads=args.threads,
        )
    except FileNotFoundError as exc:
        logger.error("File not found: %s", exc)
        sys.exit(1)
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Pipeline error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
