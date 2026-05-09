"""
ocr_engine.py
-------------
OCR Extraction Module — Strategy Pattern Architecture

Defines an abstract base class (:class:`BaseOCREngine`) and concrete
implementations for each supported OCR backend.  A factory function
(:func:`get_ocr_engine`) instantiates the correct engine from a string name,
enabling seamless backend swapping via a CLI flag.

The :func:`get_optimal_hardware` router automatically detects the best
available accelerator (NVIDIA/AMD CUDA, Apple MPS, Intel XPU) and falls
back to CPU when no GPU is present.

Currently shipped engines:
    - **PdfPlumberEngine** — Native PDF text extraction (layout-preserving).
    - **QwenVLEngine** — Qwen2-VL vision-language model for document
      understanding; returns native Markdown with tables and reading order.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

import numpy as np

logger = logging.getLogger(__name__)

_QWEN_MODEL = None
_QWEN_PROCESSOR = None


# ---------------------------------------------------------------------------
# Dynamic Hardware Router
# ---------------------------------------------------------------------------


def get_optimal_hardware() -> tuple:
    """
    Detect the best available accelerator and return ``(device, dtype)``.

    Detection order:
        1. **NVIDIA / AMD (ROCm)** — ``torch.cuda`` → ``"cuda"``
        2. **Apple Silicon** — ``torch.backends.mps`` → ``"mps"``
        3. **Intel GPU (XPU)** — ``torch.xpu`` → ``"xpu"``
        4. **CPU fallback**

    Returns
    -------
    tuple[str, torch.dtype]
        ``(device_string, compute_dtype)``
    """
    import torch

    # 1. NVIDIA / AMD ROCm
    if torch.cuda.is_available():
        device = "cuda"
        try:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            dtype = torch.float16
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Detected CUDA device: %s → using %s, %s", gpu_name, device, dtype)
        return device, dtype

    # 2. Apple Silicon (MPS)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
        logger.info("Detected Apple MPS → using %s, %s", device, dtype)
        return device, dtype

    # 3. Intel GPU (XPU)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device = "xpu"
        dtype = torch.bfloat16
        gpu_name = torch.xpu.get_device_name(0)
        logger.info("Detected Intel XPU: %s → using %s, %s", gpu_name, device, dtype)
        return device, dtype

    # 4. CPU fallback
    device = "cpu"
    try:
        dtype = torch.bfloat16 if torch.cpu.is_bf16_supported() else torch.float32
    except Exception:
        dtype = torch.float32
    logger.info("No GPU detected → using CPU, %s", dtype)
    return device, dtype


class BaseOCREngine(ABC):
    """Strategy interface for OCR backends.  Every engine returns ``str``."""

    def __init__(self) -> None:
        pass

    @abstractmethod
    def run(self, image: Optional[np.ndarray] = None, **kwargs) -> str:
        """Run OCR on a single page and return extracted text."""
        ...

    def preload(self) -> None:
        """Preload models to memory or disk cache."""
        pass


class PdfPlumberEngine(BaseOCREngine):
    """Native PDF text extraction via ``pdfplumber`` with ``layout=True``."""

    def __init__(self, **kwargs) -> None:
        super().__init__()

    def run(self, image: Optional[np.ndarray] = None, **kwargs) -> str:
        file_path = kwargs.get("file_path")
        page_index = kwargs.get("page_index")

        if not file_path or page_index is None:
            logger.warning("PdfPlumberEngine requires 'file_path' and 'page_index'.")
            return ""

        if not str(file_path).lower().endswith(".pdf"):
            logger.warning("PdfPlumberEngine only supports PDF files.")
            return ""

        try:
            import pdfplumber
        except ImportError as exc:
            raise ImportError(
                "pdfplumber is required. Install with: pip install pdfplumber"
            ) from exc

        try:
            with pdfplumber.open(file_path) as pdf:
                if page_index < 0 or page_index >= len(pdf.pages):
                    logger.warning("Page index %d out of bounds.", page_index)
                    return ""
                page = pdf.pages[page_index]
                page_text = page.extract_text(layout=True)
                if not page_text or not page_text.strip():
                    logger.info("No native text on page %d.", page_index + 1)
                    return ""
                logger.info(
                    "Extracted %d chars from native text layer (page %d).",
                    len(page_text), page_index + 1,
                )
                return page_text
        except Exception as exc:
            logger.error("PdfPlumber extraction failed: %s", exc)
            return ""


class QwenVLEngine(BaseOCREngine):
    """Qwen2-VL VLM — returns native Markdown from raw RGB images."""

    _DEFAULT_MODEL: str = "Qwen/Qwen2-VL-2B-Instruct"

    _EXTRACTION_PROMPT: str = (
        "You are a strict, verbatim OCR transcriber. Extract all text from this document image EXACTLY as it appears. "
        "CRITICAL RULES:\n"
        "1. DO NOT add any diacritics, harakat, vowels, or kasras to Persian/Arabic text.\n"
        "2. DO NOT attempt to correct spelling, grammar, or perceived typos.\n"
        "3. DO NOT summarize, truncate, or skip any sentences. Extract every single word.\n"
        "4. Preserve the exact original layout and reading order.\n"
        "5. Render any tables as clean Markdown tables.\n"
        "Output ONLY the extracted Markdown text without any conversational commentary or markdown code blocks."
    )

    def __init__(self, model_name: str = "", threads: int = 0, **kw: Any) -> None:
        super().__init__()
        self._model_name = model_name or self._DEFAULT_MODEL
        self._threads = threads or os.cpu_count() or 4
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "transformers is required for QwenVLEngine. Install with:\n"
                "  pip install transformers torch accelerate"
            ) from exc

    def run(self, image: Optional[np.ndarray] = None, **kwargs: Any) -> str:
        if image is None:
            raise ValueError("QwenVLEngine requires an image array.")

        model, processor = self._get_model()

        from PIL import Image as PILImage

        if image.ndim == 2:
            pil_image = PILImage.fromarray(image, mode="L").convert("RGB")
        else:
            import cv2
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": self._EXTRACTION_PROMPT},
                ],
            }
        ]

        try:
            text_prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text_prompt], images=[pil_image],
                return_tensors="pt", padding=True,
            )
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            import torch
            with torch.no_grad():
                output_ids = model.generate(**inputs, max_new_tokens=2048)

            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            raw_output = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]
            logger.debug("Qwen2-VL raw output: %s", raw_output[:500])
        except Exception as exc:
            logger.error("Qwen2-VL inference failed: %s", exc)
            raise RuntimeError(f"VLM inference error: {exc}") from exc

        return raw_output.strip()

    def preload(self) -> None:
        self._get_model()

    def _get_model(self) -> tuple:
        global _QWEN_MODEL, _QWEN_PROCESSOR
        if _QWEN_MODEL is not None and _QWEN_PROCESSOR is not None:
            return _QWEN_MODEL, _QWEN_PROCESSOR

        import torch

        device, compute_dtype = get_optimal_hardware()

        # CPU thread tuning is only relevant when running on CPU
        if device == "cpu":
            torch.set_num_threads(self._threads)
            logger.info("PyTorch CPU threads set to %d.", self._threads)

        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        logger.info(
            "Loading Qwen2-VL model '%s' on %s (%s) …",
            self._model_name, device.upper(), compute_dtype,
        )

        _QWEN_PROCESSOR = AutoProcessor.from_pretrained(
            self._model_name, local_files_only=True
        )

        # Use device_map for CUDA (supports accelerate sharding) and
        # explicit .to() for MPS / XPU / CPU where device_map isn't reliable.
        if device == "cuda":
            _QWEN_MODEL = Qwen2VLForConditionalGeneration.from_pretrained(
                self._model_name, device_map="cuda",
                torch_dtype=compute_dtype, local_files_only=True,
            )
        else:
            _QWEN_MODEL = Qwen2VLForConditionalGeneration.from_pretrained(
                self._model_name,
                torch_dtype=compute_dtype, local_files_only=True,
            ).to(device)
        _QWEN_MODEL.eval()

        # Intel IPEX optimisation — only applicable for CPU and XPU devices.
        if device in ("cpu", "xpu"):
            try:
                import intel_extension_for_pytorch as ipex
                _QWEN_MODEL = ipex.optimize(_QWEN_MODEL, dtype=compute_dtype)
                logger.info("Intel IPEX optimisation applied (%s).", device.upper())
            except ImportError:
                logger.debug("IPEX not available; skipping Intel-specific optimisation.")
            except Exception as exc:
                logger.warning("IPEX optimisation failed: %s", exc)

        logger.info("Qwen2-VL model ready on %s.", device.upper())
        return _QWEN_MODEL, _QWEN_PROCESSOR


_ENGINE_REGISTRY: Dict[str, Type[BaseOCREngine]] = {
    "pdfplumber": PdfPlumberEngine,
    "qwen_vl": QwenVLEngine,
}


def get_ocr_engine(engine_name: str, **kwargs) -> BaseOCREngine:
    """Factory — instantiate an OCR engine by its string name."""
    name = engine_name.strip().lower()
    engine_cls = _ENGINE_REGISTRY.get(name)
    if engine_cls is None:
        available = ", ".join(sorted(_ENGINE_REGISTRY))
        raise ValueError(
            f"Unknown OCR engine '{engine_name}'. Available: {available}"
        )
    logger.info("Creating OCR engine: %s", name)
    return engine_cls(**kwargs)
