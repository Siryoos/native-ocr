#!/usr/bin/env python3
"""
scripts/bootstrap.py
--------------------
Pre-download all model weights for offline / air-gapped operation.

Downloads Qwen2-VL processor and model weights so that all weights are
cached locally in ``~/.cache/`` before the pipeline is used in a
network-restricted environment.

Usage
-----
    python scripts/bootstrap.py

Run this once on a machine with internet access.  Afterwards, copy the
cache directory (``~/.cache/huggingface/``) to the target system.
"""

from __future__ import annotations

import logging
import sys
import os
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so we can import ocr_engine
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bootstrap")

# ---------------------------------------------------------------------------
# Model bootstrapping
# ---------------------------------------------------------------------------


def bootstrap_qwen_vl() -> None:
    """Download and cache Qwen2-VL processor + model weights."""
    logger.info("=== Bootstrapping Qwen2-VL model ===")
    try:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    except ImportError:
        logger.warning(
            "transformers is not installed -- skipping Qwen2-VL bootstrap.  "
            "Install with: pip install transformers torch accelerate"
        )
        return

    from ocr_engine import QwenVLEngine

    model_id = QwenVLEngine._DEFAULT_MODEL

    logger.info("Downloading processor: %s ...", model_id)
    AutoProcessor.from_pretrained(model_id)
    logger.info("Processor cached.")

    logger.info("Downloading model weights: %s (this may take a while) ...", model_id)
    Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        device_map="cpu",
    )
    logger.info("Qwen2-VL model cached.")


def main() -> None:
    logger.info("Starting model bootstrap for offline operation ...")
    logger.info("Cache directory: ~/.cache/huggingface/")
    logger.info("")

    bootstrap_qwen_vl()
    logger.info("")

    logger.info("=== Bootstrap Complete ===")
    logger.info(
        "All model weights are now cached locally.  "
        "The pipeline can run fully offline."
    )


if __name__ == "__main__":
    main()
