from __future__ import annotations

from functools import lru_cache

from lightrag.utils import logger


@lru_cache(maxsize=1)
def is_ocr_deps_available() -> bool:
    """
    Check whether OCR optional dependencies are available.
    Cached to avoid repeated import overhead.
    """
    try:
        import fitz  # noqa: F401 (PyMuPDF)
        from PIL import Image  # noqa: F401
        return True
    except Exception as e:
        logger.debug(f"OCR dependencies not available: {e}")
        return False