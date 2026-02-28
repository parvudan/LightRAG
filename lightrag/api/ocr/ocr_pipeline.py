from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from lightrag.utils import logger

from .availability import is_ocr_deps_available
from .vlm_client import VLMClient, VLMConfig


@dataclass(frozen=True)
class OCRConfig:
    enable: bool
    model: Optional[str]
    base_url: str
    api_key: Optional[str]
    timeout_s: int
    max_pages: int
    dpi: int
    concurrency: int
    min_chars: int


def is_text_sufficient(text: str, min_chars: int) -> bool:
    return len((text or "").strip()) >= min_chars


def _render_pdf_pages_to_jpegs(pdf_path: Path, max_pages: int, dpi: int) -> list[bytes]:
    """
    Sync function: render first N pages of PDF to JPEG bytes.
    Intended to be called via asyncio.to_thread.
    """
    import fitz  # PyMuPDF
    from PIL import Image

    doc = fitz.open(pdf_path)
    n = min(len(doc), max_pages)
    out: list[bytes] = []

    scale = dpi / 72.0
    mat = fitz.Matrix(scale, scale)

    for i in range(n):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat)
        mode = "RGB" if pix.alpha == 0 else "RGBA"
        img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        out.append(buf.getvalue())

    doc.close()
    return out


async def ocr_pdf(pdf_path: Path, cfg: OCRConfig) -> str:
    if not cfg.enable:
        return ""
    if not is_ocr_deps_available():
        return ""

    if not cfg.model:
        raise RuntimeError("OCR enabled but no OCR model configured (OCR_MODEL/VLM_MODEL).")

    # render in thread
    images = await asyncio.to_thread(
        _render_pdf_pages_to_jpegs, pdf_path, cfg.max_pages, cfg.dpi
    )

    client = VLMClient(
        VLMConfig(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            model=cfg.model,
            timeout_s=cfg.timeout_s,
        )
    )

    sem = asyncio.Semaphore(max(1, cfg.concurrency))

    async def _ocr_one(idx: int, img_bytes: bytes) -> str:
        async with sem:
            prompt = f"Extract text from page {idx+1}."
            return await client.ocr_image(img_bytes, prompt)

    tasks = [_ocr_one(i, b) for i, b in enumerate(images)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    texts: list[str] = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.warning(f"OCR page {i+1} failed: {r}")
            continue
        if r.strip():
            texts.append(r.strip())

    return "\n\n".join(texts).strip()


async def ocr_image_file(image_path: Path, cfg: OCRConfig) -> str:
    if not cfg.enable:
        return ""
    if not cfg.model:
        raise RuntimeError("OCR enabled but no OCR model configured (OCR_MODEL/VLM_MODEL).")

    data = image_path.read_bytes()

    client = VLMClient(
        VLMConfig(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            model=cfg.model,
            timeout_s=cfg.timeout_s,
        )
    )
    return await client.ocr_image(data, "Extract all visible text from this image.")