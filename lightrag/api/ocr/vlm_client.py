from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Optional

import httpx

from lightrag.utils import logger


@dataclass(frozen=True)
class VLMConfig:
    base_url: str
    api_key: Optional[str]
    model: str
    timeout_s: int


class VLMClient:
    def __init__(self, cfg: VLMConfig):
        self._cfg = cfg

    async def ocr_image(self, image_bytes: bytes, prompt: str) -> str:
        """
        Send an image to an OpenAI-compatible chat completion endpoint and return text.
        """
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        image_url = f"data:image/jpeg;base64,{b64}"

        # OpenAI-compatible schema
        payload = {
            "model": self._cfg.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an OCR engine. Extract all visible text faithfully. "
                        "Preserve reading order as well as possible. "
                        "Return plain text only."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        }

        headers = {"Content-Type": "application/json"}
        if self._cfg.api_key:
            headers["Authorization"] = f"Bearer {self._cfg.api_key}"

        # Normalize base_url
        base = self._cfg.base_url.rstrip("/")
        url = f"{base}/chat/completions"

        timeout = httpx.Timeout(self._cfg.timeout_s)

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.status_code >= 400:
            logger.warning(f"VLM OCR HTTP error {resp.status_code}: {resp.text[:300]}")
            resp.raise_for_status()

        data = resp.json()

        # OpenAI response shape: choices[0].message.content
        try:
            text = data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected VLM response shape: {e}; keys={list(data.keys())}")

        return (text or "").strip()