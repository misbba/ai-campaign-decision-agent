"""Separate Google Gemini API client interface with offline-safe fallback and token tracking."""

from __future__ import annotations

import json
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from campaign_agent.config import get_gemini_api_key, get_gemini_media_model, get_gemini_model


class GeminiUnavailableError(RuntimeError):
    """Raised when a live Gemini call is requested without a configured GEMINI_API_KEY."""


class ModelUsageRecord(BaseModel):
    """Single Gemini API call token and latency record (never contains secrets)."""

    model_name: str
    purpose: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0


class GeminiClient:
    """Lazy, offline-safe wrapper around google.genai.Client."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        media_model_name: str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else get_gemini_api_key()
        self.model_name = model_name or get_gemini_model()
        self.media_model_name = media_model_name or get_gemini_media_model()
        self._client: genai.Client | None = None
        self.usage_records: list[ModelUsageRecord] = []

    @property
    def is_available(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self._api_key and self._api_key.strip())

    def _ensure_client(self) -> genai.Client:
        if not self.is_available:
            raise GeminiUnavailableError(
                "GEMINI_API_KEY is not configured. Running in offline mode or set GEMINI_API_KEY in .env."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_json(
        self,
        prompt: str,
        system_instruction: str | None = None,
        image_parts: list[tuple[bytes, str]] | None = None,
        model_override: str | None = None,
        purpose: str = "reasoning",
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Call Gemini for structured JSON output with optional multimodal image bytes."""
        client = self._ensure_client()
        model = model_override or (self.media_model_name if image_parts else self.model_name)

        contents: list[Any] = []
        if image_parts:
            for data, mime_type in image_parts:
                contents.append(types.Part.from_bytes(data=data, mime_type=mime_type))
        contents.append(prompt)

        cfg = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            system_instruction=system_instruction,
        )

        t0 = time.perf_counter()
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=cfg,
        )
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))

        meta = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        tot_tok = int(getattr(meta, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
        self.usage_records.append(
            ModelUsageRecord(
                model_name=model,
                purpose=purpose,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                latency_ms=elapsed_ms,
            )
        )

        raw_text = (response.text or "{}").strip()
        return json.loads(raw_text)
