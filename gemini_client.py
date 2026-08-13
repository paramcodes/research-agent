"""Small, lazy Gemini wrapper used by the model-facing workflow stages."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

from pydantic import BaseModel

DEFAULT_MODEL = "gemini-3.6-flash"
SchemaModel = TypeVar("SchemaModel", bound=BaseModel)


def configured_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def get_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required to run the research agent.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Install google-genai to use Gemini model stages.") from exc
    return genai.Client(api_key=api_key)


def generate_structured(schema: type[SchemaModel], prompt: str, *, client: Any | None = None, model: str | None = None) -> SchemaModel:
    active_client = client or get_client()
    active_model = model or configured_model()
    try:
        from google.genai import types as genai_types
    except ImportError as exc:
        raise RuntimeError("Install google-genai to use Gemini model stages.") from exc
    response = active_client.models.generate_content(
        model=active_model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return schema.model_validate(parsed)
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned neither parsed JSON nor text.")
    try:
        return schema.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError("Gemini returned an invalid structured response.") from exc
