"""
ai_engine.py

Production-ready AI engine for the AI Business Analyst Copilot.

Features
--------
- Uses requests library
- Integrates with Google Gemini API
- Reads API key from GEMINI_API_KEY
- Reads system prompt from prompt_builder.py
- Accepts client requirement as input
- Sends system + user prompt
- Returns parsed JSON only
- Handles:
    * Timeout
    * Rate limits
    * API errors
    * Invalid JSON
- Uses type hints
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv
from requests import Response
from requests.exceptions import RequestException, Timeout

from prompt_builder import build_user_prompt, get_system_prompt

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

# ==============================
# Gemini Configuration
# ==============================

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_FALLBACK_MODELS = ("gemini-2.0-flash", "gemini-1.5-flash")
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_TOKENS = 8192
MAX_RETRIES = 3
JSON_PARSE_RETRIES = 2
RETRY_BACKOFF_SECONDS = 2
RETRYABLE_STATUS_CODES = frozenset({429, 500, 503})


# ==============================
# Exceptions
# ==============================

class AIEngineError(Exception):
    """Base exception for AI Engine."""


class ConfigurationError(AIEngineError):
    """Raised when configuration is invalid."""


class APIError(AIEngineError):
    """Raised when the API returns an error."""


class RateLimitError(APIError):
    """Raised when rate limit is exceeded."""


class InvalidResponseError(AIEngineError):
    """Raised when API response is malformed."""


class InvalidJSONError(AIEngineError):
    """Raised when model output is not valid JSON."""


# ==============================
# Config Helpers
# ==============================

def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise ConfigurationError(
            "Environment variable GEMINI_API_KEY is not set.\n"
            f"Add it to {ENV_PATH} or your system environment."
        )

    return api_key


def _get_max_tokens() -> int:
    raw = os.getenv("GEMINI_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_TOKENS)).strip()

    try:
        max_tokens = int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            "GEMINI_MAX_OUTPUT_TOKENS must be a positive integer."
        ) from exc

    if max_tokens < 256:
        raise ConfigurationError(
            "GEMINI_MAX_OUTPUT_TOKENS must be at least 256."
        )

    return max_tokens


def _get_models() -> List[str]:
    primary = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    raw_fallbacks = os.getenv(
        "GEMINI_FALLBACK_MODELS",
        ",".join(DEFAULT_FALLBACK_MODELS),
    ).strip()

    models: List[str] = [primary]
    for model in raw_fallbacks.split(","):
        model = model.strip()
        if model and model not in models:
            models.append(model)

    return models


def _api_url(model: str) -> str:
    return (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )


def _uses_thinking_budget(model: str) -> bool:
    return any(tag in model for tag in ("2.5", "3."))


def _clean_json_text(content: str) -> str:
    text = content.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text.strip()


# ==============================
# Gemini Client
# ==============================

class GeminiClient:
    """
    Client for communicating with Google Gemini.
    """

    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        max_tokens: int | None = None,
    ) -> None:

        self.timeout = timeout
        self.max_tokens = (
            max_tokens if max_tokens is not None else _get_max_tokens()
        )
        self.api_key = _get_api_key()
        self.models = _get_models()

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    def analyze(self, client_requirement: str) -> Dict[str, Any]:
        """
        Analyze client requirements using Gemini.
        """

        payload = self._build_payload(client_requirement)
        errors: List[str] = []
        last_error: AIEngineError | None = None

        for model in self.models:
            payload["generationConfig"] = self._generation_config(model)
            for attempt in range(JSON_PARSE_RETRIES):
                try:
                    response = self._post(payload, model)
                    content = self._extract_content(response)
                    return self._parse_json(content)
                except InvalidJSONError as exc:
                    last_error = exc
                    errors.append(f"{model} (attempt {attempt + 1}): {exc}")
                    if attempt < JSON_PARSE_RETRIES - 1:
                        time.sleep(RETRY_BACKOFF_SECONDS)
                        continue
                except RateLimitError as exc:
                    last_error = exc
                    errors.append(f"{model}: {exc}")
                    break
                except APIError as exc:
                    last_error = exc
                    errors.append(f"{model}: {exc}")
                    if not self._is_transient_error(exc):
                        raise
                    break

        if isinstance(last_error, RateLimitError):
            raise last_error

        if isinstance(last_error, APIError) and errors:
            raise APIError(
                "Gemini is temporarily busy. Wait a minute and try again.\n"
                + "\n".join(errors)
            )

        raise InvalidJSONError(
            "Model response is not valid JSON. Try again with a shorter requirement "
            "or increase GEMINI_MAX_OUTPUT_TOKENS in .env.\n"
            + "\n".join(errors)
        )

    def _build_payload(self, requirement: str) -> Dict[str, Any]:

        prompt = (
            get_system_prompt()
            + "\n\n"
            + build_user_prompt(requirement)
            + "\n\n"
            + "Return ONLY valid JSON. Do not include markdown, explanations, or code fences."
        )

        return {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ],
        }

    def _generation_config(self, model: str) -> Dict[str, Any]:
        config: Dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": self.max_tokens,
            "responseMimeType": "application/json",
        }

        if _uses_thinking_budget(model):
            config["thinkingConfig"] = {"thinkingBudget": 0}

        return config

    def _post(self, payload: Dict[str, Any], model: str) -> Response:
        url = _api_url(model)
        last_response: Response | None = None

        for attempt in range(MAX_RETRIES):
            try:
                response = requests.post(
                    url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except Timeout as exc:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
                    continue
                raise APIError("Request timed out.") from exc
            except RequestException as exc:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
                    continue
                raise APIError(f"Network error: {exc}") from exc

            last_response = response

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
                    continue

            break

        if last_response is None:
            raise APIError("No response received from Gemini.")

        response = last_response

        if response.status_code == 429:
            raise RateLimitError(
                "Gemini rate limit exceeded. Please try again later."
            )

        if not response.ok:
            raise APIError(
                f"Gemini API Error ({response.status_code}): {response.text}"
            )

        return response

    @staticmethod
    def _is_transient_error(exc: APIError) -> bool:
        message = str(exc)
        return any(
            f"({code})" in message for code in RETRYABLE_STATUS_CODES
        )

    @staticmethod
    def _extract_content(response: Response) -> str:

        try:
            data = response.json()
        except ValueError as exc:
            raise InvalidResponseError(
                "Gemini did not return valid JSON."
            ) from exc

        try:
            candidate = data["candidates"][0]
            finish_reason = candidate.get("finishReason", "")
            if finish_reason == "MAX_TOKENS":
                raise InvalidJSONError(
                    "Response was truncated before JSON completed."
                )

            return candidate["content"]["parts"][0]["text"]

        except InvalidJSONError:
            raise
        except (KeyError, IndexError, TypeError) as exc:
            raise InvalidResponseError(
                "Unexpected Gemini response structure."
            ) from exc

    @staticmethod
    def _parse_json(content: str) -> Dict[str, Any]:
        cleaned = _clean_json_text(content)

        try:
            parsed = json.loads(cleaned)

        except json.JSONDecodeError as exc:
            raise InvalidJSONError(
                "Model response is not valid JSON."
            ) from exc

        if not isinstance(parsed, dict):
            raise InvalidJSONError(
                "Expected a JSON object."
            )

        return parsed


# ==============================
# Convenience Function
# ==============================

def analyze_requirement(requirement: str) -> Dict[str, Any]:
    """
    Convenience function for requirement analysis.
    """

    client = GeminiClient()

    return client.analyze(requirement)