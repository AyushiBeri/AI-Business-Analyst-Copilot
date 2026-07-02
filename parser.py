"""
parser.py

Utilities for extracting and parsing JSON responses returned by
OpenRouter-compatible chat models.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict


class ParserError(Exception):
    """Base exception for parser errors."""


class EmptyResponseError(ParserError):
    """Raised when the response is empty."""


class JSONNotFoundError(ParserError):
    """Raised when no JSON object can be found."""


class InvalidJSONError(ParserError):
    """Raised when extracted JSON is invalid."""


def parse_response(raw_response: str) -> Dict[str, Any]:
    """
    Parse a raw LLM response and return a Python dictionary.

    Parameters
    ----------
    raw_response : str
        Raw text returned by the language model.

    Returns
    -------
    Dict[str, Any]
        Parsed JSON object.

    Raises
    ------
    EmptyResponseError
        If the response is empty.
    JSONNotFoundError
        If no JSON object can be extracted.
    InvalidJSONError
        If the extracted JSON is invalid or is not a JSON object.
    """

    if not raw_response or not raw_response.strip():
        raise EmptyResponseError("The response is empty.")

    json_text = _extract_json(raw_response)

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise InvalidJSONError("Invalid JSON received from the model.") from exc

    if not isinstance(parsed, dict):
        raise InvalidJSONError("Expected a JSON object.")

    return parsed


def _extract_json(text: str) -> str:
    """
    Extract the first JSON object from a model response.

    Supports:
    - Pure JSON
    - JSON inside Markdown code blocks
    - JSON surrounded by explanatory text
    """

    text = text.strip()

    # Markdown ```json ... ```
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL,
    )

    if fenced:
        return fenced.group(1)

    # Entire response is JSON
    if text.startswith("{") and text.endswith("}"):
        return text

    # Extract first balanced JSON object
    start = text.find("{")

    if start == -1:
        raise JSONNotFoundError("No JSON object found in the response.")

    depth = 0

    for index in range(start, len(text)):
        char = text[index]

        if char == "{":
            depth += 1

        elif char == "}":
            depth -= 1

            if depth == 0:
                return text[start:index + 1]

    raise JSONNotFoundError("Incomplete JSON object found in the response.")