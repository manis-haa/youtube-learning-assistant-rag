"""Local Ollama client utilities."""

import json

import requests

from src.config import OLLAMA_MODEL


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_MODEL = OLLAMA_MODEL


class OllamaError(Exception):
    """Raised when Ollama is unavailable or cannot generate a response."""


def is_ollama_available() -> bool:
    """Return True when the local Ollama server is reachable."""
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=3)
        return response.ok
    except requests.RequestException:
        return False


def generate_with_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Generate text with a local Ollama model."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise OllamaError("Ollama is not available. Start Ollama and try again.") from exc

    data = response.json()
    text = data.get("response", "").strip()
    if not text:
        raise OllamaError("Ollama returned an empty response.")

    return text


def generate_json_with_ollama(prompt: str, model: str = DEFAULT_MODEL):
    """Generate and parse JSON from Ollama."""
    text = generate_with_ollama(prompt, model=model)
    start = text.find("[")
    end = text.rfind("]")

    if start == -1 or end == -1 or end <= start:
        raise OllamaError("Ollama did not return a JSON list.")

    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise OllamaError("Ollama returned invalid JSON.") from exc
