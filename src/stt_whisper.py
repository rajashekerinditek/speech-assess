"""OpenAI Whisper via Groq's audio transcriptions API (no passage prompt)."""

from __future__ import annotations

import hashlib
import os
import ssl
from pathlib import Path

import httpx
from dotenv import load_dotenv

from src.stt_sarvam import TranscriptionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache" / "transcripts" / "groq"
TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"
MODELS = ("whisper-large-v3", MODEL)
LANGUAGE = "en"
MAX_FILE_BYTES = 25_000_000


def _cache_path(audio_path: Path, model: str) -> Path:
    # Include the model and configuration, not just the audio hash.
    digest = hashlib.sha256()
    digest.update(f"groq:{model}:{LANGUAGE}:temperature=0:no-prompt:v1\0".encode())
    with audio_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return CACHE_DIR / model / f"{digest.hexdigest()}.txt"


def is_cached(audio_path: str | Path, model: str = MODEL) -> bool:
    path = Path(audio_path)
    return model in MODELS and path.is_file() and _cache_path(path, model).is_file()


def _http_client() -> httpx.Client:
    return httpx.Client(
        verify=ssl.create_default_context(),
        timeout=httpx.Timeout(300, connect=30),
    )


def _friendly_http_error(response: httpx.Response) -> TranscriptionError:
    status = response.status_code
    messages = {
        400: "Groq rejected the recording or request. Check the audio format and model.",
        401: "Groq API key is invalid. Check GROQ_API_KEY in .env.",
        402: "Groq payment or credits are required. Check your Groq account.",
        403: "Groq denied access. Check GROQ_API_KEY and model access.",
        413: "Groq rejected the audio size. Upload a recording under 25 MB.",
        429: "Groq rate limit reached. Wait and retry, or check your account limits.",
    }
    fallback = "Groq is temporarily unavailable. Try again later." if status >= 500 else "Groq transcription failed."
    return TranscriptionError(f"{messages.get(status, fallback)} (HTTP {status})", status_code=status)


def transcribe(audio_path: str | Path, model: str = MODEL, *, force: bool = False) -> str:
    """Transcribe English learner audio; never send its reference passage."""
    if model not in MODELS:
        raise TranscriptionError("Unsupported Whisper model.")
    path = Path(audio_path)
    if not path.is_file():
        raise TranscriptionError(f"Audio file not found: {path.name}")
    cache = _cache_path(path, model)
    if not force and cache.is_file():
        return cache.read_text(encoding="utf-8")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise TranscriptionError("Whisper direct uploads are limited to 25 MB. Use a smaller recording.")
    if path.stat().st_size == 0:
        raise TranscriptionError("The audio file is empty.")

    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise TranscriptionError("GROQ_API_KEY is not set. Add your Groq API key to .env.")

    # No prompt, translation, or post-processing: compare the returned transcript as-is.
    try:
        with _http_client() as client, path.open("rb") as audio:
            response = client.post(
                TRANSCRIPTION_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": model,
                    "language": LANGUAGE,
                    "temperature": "0",
                    "response_format": "json",
                },
                files={"file": (path.name, audio)},
            )
    except httpx.TimeoutException as exc:
        raise TranscriptionError("Groq transcription timed out. Check your dashboard before retrying.") from exc
    except httpx.RequestError as exc:
        raise TranscriptionError("Could not connect securely to Groq. Check your connection and retry.") from exc

    if not response.is_success:
        raise _friendly_http_error(response)
    try:
        payload = response.json()
    except ValueError as exc:
        raise TranscriptionError("Groq returned an invalid transcription response.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise TranscriptionError("Groq response did not contain transcript text.")
    transcript = payload["text"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(transcript, encoding="utf-8")
    return transcript
