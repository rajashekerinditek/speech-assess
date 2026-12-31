"""Sarvam AI Batch speech-to-text. transcribe(audio_path) -> text."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import ssl
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache" / "transcripts"

MODEL = "saaras:v4"
MODE = "verbatim"
LANGUAGE_CODE = "en-IN"
POLL_INTERVAL = 10
JOB_TIMEOUT = 1800
MAX_RETRIES = 5
RETRY_STATUSES = {429, 500, 502, 503}


class TranscriptionError(Exception):
    """User-facing transcription failure."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _file_hash(audio_path: Path) -> str:
    digest = hashlib.sha256()
    with audio_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_path(file_hash: str) -> Path:
    return CACHE_DIR / f"{file_hash}.txt"


def _read_cache(file_hash: str) -> str | None:
    path = _cache_path(file_hash)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _write_cache(file_hash: str, transcript: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(file_hash).write_text(transcript, encoding="utf-8")


def is_cached(audio_path: str | Path) -> bool:
    path = Path(audio_path)
    if not path.is_file():
        return False
    return _cache_path(_file_hash(path)).is_file()


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    return None


def _error_body(exc: BaseException) -> dict:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        return body
    if isinstance(body, (bytes, str)):
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _error_code(exc: BaseException) -> str:
    body = _error_body(exc)
    error = body.get("error", body)
    if isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, str):
            return code
    return ""


def _api_message(exc: BaseException) -> str:
    body = _error_body(exc)
    error = body.get("error", body)
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    text = str(exc).strip()
    return text


def _friendly_error(exc: BaseException) -> TranscriptionError:
    status = _status_code(exc)
    code = _error_code(exc)
    detail = _api_message(exc)

    if status == 400:
        return TranscriptionError(
            "The audio file was rejected (HTTP 400). Check that it is a valid "
            "wav, mp3, m4a, mp4, or webm recording and try again."
            + (f" Details: {detail}" if detail else ""),
            status_code=400,
        )
    if status == 402:
        return TranscriptionError(
            "Sarvam credits are exhausted (HTTP 402). Add credits in the Sarvam "
            "dashboard, then retry. Retrying now will not help.",
            status_code=402,
        )
    if status == 403:
        return TranscriptionError(
            "The Sarvam API key is missing or invalid (HTTP 403). Set "
            "SARVAM_API_KEY in your .env file.",
            status_code=403,
        )
    if status == 429 and code == "seat_budget_exhausted_error":
        return TranscriptionError(
            "This Sarvam seat has used its spend budget (HTTP 429). Top up or "
            "raise the budget; waiting will not help.",
            status_code=429,
        )
    if status == 429:
        return TranscriptionError(
            "Sarvam rate-limited the request (HTTP 429). Wait a moment and try again.",
            status_code=429,
        )
    if status == 503:
        return TranscriptionError(
            "Sarvam is temporarily unavailable (HTTP 503). Try again shortly.",
            status_code=503,
        )
    if isinstance(exc, TimeoutError):
        return TranscriptionError(
            "Transcription timed out before Sarvam finished the job. Try again."
        )
    if "CERTIFICATE_VERIFY_FAILED" in str(exc):
        return TranscriptionError(
            "Could not verify the secure connection to Sarvam. "
            "This PC is using a local HTTPS scanner or proxy certificate. "
            "Restart the app after the SSL fix, then try again."
        )
    if status:
        return TranscriptionError(
            f"Sarvam request failed (HTTP {status})."
            + (f" Details: {detail}" if detail else ""),
            status_code=status,
        )
    return TranscriptionError(
        "Transcription failed. " + (detail or "Please try again.")
    )


def _should_retry(exc: BaseException) -> bool:
    status = _status_code(exc)
    if status not in RETRY_STATUSES:
        return False
    if status == 429 and _error_code(exc) == "seat_budget_exhausted_error":
        return False
    return True


def _read_transcript_from_dir(output_dir: Path) -> str:
    json_files = sorted(output_dir.rglob("*.json"))
    if not json_files:
        raise TranscriptionError(
            "Sarvam finished the job but no transcript JSON was downloaded."
        )
    for json_file in json_files:
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TranscriptionError(
                "Could not read the transcript JSON returned by Sarvam."
            ) from exc
        if isinstance(payload, dict) and "transcript" in payload:
            transcript = payload.get("transcript")
            if transcript is None:
                return ""
            return str(transcript)
    raise TranscriptionError(
        "The downloaded Sarvam JSON did not contain a transcript field."
    )


def _http_client():
    """Use the OS certificate store so local HTTPS scanners can be trusted."""
    import httpx

    return httpx.Client(
        timeout=httpx.Timeout(300.0, connect=30.0),
        verify=ssl.create_default_context(),
        follow_redirects=True,
    )


def _run_batch_job(audio_path: Path, api_key: str) -> str:
    from sarvamai import SarvamAI

    with _http_client() as http_client:
        client = SarvamAI(api_subscription_key=api_key, httpx_client=http_client)
        job = client.speech_to_text_job.create_job(
            model=MODEL,
            mode=MODE,
            language_code=LANGUAGE_CODE,
        )
        job.upload_files(file_paths=[str(audio_path)], timeout=300)
        job.start()
        job.wait_until_complete(poll_interval=POLL_INTERVAL, timeout=JOB_TIMEOUT)

        if hasattr(job, "is_failed") and job.is_failed():
            raise TranscriptionError("Sarvam reported that the transcription job failed.")

        if hasattr(job, "get_file_results"):
            results = job.get_file_results() or {}
            failed = results.get("failed") or []
            if failed:
                first = failed[0] if isinstance(failed[0], dict) else {}
                reason = first.get("error_message") or "unknown error"
                raise TranscriptionError(f"Sarvam could not transcribe this file: {reason}")

        output_dir = Path(tempfile.mkdtemp(prefix="sarvam_stt_"))
        try:
            job.download_outputs(output_dir=str(output_dir))
            return _read_transcript_from_dir(output_dir)
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)


def transcribe(audio_path: str, *, force: bool = False) -> str:
    """Transcribe an audio file with Sarvam Batch STT. Returns transcript text."""
    load_dotenv(PROJECT_ROOT / ".env")

    path = Path(audio_path)
    if not path.is_file():
        raise TranscriptionError(f"Audio file not found: {path.name}")

    file_hash = _file_hash(path)
    cached = None if force else _read_cache(file_hash)
    if cached is not None:
        logger.info("Using cached transcript for hash %s", file_hash[:12])
        return cached

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key or api_key == "your_sarvam_api_key_here":
        raise TranscriptionError(
            "SARVAM_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    delay = 1.0
    last_error: BaseException | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "Starting Sarvam batch STT job (attempt %s/%s) for %s",
                attempt,
                MAX_RETRIES,
                path.name,
            )
            transcript = _run_batch_job(path, api_key)
            _write_cache(file_hash, transcript)
            return transcript
        except TranscriptionError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface a clear message, never crash
            last_error = exc
            if _should_retry(exc) and attempt < MAX_RETRIES:
                logger.warning(
                    "Sarvam STT HTTP %s; retrying in %.1fs",
                    _status_code(exc),
                    delay,
                )
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            raise _friendly_error(exc) from exc

    raise _friendly_error(last_error or RuntimeError("Transcription failed."))
