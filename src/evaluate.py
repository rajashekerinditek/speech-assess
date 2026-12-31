"""Shared read-aloud evaluation for Sarvam and both Groq Whisper models."""

from __future__ import annotations

import time
from pathlib import Path

from src import stt_sarvam, stt_whisper
from src.compare import compare_reading
from src.cost import MAX_DURATION_SECONDS, audio_duration_seconds, format_duration, estimate_cost_inr

SARVAM = "saaras:v4"
WHISPER = "whisper-large-v3"
TURBO = "whisper-large-v3-turbo"
ENGINES = (SARVAM, WHISPER, TURBO)
DEFAULT_ENGINES = ENGINES
LABELS = {
    SARVAM: "Sarvam · saaras:v4",
    WHISPER: "Whisper · Large V3",
    TURBO: "Whisper · Large V3 Turbo",
}
GROQ_USD_PER_HOUR = {WHISPER: 0.111, TURBO: 0.04}
GROQ_MIN_BILLED_SECONDS = 10.0
TranscriptionError = stt_sarvam.TranscriptionError


def estimated_cost(engine: str, duration: float | None, cached: bool, usd_to_inr: float) -> dict:
    """Show comparable INR estimates plus native USD for Groq; not invoices."""
    if cached:
        return {"cost_inr": 0.0, "cost_usd": 0.0 if engine != SARVAM else None}
    if duration is None:
        return {"cost_inr": None, "cost_usd": None}
    if engine == SARVAM:
        return {"cost_inr": estimate_cost_inr(duration), "cost_usd": None}
    cost_usd = max(duration, GROQ_MIN_BILLED_SECONDS) / 3600 * GROQ_USD_PER_HOUR[engine]
    return {"cost_inr": round(cost_usd * usd_to_inr, 4), "cost_usd": round(cost_usd, 6)}


def evaluate_file(
    audio_path: Path,
    passage: str,
    pass_threshold: float,
    engines: tuple[str, ...] = DEFAULT_ENGINES,
    *,
    force: bool = False,
    enforce_max_duration: bool = True,
) -> dict:
    """Evaluate each engine independently using the exact same recording."""
    if not engines or any(engine not in ENGINES for engine in engines):
        raise TranscriptionError("Select at least one supported speech-to-text model.")
    duration = audio_duration_seconds(audio_path)
    if enforce_max_duration and duration is not None and duration > MAX_DURATION_SECONDS:
        raise TranscriptionError(
            f"Recording is {format_duration(duration)} long. Maximum allowed length is 7 minutes."
        )

    results = []
    for engine in dict.fromkeys(engines):
        started = time.perf_counter()
        entry = {"engine": engine, "transcript": "", "result": None, "cached": False, "error": ""}
        try:
            if engine == SARVAM:
                entry["cached"] = not force and stt_sarvam.is_cached(audio_path)
                transcript = stt_sarvam.transcribe(str(audio_path), force=force)
            else:
                entry["cached"] = not force and stt_whisper.is_cached(audio_path, model=engine)
                transcript = stt_whisper.transcribe(audio_path, model=engine, force=force)
            entry["transcript"] = transcript
            entry["result"] = compare_reading(passage, transcript, pass_threshold=pass_threshold)
        except TranscriptionError as exc:
            entry["error"] = str(exc)
        except Exception:
            entry["error"] = "Unexpected error during transcription or scoring. Please retry."
        entry["elapsed"] = time.perf_counter() - started
        results.append(entry)
    return {"duration": duration, "evaluations": results}
