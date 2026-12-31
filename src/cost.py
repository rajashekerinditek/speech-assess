"""Audio duration and estimated Sarvam STT cost."""

from __future__ import annotations

import wave
from pathlib import Path

# Sarvam pay-as-you-go STT, excluding diarization: INR 0.49/minute.
RATE_INR_PER_HOUR = 0.49 * 60
MAX_DURATION_SECONDS = 7 * 60


def audio_duration_seconds(audio_path: str | Path) -> float | None:
    """Return duration in seconds, or None if it cannot be read."""
    path = Path(audio_path)
    suffix = path.suffix.lower()

    if suffix == ".wav":
        try:
            with wave.open(str(path), "rb") as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                if rate:
                    return frames / float(rate)
        except Exception:
            pass

    try:
        from mutagen import File as MutagenFile

        audio = MutagenFile(str(path))
        if audio is not None and getattr(audio, "info", None) is not None:
            length = getattr(audio.info, "length", None)
            if length:
                return float(length)
    except Exception:
        pass

    return None


def estimate_cost_inr(duration_seconds: float | None) -> float | None:
    """Estimated cost using Sarvam pay-as-you-go STT rate, billed by audio duration."""
    if duration_seconds is None:
        return None
    hours = max(duration_seconds, 0.0) / 3600.0
    return round(hours * RATE_INR_PER_HOUR, 4)


def format_duration(duration_seconds: float | None) -> str:
    if duration_seconds is None:
        return "unknown"
    total = int(round(duration_seconds))
    minutes, seconds = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:d}:{seconds:02d}"


def format_cost(cost_inr: float | None) -> str:
    if cost_inr is None:
        return "unknown"
    return f"Rs {cost_inr:.4f}"
