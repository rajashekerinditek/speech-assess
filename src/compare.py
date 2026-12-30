"""Compare a transcript with the original passage. No LLM."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

FILLERS = {"um", "uh"}
DEFAULT_PASS_THRESHOLD = 85.0
CONFIDENCE_BAND = 5.0
VERY_SHORT_RATIO = 0.3
VERY_SHORT_MIN_WORDS = 3


def normalize_words(text: str) -> list[str]:
    """Lowercase, drop punctuation, collapse spaces, ignore um/uh."""
    if not text:
        return []
    lowered = text.lower()
    no_punct = re.sub(r"[^\w\s]", "", lowered, flags=re.UNICODE)
    words = no_punct.split()
    return [word for word in words if word not in FILLERS]


def _display_tokens(passage: str) -> list[tuple[str, str | None]]:
    """Keep original spacing tokens, plus the scored word (or None)."""
    tokens: list[tuple[str, str | None]] = []
    for raw in passage.split():
        scored = normalize_words(raw)
        tokens.append((raw, scored[0] if scored else None))
    return tokens


def _align(passage_words: list[str], transcript_words: list[str]) -> list[dict]:
    """Word-level alignment. Positions are 1-based in the passage."""
    matcher = SequenceMatcher(a=passage_words, b=transcript_words, autojunk=False)
    mistakes: list[dict] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        ref_slice = passage_words[i1:i2]
        hyp_slice = transcript_words[j1:j2]
        if tag == "replace":
            paired = min(len(ref_slice), len(hyp_slice))
            for offset in range(paired):
                expected = ref_slice[offset]
                got = hyp_slice[offset]
                if expected != got:
                    mistakes.append(
                        {
                            "type": "wrong",
                            "expected": expected,
                            "got": got,
                            "position": i1 + offset + 1,
                        }
                    )
            for offset in range(paired, len(ref_slice)):
                mistakes.append(
                    {
                        "type": "missed",
                        "expected": ref_slice[offset],
                        "got": "",
                        "position": i1 + offset + 1,
                    }
                )
            extra_at = i1 + paired
            for offset in range(paired, len(hyp_slice)):
                mistakes.append(
                    {
                        "type": "extra",
                        "expected": "",
                        "got": hyp_slice[offset],
                        "position": extra_at,
                    }
                )
        elif tag == "delete":
            for offset, expected in enumerate(ref_slice):
                mistakes.append(
                    {
                        "type": "missed",
                        "expected": expected,
                        "got": "",
                        "position": i1 + offset + 1,
                    }
                )
        elif tag == "insert":
            for got in hyp_slice:
                mistakes.append(
                    {
                        "type": "extra",
                        "expected": "",
                        "got": got,
                        "position": i1,
                    }
                )
    return mistakes


def _highlight_tokens(passage: str, mistakes: list[dict]) -> list[dict]:
    """Map mistakes back onto original passage tokens for display."""
    tokens = _display_tokens(passage)
    status_by_pos: dict[int, str] = {}
    scored_index = 0
    pos_for_token: list[int | None] = []
    for _raw, scored in tokens:
        if scored is None:
            pos_for_token.append(None)
            continue
        scored_index += 1
        pos_for_token.append(scored_index)

    for mistake in mistakes:
        if mistake["type"] in {"wrong", "missed"}:
            status_by_pos[mistake["position"]] = mistake["type"]

    highlighted = []
    for (raw, _scored), pos in zip(tokens, pos_for_token):
        status = status_by_pos.get(pos, "ok") if pos is not None else "ok"
        highlighted.append({"text": raw, "status": status})
    return highlighted


def _is_very_short(passage_words: list[str], transcript_words: list[str]) -> bool:
    if not transcript_words:
        return True
    if len(transcript_words) < VERY_SHORT_MIN_WORDS:
        return True
    if passage_words and len(transcript_words) < VERY_SHORT_RATIO * len(passage_words):
        return True
    return False


def compare_reading(
    passage: str,
    transcript: str,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict:
    """Score a read-aloud transcript against the passage."""
    passage_words = normalize_words(passage)
    transcript_words = normalize_words(transcript)
    mistakes = _align(passage_words, transcript_words)

    passage_count = len(passage_words)
    missed_count = sum(1 for item in mistakes if item["type"] == "missed")
    wrong_count = sum(1 for item in mistakes if item["type"] == "wrong")
    correct_count = max(passage_count - missed_count - wrong_count, 0)

    if passage_count == 0:
        accuracy = 0.0
        completeness = 0.0
    else:
        accuracy = round(correct_count / passage_count * 100, 2)
        completeness = round((passage_count - missed_count) / passage_count * 100, 2)

    recommendation = "APPROVE" if accuracy >= pass_threshold else "REDO"
    near_threshold = abs(accuracy - pass_threshold) <= CONFIDENCE_BAND
    low_confidence = near_threshold or _is_very_short(passage_words, transcript_words)
    confidence = "LOW" if low_confidence else "HIGH"

    return {
        "accuracy_percent": accuracy,
        "completeness_percent": completeness,
        "mistakes": mistakes,
        "recommendation": recommendation,
        "confidence": confidence,
        "passage_word_count": passage_count,
        "transcript_word_count": len(transcript_words),
        "correct_word_count": correct_count,
        "highlighted_passage": _highlight_tokens(passage, mistakes),
        "pass_threshold": pass_threshold,
    }
