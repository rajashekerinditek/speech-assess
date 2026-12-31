"""Streamlit smoke tests of comparison screens with synthetic results, not live STT."""

import io
import wave
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.evaluate import SARVAM, WHISPER, TURBO


def make_wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 16000)
    return buf.getvalue()


def entry(engine, transcript, error="", cached=False):
    return {"engine": engine, "transcript": transcript, "error": error,
            "cached": cached, "elapsed": 2.5}


def test_default_comparison_and_missing_audio():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    assert not app.exception
    assert app.multiselect[0].value == [SARVAM, WHISPER, TURBO]
    assert [tab.label for tab in app.tabs] == ["Evaluate", "Batch test"]
    app.radio[0].set_value("Upload file").run()
    assert not app.exception
    app.text_area[0].set_value("They prayed in the temple").run()
    next(b for b in app.button if b.label == "Evaluate recording").click().run()
    assert not app.exception
    assert any("upload a learner recording" in e.value for e in app.error)


def test_render_comparison_and_threshold_rescore():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    app.session_state["record_eval"] = {
        "passage": "They prayed in the temple", "audio_bytes": make_wav(),
        "audio_type": "audio/wav", "duration": 1,
        "evaluations": [
            entry(SARVAM, "They prayed in the temple", cached=True),
            entry(WHISPER, "They prayed at the temple"),
            entry(TURBO, "", error="Rate limit"),
        ],
    }
    app.run()
    assert not app.exception
    result = app.dataframe[0].value
    assert list(result["Accuracy (%)"][:2]) == [100, 80]
    assert list(result["Recommendation"]) == ["APPROVE", "REDO", "ERROR"]
    assert any("Rate limit" in e.value for e in app.error)
    app.slider[0].set_value(75).run()
    assert not app.exception
    assert list(app.dataframe[0].value["Recommendation"]) == ["APPROVE", "APPROVE", "ERROR"]


def test_batch_compares_matched_samples_and_excludes_cache_latency():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    passage = "They prayed in the temple"

    def row(sample, engine, transcript, **kwargs):
        return {**entry(engine, transcript, **kwargs), "sample_id": sample,
                "file_name": f"sample{sample}.wav", "passage_id": "p1",
                "mentor_decision": "APPROVE", "passage": passage, "duration": 10}

    app.session_state["batch_results"] = [
        row(1, SARVAM, passage, cached=True),
        row(1, WHISPER, "They prayed at the temple"),
        row(2, SARVAM, "They prayed"),
        row(2, WHISPER, "", error="Missing key"),
    ]
    app.run()
    assert not app.exception
    summary = app.dataframe[0].value
    assert list(summary["Matched samples"]) == [1, 1]
    assert list(summary["Mean accuracy (%)"]) == [100, 80]
    assert list(summary["Successful"]) == [2, 1]
    assert list(summary["Live requests"]) == [1, 1]
    assert list(summary["Mentor agreement (%)"]) == [100, 0]
    assert len(app.dataframe[1].value) == 4
