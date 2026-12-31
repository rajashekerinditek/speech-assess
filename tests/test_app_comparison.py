"""Streamlit smoke tests of comparison screens with synthetic results, not live STT."""

import io
import wave
from pathlib import Path
from unittest.mock import patch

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
    assert [tab.label for tab in app.tabs] == ["Evaluate", "Metrics & pricing"]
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


def test_cancel_and_rerecord_discards_take_without_api_calls():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    passage = app.selectbox[0].options[1]
    app.selectbox[0].set_value(passage).run()
    old_key = app.audio_input[0].key
    with patch("src.evaluate.evaluate_file") as evaluate:
        app.audio_input[0].upload("take.wav", make_wav()).run()
        assert not app.exception
        assert any(b.label == "Cancel / re-record" for b in app.button)
        # The short recording's confirmation must not survive a discarded take.
        next(c for c in app.checkbox if "confirm" in c.label.lower()).check().run()
        next(b for b in app.button if b.label == "Cancel / re-record").click().run()
        assert not app.exception
        evaluate.assert_not_called()
        assert app.audio_input[0].key != old_key
        assert app.audio_input[0].value is None
        assert app.selectbox[0].value == passage
        assert not any(b.label == "Evaluate" for b in app.button)
        app.audio_input[0].upload("second.wav", make_wav()).run()
        assert not app.exception
        assert not next(c for c in app.checkbox if "confirm" in c.label.lower()).value
        evaluate.assert_not_called()


def test_metrics_and_pricing_guide_accessible_without_models():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    assert not app.exception
    assert any(h.value == "Assessment methodology" for h in app.header)
    assert any(m.label == "Accuracy (3 ÷ 5)" and m.value == "60%" for m in app.metric)
    assert any(m.label == "Completeness (4 ÷ 5)" and m.value == "80%" for m in app.metric)
    assert any("₹0.4900" in m.value for m in app.markdown)
    assert not any("batch test" in b.label.lower() for b in app.button)
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert any(h.value == "Assessment methodology" for h in app.header)
    next(n for n in app.number_input if n.label == "Audio duration (seconds)").set_value(120).run()
    assert not app.exception
    assert any("₹0.9800" in m.value for m in app.markdown)


def test_long_read_aloud_passage_has_compact_scroll_panel():
    """The whole reference remains accessible without expanding the page."""
    import json

    passage = ("The students <read> their books & took notes.\n\n" * 75).strip()
    long_passage_data = json.dumps([{"id": "p1", "title": "Long text", "text": passage}])
    original_read_text = Path.read_text

    def read_test_passage(path, *args, **kwargs):
        if path.name == "passages.json":
            return long_passage_data
        return original_read_text(path, *args, **kwargs)

    with patch.object(Path, "read_text", read_test_passage):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=15).run()
    assert not app.exception
    panel = next(m.value for m in app.markdown if 'aria-label="Read-aloud passage"' in m.value)
    assert "max-height:180px" in panel
    assert "overflow-y:auto" in panel
    assert "font-size:1rem" in panel
    assert "white-space:pre-wrap" in panel
    assert panel.count("&lt;read&gt;") == 75
    assert panel.count("&amp;") == 75
    assert panel.count("&#10;") == 148
    assert app.audio_input[0].key == "record_audio_0"
