"""Offline integration tests: no API keys or real provider calls required."""

import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import httpx

from src import stt_whisper
from src.evaluate import SARVAM, WHISPER, TURBO, estimated_cost, evaluate_file
from src.stt_sarvam import TranscriptionError


class WhisperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "clip.wav"
        self.path.write_bytes(b"mock audio")
        cache = patch.object(stt_whisper, "CACHE_DIR", Path(self.tmp.name) / "cache")
        cache.start()
        self.addCleanup(cache.stop)
        env = patch.dict(os.environ, {"GROQ_API_KEY": "fake-test-only"})
        env.start()
        self.addCleanup(env.stop)
        dotenv = patch.object(stt_whisper, "load_dotenv")
        dotenv.start()
        self.addCleanup(dotenv.stop)

    def test_request_and_isolated_model_cache(self):
        requests = []

        def handle(request):
            requests.append(request)
            self.assertEqual(str(request.url), stt_whisper.TRANSCRIPTION_URL)
            self.assertEqual(request.headers["authorization"], "Bearer fake-test-only")
            self.assertEqual(request.method, "POST")
            body = request.read()
            self.assertIn(b"mock audio", body)
            self.assertIn(b'name="language"\r\n\r\nen', body)
            self.assertIn(b'name="temperature"\r\n\r\n0', body)
            self.assertIn(b'name="response_format"\r\n\r\njson', body)
            self.assertNotIn(b'name="prompt"', body)
            model = TURBO if TURBO.encode() in body else WHISPER
            return httpx.Response(200, json={"text": model})

        def client():
            return httpx.Client(transport=httpx.MockTransport(handle))

        with patch.object(stt_whisper, "_http_client", side_effect=client):
            self.assertEqual(stt_whisper.transcribe(self.path, WHISPER), WHISPER)
            self.assertEqual(stt_whisper.transcribe(self.path, WHISPER), WHISPER)
            self.assertTrue(stt_whisper.is_cached(self.path, WHISPER))
            self.assertFalse(stt_whisper.is_cached(self.path, TURBO))
            self.assertEqual(stt_whisper.transcribe(self.path, TURBO), TURBO)
            self.assertEqual(stt_whisper.transcribe(self.path, WHISPER, force=True), WHISPER)
        self.assertEqual(len(requests), 3)
        self.assertTrue(stt_whisper.is_cached(self.path, TURBO))

    def test_missing_key(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(TranscriptionError, "GROQ_API_KEY"):
                stt_whisper.transcribe(self.path)

    def test_http_error_does_not_cache(self):
        def client():
            return httpx.Client(transport=httpx.MockTransport(
                lambda request: httpx.Response(429, json={"error": {"message": "limit"}})
            ))

        with patch.object(stt_whisper, "_http_client", side_effect=client):
            with self.assertRaisesRegex(TranscriptionError, "rate limit"):
                stt_whisper.transcribe(self.path)
        self.assertFalse(stt_whisper.is_cached(self.path))

    def test_invalid_response_does_not_cache(self):
        def client():
            return httpx.Client(transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"unexpected": 1})
            ))
        with patch.object(stt_whisper, "_http_client", side_effect=client):
            with self.assertRaisesRegex(TranscriptionError, "transcript text"):
                stt_whisper.transcribe(self.path)
        self.assertFalse(stt_whisper.is_cached(self.path))

    def test_file_size(self):
        with self.path.open("wb") as handle:
            handle.truncate(stt_whisper.MAX_FILE_BYTES + 1)
        with patch.object(stt_whisper, "_http_client") as client:
            with self.assertRaisesRegex(TranscriptionError, "25 MB"):
                stt_whisper.transcribe(self.path)
            client.assert_not_called()


class EvaluationTests(unittest.TestCase):
    def test_same_audio_scoring_and_independent_errors(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reading.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\0\0" * 16000)

            def whisper(audio_path, model, force):
                self.assertEqual(audio_path, path)
                self.assertTrue(force)
                if model == TURBO:
                    raise TranscriptionError("Groq rate limit")
                return "They prayed at the temple"

            with (
                patch("src.evaluate.stt_sarvam.transcribe", return_value="They prayed in the temple") as sarvam,
                patch("src.evaluate.stt_whisper.transcribe", side_effect=whisper),
            ):
                result = evaluate_file(path, "They prayed in the temple", 85,
                                       (SARVAM, WHISPER, TURBO), force=True)
            sarvam.assert_called_once_with(str(path), force=True)
            entries = result["evaluations"]
            self.assertEqual(result["duration"], 1.0)
            self.assertEqual(entries[0]["result"]["accuracy_percent"], 100)
            self.assertEqual(entries[1]["result"]["accuracy_percent"], 80)
            self.assertEqual(entries[1]["result"]["recommendation"], "REDO")
            self.assertEqual(entries[2]["error"], "Groq rate limit")
            self.assertIsNone(entries[2]["result"])

    def test_sarvam_failure_does_not_prevent_whisper(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reading.wav"
            path.write_bytes(b"test")
            with (
                patch("src.evaluate.stt_sarvam.transcribe", side_effect=TranscriptionError("Sarvam failed")),
                patch("src.evaluate.stt_whisper.transcribe", return_value="Hello world"),
            ):
                result = evaluate_file(path, "Hello world", 85, (SARVAM, WHISPER), force=True)["evaluations"]
            self.assertEqual(result[0]["error"], "Sarvam failed")
            self.assertEqual(result[1]["result"]["accuracy_percent"], 100)

    def test_cost_estimates(self):
        self.assertEqual(estimated_cost(SARVAM, 3600, False, 85)["cost_inr"], 29.4)
        self.assertEqual(estimated_cost(WHISPER, 3600, False, 85)["cost_inr"], 9.435)
        self.assertEqual(estimated_cost(TURBO, 3600, False, 85)["cost_usd"], .04)
        self.assertEqual(estimated_cost(WHISPER, 1, False, 85),
                         estimated_cost(WHISPER, 10, False, 85))
        self.assertEqual(estimated_cost(WHISPER, 10, True, 85)["cost_inr"], 0)
        self.assertIsNone(estimated_cost(WHISPER, None, False, 85)["cost_inr"])

    def test_overlong_audio_rejected_before_api_calls(self):
        with patch("src.evaluate.audio_duration_seconds", return_value=421), \
             patch("src.evaluate.stt_sarvam.transcribe") as sarvam, \
             patch("src.evaluate.stt_whisper.transcribe") as whisper:
            with self.assertRaisesRegex(TranscriptionError, "Maximum allowed"):
                evaluate_file(Path("audio.wav"), "example", 85)
            sarvam.assert_not_called()
            whisper.assert_not_called()


if __name__ == "__main__":
    unittest.main()
