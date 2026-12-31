# Read Aloud AI Evaluation — model comparison POC

## Goal

Preserve the existing Sarvam read-aloud assessment and add OpenAI Whisper via the Groq API. Evaluate identical audio using each selected model and compare results using the same original deterministic scoring.

## Architecture

- Streamlit UI: record or upload one audio file, preview/discard a take, compare models, and view an in-app methodology and pricing guide.
- Sarvam adapter: existing Batch STT, saaras:v4, verbatim, en-IN.
- Whisper adapter: Groq Audio Transcriptions API, whisper-large-v3 or whisper-large-v3-turbo, en, temperature 0, JSON response.
- Shared evaluator: validates duration, dispatches identical audio independently to each model, records errors and elapsed times.
- Shared scoring: src/compare.py, unchanged from the Sarvam POC.
- Costs: published Sarvam pay-as-you-go Rs 0.49/minute (Rs 29.40/hour), Groq published rates converted to INR using user-adjustable illustrative FX; native Groq USD also displayed.
- No reference passage, prompt, translation or LLM scoring is sent to the providers.

```mermaid
flowchart TD
    A[Record or upload audio once] --> B[Shared evaluation]
    B --> S[Sarvam Batch STT]
    B --> W[Groq Whisper V3]
    B --> T[Groq Whisper Turbo]
    S --> C[Local shared scoring]
    W --> C
    T --> C
    P[Original passage retained locally] --> C
    C --> D[Comparison summary and detailed per-model results]
```

All three models are selected by default; deselect any model to compare a subset. The engines execute sequentially. An error from one engine does not block the remaining engines. Caches are separate across providers and Whisper models; the Sarvam legacy cache is retained. Enable fresh requests to compare live processing times. The read-aloud scores are not a substitute for a human transcript or a mentor listening to the actual recording.

## Files

| File | Purpose |
| --- | --- |
| app.py | Model selection, Evaluate and Metrics & pricing tabs, preview/cancel/re-record and side-by-side results |
| src/stt_sarvam.py | Existing Sarvam batch adapter with optional cache bypass |
| src/stt_whisper.py | Groq multipart API adapter with independent caches and error handling |
| src/evaluate.py | Common evaluation orchestration, model metadata, cost estimates |
| src/compare.py | Existing word-level score and alignment logic (unchanged) |
| src/cost.py | Audio duration and updated Sarvam cost utilities |
| src/guide.py | In-app methodology, scoring example, pricing and cost calculator |
| data/passages.json | Existing English sample passages |
| tests/test_compare.py | Original scoring tests |
| tests/test_whisper_comparison.py | Offline Whisper API and common-evaluation tests |
| tests/test_app_comparison.py | Streamlit smoke tests for results and comparison summaries |
| .env.example | Both provider key placeholders |
| requirements.txt | Python dependencies; HTTPX used for Groq direct REST requests |

## Comparison outputs

- Per-model transcript and word-level highlights.
- Accuracy, completeness, recommendation and confidence.
- Wrong, missed and extra words.
- Audio duration, live processing time or cached retrieval time.
- Known estimated cost in INR, plus USD for Groq.

The 85% default pass threshold may be adjusted in the sidebar. Re-scoring uses stored transcripts and does not call either provider. See README.md for setup and TEST_CONTEXT.md for the verification checklist.

The Sarvam adapter still uses its asynchronous Batch STT provider API for longer audio, but the application's multi-recording Batch Test feature has been removed. Existing local recordings and transcript caches have not been deleted.
