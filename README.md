# Read Aloud AI Evaluation — Sarvam vs Whisper POC

A Streamlit demo that evaluates the same learner recording with Sarvam AI and OpenAI Whisper via Groq. The original passage is never sent to either STT service. All models use the original Python word-level scoring, with no LLM scoring.

## Setup on Windows

Python 3.11 or newer. From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you already have a working virtual environment, just activate it and reinstall the requirements. Create an environment file **only if it does not already exist**:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad.exe .env
```

Set both API keys in .env (do not commit this file):

```dotenv
SARVAM_API_KEY=your_sarvam_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

Use fresh private keys generated from the provider dashboards. If using only one provider, its key alone is sufficient.

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501.

## Demo workflow

1. In the sidebar, all three models are selected by default: **Sarvam · saaras:v4**, **Whisper · Large V3**, and **Whisper · Large V3 Turbo**. Deselect models to compare any subset or run just one.
2. Pick a passage, then record a reading using the browser microphone or upload an existing recording. Long passages scroll in a compact panel above the recorder. Listen to the recording and click **Evaluate**, or use **Cancel / re-record** to discard it and record again without an API call.
3. Review the side-by-side scores, transcripts, highlighted wrong/missed words, mistakes, APPROVE/REDO, confidence, elapsed time and estimated cost.
4. Change the threshold to compare mentor recommendations without additional STT calls.
5. For a live latency comparison, select **Run fresh API requests (ignore transcript cache)** before evaluating. Both APIs will be called again, possibly incurring charges. Otherwise identical recordings reuse cached transcripts.

Browser microphone recording requires localhost or HTTPS. Use genuine English learner recordings (the existing Sarvam POC is configured for Indian English). The original recording is shared with all selected cloud providers; obtain appropriate permissions for learner data.

## Metrics & pricing

Open the **Metrics & pricing** tab for the POC context, model setup, scoring and confidence rules, a worked example calculated by the actual scorer, processing-time methodology, pricing sources and an interactive cost estimate. The guide remains accessible even when no models are selected. Sarvam still uses its Batch STT API internally for longer audio recordings; there is no multi-recording test screen.

## Models and limits

| Provider | Model | Language | API |
| --- | --- | --- | --- |
| Sarvam AI | saaras:v4 | en-IN | Batch STT, verbatim |
| Groq (OpenAI Whisper) | whisper-large-v3 | en | Audio transcriptions |
| Groq (OpenAI Whisper) | whisper-large-v3-turbo | en | Audio transcriptions |

The existing seven-minute upload limit is retained (the microphone confirmation override is also retained). Groq direct uploads over 25 MB are rejected for that model without blocking Sarvam. WAV, MP3, M4A, MP4 and WebM are supported. Whisper receives no prompt, reference passage, translation or post-processing. Sarvam's original verbatim mode remains unchanged. Whisper may normalize words or omit disfluencies, so mentor listening remains necessary.

Transcripts from Sarvam retain the old cache layout, while Whisper has a separate cache per model in .cache/transcripts/groq. Transcript caches are local and ignored by Git. No new local batch recordings are saved; pre-existing files are left untouched. A cache hit has no new estimated API cost. Failed requests may still consume provider quota; the app reports unknown cost for them.

Sarvam uses the published pay-as-you-go STT rate of Rs 0.49/minute (Rs 29.40/hour), billed by the second, without diarization. Groq's published rates are USD 0.111/hour for Large V3 and USD 0.04/hour for Turbo, with a 10-second minimum billed per request. The sidebar conversion rate (default 85 INR/USD) is illustrative, not a live exchange rate; set it to your billing rate. Costs are estimates excluding taxes, free allowances and failed requests. Official pricing sources (checked 31 Dec 2026): https://docs.sarvam.ai/api/getting-started/pricing and https://console.groq.com/docs/speech-to-text.

Processing time is elapsed wall-clock time for each model request, including upload and, for Sarvam, asynchronous job polling/download. Cached retrieval is labeled separately. Models run sequentially to avoid contention. Only compare live request times.

## Tests

```powershell
python -m pytest -q
```

Tests cover the original comparison algorithm, mocked Whisper request and response handling, separate caches, costs, isolated provider failures, duration validation, Streamlit comparison screens, cancel/re-record behavior, and the metrics/pricing guide. No API calls are made by the tests.

## Scoring caveat

Accuracy is **correct passage words / passage words × 100** and completeness is the proportion of passage words that were read. Fillers um and uh are ignored. Extra words appear in mistakes but do not reduce the original accuracy score. The scoring formula and threshold logic are unchanged. It is a read-aloud assessment, not a direct measurement of STT word error rate; to measure transcription accuracy independently, compare each model with a human verbatim transcript of what the learner actually said. This POC remains English-oriented, not a validated Telugu assessment.
