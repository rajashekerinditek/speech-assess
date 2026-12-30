# Read Aloud AI Evaluation — POC overview

This document explains what the proof of concept does, which technologies it uses, how the flow works, and how to run it.

Project folder: `C:\rajasheker\speech-assess`

## What this POC does

The app helps a mentor check a learner’s **read-aloud** recording.

1. The mentor picks a sample passage or pastes the original text.
2. The mentor uploads the learner’s audio (`wav`, `mp3`, `m4a`, `mp4`, or `webm`, up to 7 minutes).
3. The app transcribes the audio with **Sarvam AI Batch speech-to-text**.
4. Plain Python compares the transcript with the passage. No LLM is used for scoring.
5. The page shows a mentor-style result:
   - audio player
   - passage with wrong words in red and missed words in yellow
   - transcript
   - accuracy %
   - completeness %
   - AI recommendation: `APPROVE` or `REDO`
   - confidence: `HIGH` or `LOW`
   - mistakes table (`wrong`, `missed`, `extra`)
   - audio duration, processing time, estimated cost

A second tab, **Batch test**, runs many recordings from a CSV (`file_name`, `passage_id`, optional `mentor_decision`) and can download the results. If mentor decisions are present, it also shows AI vs mentor agreement.

Important rules:

- The original passage is **never sent to Sarvam**. Only the audio is transcribed.
- The sync Sarvam STT API is not used, because it only accepts 30 seconds.
- Transcripts are cached by file hash, so the same audio is not billed twice.
- API keys are read from `.env`. They are never hardcoded.

## Tech stack

| Layer | Technology | Why it is used |
| --- | --- | --- |
| Language | Python 3.11+ | Simple standalone POC |
| Web UI | Streamlit | Fast local page with upload, tabs, tables, audio player |
| Speech-to-text | Sarvam AI Batch API via `sarvamai` SDK | Long audio, up to 7 minutes in this POC |
| STT model | `saaras:v4` | Current recommended Sarvam STT model |
| STT mode | `verbatim` | Keeps spoken words close to what the learner said |
| Language | `en-IN` | English (India) |
| Comparison | Python `difflib.SequenceMatcher` | Word-level alignment with no LLM |
| Audio duration | `wave` + `mutagen` | Duration and 7-minute check |
| Config | `python-dotenv` + `.env` | Load `SARVAM_API_KEY` |
| Tables / CSV | `pandas` | Batch results and CSV download |
| Tests | `pytest` | Unit tests for comparison |
| Cost estimate | Local formula | Audio hours × Rs 30 |

Python packages are listed in `requirements.txt`:

- `streamlit`
- `sarvamai`
- `python-dotenv`
- `mutagen`
- `pandas`
- `pytest`

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit page: Evaluate tab, Batch test tab, sidebar threshold |
| `src/stt_sarvam.py` | `transcribe(audio_path) -> text`, cache, retries, error messages |
| `src/compare.py` | Normalise text, align words, score the read |
| `src/cost.py` | Duration, 7-minute limit, estimated cost |
| `data/passages.json` | Sample passages `p1`–`p4` |
| `tests/test_compare.py` | Comparison unit tests |
| `.env.example` | Template for `SARVAM_API_KEY` |
| `requirements.txt` | Dependencies |
| `README.md` | Short setup notes |
| `TEST_CONTEXT.md` | Testing checklist |

## How it works

### End-to-end flow

```mermaid
flowchart TD
    A[Mentor opens Streamlit app] --> B{Which tab?}
    B -->|Evaluate| C[Pick or paste passage]
    C --> D[Upload learner audio]
    D --> E{Audio 7 minutes or less?}
    E -->|No| F[Show error and stop]
    E -->|Yes or duration unknown| G[Hash audio file]
    G --> H{Transcript already cached?}
    H -->|Yes| I[Reuse cached transcript]
    H -->|No| J[Send only audio to Sarvam Batch STT]
    J --> K[Wait for job, download JSON, read transcript]
    K --> L[Save transcript in .cache/transcripts]
    I --> M[Compare transcript with passage in Python]
    L --> M
    M --> N[Show mentor result: highlights, scores, APPROVE or REDO]
    B -->|Batch test| O[Upload CSV and many recordings]
    O --> P[For each CSV row, run the same evaluate flow]
    P --> Q[Show results table and CSV download]
    Q --> R{Mentor decisions present?}
    R -->|Yes| S[Show AI vs mentor agreement %]
    R -->|No| T[Skip agreement]
```

### Transcription flow

```mermaid
flowchart TD
    A[transcribe audio_path] --> B[Load SARVAM_API_KEY from .env]
    B --> C{Cache hit for file hash?}
    C -->|Yes| D[Return cached transcript]
    C -->|No| E[Create Batch job]
    E --> F["create_job: saaras:v4, verbatim, en-IN"]
    F --> G[Upload audio file]
    G --> H[Start job]
    H --> I[Poll every 10 seconds, timeout 1800]
    I --> J[Download output JSON to a temp folder]
    J --> K[Read the transcript field]
    K --> L[Delete temp files]
    L --> M[Cache transcript by file hash]
    M --> N[Return transcript text]
    E --> O{HTTP error?}
    G --> O
    H --> O
    I --> O
    J --> O
    O -->|400 / 402 / 403| P[Show a clear error, do not retry]
    O -->|429 / 503 / 500 / 502| Q[Retry with backoff]
    Q --> E
```

### Scoring flow

```mermaid
flowchart TD
    A[Passage text] --> C[Normalise both texts]
    B[Transcript text] --> C
    C --> D[Lowercase, remove punctuation, collapse spaces]
    D --> E[Ignore fillers um and uh]
    E --> F[Word-level alignment]
    F --> G[Mark wrong, missed, and extra words]
    G --> H[Accuracy = correct words / passage words x 100]
    G --> I[Completeness = passage words that were read / passage words x 100]
    H --> J{Accuracy >= pass threshold?}
    J -->|Yes| K[APPROVE]
    J -->|No| L[REDO]
    H --> M{Within 5 points of threshold, or transcript empty/very short?}
    I --> M
    M -->|Yes| N[Confidence LOW]
    M -->|No| O[Confidence HIGH]
```

### What each score means

| Output | Meaning |
| --- | --- |
| Accuracy % | Correct passage words ÷ passage words × 100 |
| Completeness % | Share of passage words that were read. A wrong word still counts as read |
| Mistake `wrong` | Learner said a different word |
| Mistake `missed` | Passage word was not read |
| Mistake `extra` | Learner added a word that is not in the passage |
| Recommendation | `APPROVE` if accuracy is at or above the sidebar threshold (default 85), otherwise `REDO` |
| Confidence | `LOW` if the score is close to the threshold, or the transcript is empty/very short; otherwise `HIGH` |
| Estimated cost | Audio hours × Rs 30. Cached re-runs show Rs 0 |

## How to run the project

Python 3.11 or newer is required. A Sarvam API key is required for live transcription.

### 1. Open the project

```powershell
cd C:\rajasheker\speech-assess
```

### 2. Create a virtual environment and install packages

If `.venv` already exists, skip the create step.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Add the Sarvam API key

```powershell
copy .env.example .env
```

Edit `.env` and set:

```text
SARVAM_API_KEY=your_real_key_here
```

Do not commit `.env`.

### 4. Start the app

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the URL Streamlit prints, usually:

```text
http://localhost:8501
```

### 5. Run unit tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

### 6. Use the Evaluate tab

1. Choose a passage such as `p1: The temple visit`, or paste your own text.
2. Upload a learner recording.
3. Click **Evaluate recording**.
4. Review the highlighted passage, scores, and recommendation.
5. Change the sidebar pass threshold if needed. The score updates from the stored transcript.

### 7. Use the Batch test tab

1. Prepare a CSV:

```csv
file_name,passage_id,mentor_decision
student1.wav,p1,APPROVE
student2.mp3,p2,REDO
```

2. Upload the CSV and the matching recordings.
3. Click **Run batch test**.
4. Download the results CSV.
5. If `mentor_decision` is filled in, check the agreement percentage.

`file_name` must match the uploaded file name. `passage_id` must be one of `p1`, `p2`, `p3`, `p4` from `data/passages.json`.

## Notes

- First transcription of a new file can take a few minutes, because Batch STT is asynchronous.
- Re-uploading the same audio uses the cache in `.cache/transcripts/`.
- If the key is missing, the app shows a clear message and does not crash.
- For a full testing checklist, see `TEST_CONTEXT.md`.
