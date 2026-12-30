# Read Aloud AI Evaluation (proof of concept)

A small Streamlit app that transcribes a learner's read-aloud recording with Sarvam AI Batch speech-to-text, then compares the transcript with the original passage in plain Python.

The passage is never sent to Sarvam. Scoring does not use an LLM.

## Setup

Python 3.11 or newer.

```powershell
cd C:\rajasheker\speech-assess
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `SARVAM_API_KEY`. Do not commit `.env`.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

## Record a reading

1. Open the **Evaluate** tab and choose **Record now**.
2. Pick a passage. The text stays on screen in a large font while you record.
3. Allow microphone access when the browser asks.
4. Play the recording back, then click **Evaluate**. Evaluation does not start automatically, so you can re-record first.

Recording works on **localhost** or **HTTPS** only. Recordings saved for batch testing go to `data/recordings/` and `data/manifest.csv`. Those files are git-ignored and are not committed.

## Tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

## What the app does

1. **Evaluate** — record in the browser or upload wav/mp3/m4a/mp4/webm (up to 7 minutes), then review:
   - audio player
   - passage with wrong words in red and missed words in yellow
   - transcript, accuracy %, completeness %, APPROVE/REDO, confidence
   - mistakes table
   - audio duration, processing time, estimated cost (`audio hours × Rs 30`)
2. **Batch test** — upload recordings plus a CSV:

```csv
file_name,passage_id,mentor_decision
student1.wav,p1,APPROVE
student2.mp3,p2,REDO
```

`mentor_decision` is optional. If it is present, the page shows agreement between the AI recommendation and the mentor.

The pass threshold defaults to 85 and can be changed in the sidebar.

## Transcription

Uses the Sarvam Batch API (`saaras:v4`, `verbatim`, `en-IN`) because the sync API only accepts 30 seconds. Transcripts are cached by file hash in `.cache/transcripts/` so the same audio is not billed twice. Temp download files are deleted after the transcript is read.

`src/stt_sarvam.py` exposes `transcribe(audio_path) -> text` so it can be moved into another app later.

## Scoring

- Normalise: lowercase, remove punctuation, collapse spaces, ignore `um` and `uh`
- Accuracy = correct passage words / passage words × 100
- Completeness = share of passage words that were read (wrong words still count as read)
- Confidence is LOW if accuracy is within 5 points of the threshold, or the transcript is empty/very short
