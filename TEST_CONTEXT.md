# Read Aloud AI Evaluation — test context

Use this file as the handoff for testing the proof of concept in `C:\rajasheker\speech-assess`.

The app transcribes a learner recording with **Sarvam Batch STT**, then compares the transcript with the original passage in plain Python. The passage is never sent to Sarvam. Scoring does not use an LLM.

## What was built

| File | Role |
| --- | --- |
| `app.py` | Streamlit UI: Evaluate tab, Batch test tab, sidebar pass threshold |
| `src/stt_sarvam.py` | `transcribe(audio_path) -> text` using Sarvam Batch API, cache, retries, error messages |
| `src/compare.py` | Normalise, word alignment, accuracy, completeness, mistakes, APPROVE/REDO, confidence |
| `src/cost.py` | Audio duration, 7-minute limit, estimated cost (`hours × Rs 30`) |
| `src/__init__.py` | Package marker |
| `data/passages.json` | Sample passages `p1`–`p4` |
| `tests/test_compare.py` | Unit tests for comparison |
| `requirements.txt` | Python dependencies |
| `.env.example` | Placeholder for `SARVAM_API_KEY` |
| `README.md` | Setup and run notes |
| `pytest.ini` | Test path config |
| `.gitignore` | Ignores `.env`, audio, cache, venv |

## Scoring rules to keep in mind while testing

- Normalise: lowercase, remove punctuation, collapse spaces, ignore `um` and `uh`
- Accuracy = correct passage words / passage words × 100
- Completeness = share of passage words that were read (a wrong word still counts as read)
- APPROVE if accuracy `>=` pass threshold (default 85), otherwise REDO
- Confidence is LOW if accuracy is within 5 points of the threshold, or the transcript is empty/very short
- Extra words do not reduce accuracy or completeness
- Cost = audio hours × Rs 30; cached transcripts show Rs 0

## Setup TODOs

- [ ] Confirm Python is 3.11+ (`python --version`)
- [ ] Create/activate venv and install deps from `requirements.txt`
- [ ] Copy `.env.example` to `.env` and set a real `SARVAM_API_KEY` (never commit `.env`)
- [ ] Start the app with `streamlit run app.py` and open http://localhost:8501
- [ ] Run unit tests: `pytest` from the project root

```powershell
cd C:\rajasheker\speech-assess
.\.venv\Scripts\Activate.ps1
pytest
streamlit run app.py
```

## Unit tests — `tests/test_compare.py` + `src/compare.py`

- [ ] `pytest` passes all tests in `tests/test_compare.py`
- [ ] `"They prayed in the temple"` vs `"They prayed at the temple"` → exactly one mistake: `wrong`, expected `in`, got `at`, position 3
- [ ] Perfect read `"They prayed in the temple."` → 100% accuracy, 100% completeness, no mistakes, APPROVE, HIGH
- [ ] Empty transcript → 0% accuracy, 0% completeness, all words `missed`, REDO, LOW
- [ ] Missing sentence: passage `"They prayed in the temple. Then they went home."` vs `"They prayed in the temple."` → missed `then they went home`
- [ ] Extra words: `"They prayed in the temple today please"` → extras `today`, `please`; accuracy stays 100%
- [ ] Fillers: `"They um prayed uh in the temple"` is treated as a perfect read
- [ ] Near-threshold score (83.33 vs 85) → confidence LOW

## UI tests — `app.py` + `data/passages.json`

### Evaluate tab

- [ ] Page title is **Read Aloud AI Evaluation**
- [ ] Two tabs exist: **Evaluate** and **Batch test**
- [ ] Sidebar slider **Pass threshold (accuracy %)** defaults to 85
- [ ] Passage dropdown lists `p1`–`p4` from `data/passages.json`
- [ ] Choosing `p1: The temple visit` fills the passage box with the temple text
- [ ] **Paste my own passage** lets you type custom text
- [ ] Click **Evaluate recording** with no passage → error: pick or paste the passage
- [ ] Click **Evaluate recording** with a passage but no audio → error: upload a learner recording
- [ ] Upload wav, mp3, m4a, mp4, and webm one by one; each accepted format can be played
- [ ] After a successful run, the page shows: audio player, highlighted passage, transcript, accuracy %, completeness %, recommendation, confidence, mistakes table, duration, processing time, estimated cost
- [ ] Wrong words are red; missed words are yellow with strikethrough (`app.py` `highlighted_html`)
- [ ] Change the sidebar threshold after a result; recommendation updates without calling Sarvam again
- [ ] Recording longer than 7 minutes is rejected (`src/cost.py` `MAX_DURATION_SECONDS`, `app.py` `evaluate_file`)

### Batch test tab

- [ ] Click **Run batch test** with no CSV → error: upload the batch CSV
- [ ] Upload a CSV with no recordings → error: upload the recordings
- [ ] CSV missing `file_name` or `passage_id` → error naming the required columns
- [ ] CSV row whose `file_name` was not uploaded → row error `Recording not uploaded.`
- [ ] CSV row with unknown `passage_id` → row error `Unknown passage_id`
- [ ] Valid batch run shows a results table and **Download results CSV**
- [ ] If `mentor_decision` is present (`APPROVE` / `REDO`), agreement % is shown
- [ ] Change the sidebar threshold after a batch run; recommendation and agreement update from the stored transcript

Sample batch CSV:

```csv
file_name,passage_id,mentor_decision
student1.wav,p1,APPROVE
student2.mp3,p2,REDO
```

`file_name` must match the uploaded recording name exactly. `passage_id` must match `data/passages.json` (`p1`, `p2`, `p3`, `p4`).

## Transcription tests — `src/stt_sarvam.py`

These need a real key in `.env`. Batch jobs can take a few minutes.

- [ ] With no `.env` / empty `SARVAM_API_KEY`, evaluate shows: copy `.env.example` to `.env` and add your key
- [ ] Valid short English recording returns a transcript
- [ ] Job uses Batch STT only: `model="saaras:v4"`, `mode="verbatim"`, `language_code="en-IN"`
- [ ] Sync/30-second STT is not used
- [ ] Passage text is not sent to Sarvam
- [ ] No keyterms and no diarization are requested
- [ ] Transcript is read from the downloaded JSON `transcript` field
- [ ] Temp download folder is deleted after the transcript is read
- [ ] Re-run the same audio file: result appears quickly, cost shows `Rs 0.0000 (cached)`, and `.cache/transcripts/` has a hash file
- [ ] App logs do not print transcript text
- [ ] Invalid/corrupt audio → HTTP 400 style message, app does not crash
- [ ] Wrong API key → HTTP 403 message about `SARVAM_API_KEY`
- [ ] Out of credits → HTTP 402 message, no retry loop
- [ ] Rate limit / 503 → retry with backoff, then a clear error if it still fails

Manual cache check:

```powershell
Get-ChildItem .cache\transcripts
```

## Cost and duration tests — `src/cost.py`

- [ ] WAV duration is read correctly (example: 60 seconds → `1:00`)
- [ ] MP3 / M4A / MP4 / WEBM duration is shown when mutagen can read the file
- [ ] Estimated cost for 1 hour of audio is Rs 30
- [ ] Estimated cost for 6 minutes is Rs 3.00 (`6/60 × 30`)
- [ ] Cached re-run shows cost Rs 0

## Error handling — `app.py` + `src/stt_sarvam.py`

- [ ] Missing passage, missing audio, missing CSV: clear Streamlit error, no crash
- [ ] One bad file in a batch does not stop the other rows
- [ ] Unexpected failure shows a generic retry message instead of a traceback

## Suggested live test recordings

Record or collect short clips for `p1` from `data/passages.json`:

- [ ] Perfect read of p1 → high accuracy, APPROVE
- [ ] Read `at` instead of `in` → one `wrong` mistake
- [ ] Stop after the first sentence → missed second sentence
- [ ] Add extra words at the end → `extra` mistakes
- [ ] Include `um` / `uh` → fillers ignored
- [ ] Silent or empty-like clip → LOW confidence, REDO

## Done / not done in the last build

Already checked:

- [x] `pytest` — 7 comparison tests passed
- [x] Streamlit page loads, passage dropdown works, missing-audio and missing-CSV errors show
- [x] Missing API key returns a clear message from `src/stt_sarvam.py`

Still needs a real key and real audio:

- [ ] Live Sarvam Batch transcription
- [ ] Cache hit on second upload of the same file
- [ ] Full Evaluate result screen with highlighting
- [ ] Full Batch test with mentor agreement and CSV download
- [ ] 7-minute rejection with a long recording
