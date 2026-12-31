# Read Aloud AI Evaluation — test context

## Automated verification

Run from the project directory with dependencies installed:

```powershell
python -m pytest -q
```

The updated build passed 21 automated tests (7 unchanged scoring tests, 9 mocked adapter/evaluation tests, and 5 Streamlit smoke tests). Automated tests do not contact either STT provider and do not verify live transcription quality.

Covered:
- Same score and word-alignment logic as the original Sarvam-only POC.
- Groq multipart request includes exact audio bytes, model, en, temperature zero, JSON response and no reference prompt.
- Full/Turbo cache isolation, cache reuse and explicit fresh requests.
- Missing Groq key, rate limit, invalid response and 25 MB upload rejection.
- Independent provider failures; successful engine results preserved.
- Seven-minute upload duration validation and provider-specific cost formulas.
- Streamlit default selection, missing-upload validation, and a compact, internally scrollable passage panel with the complete passage retained.
- Side-by-side results with partial failure and cached state, threshold updates.
- Cancel/re-record discards the previous audio, clears confirmation, preserves passage, and does not call an API.
- Metrics & pricing guide remains visible even without selected models; the example and cost calculator use the real calculation functions.

## Live demo checklist (requires private keys and recordings)

1. Ensure both SARVAM_API_KEY and GROQ_API_KEY are set in .env, then run Streamlit.
2. Verify Sarvam, Whisper Large V3 and Whisper Large V3 Turbo are selected by default and appear in the comparison.
3. Select an English passage and record a clear reading, or upload a WAV/MP3/M4A/MP4/WebM file.
4. Record once, listen, and click Cancel / re-record. Confirm a fresh recorder appears on the same passage and there are no transcription requests. Record again. Enable fresh requests for a live comparison. Click Evaluate; wait for both services.
5. Check audio playback, each transcript, highlighting, accuracy, completeness, recommendation, confidence, mistakes, processing time and estimated cost.
6. Try deliberately substituting a word, omitting a sentence, adding words, and reading a complete passage. The outputs and mentor decisions should be reviewed against the actual audio.
7. Change the pass threshold. Confirm scores/decisions update without calling either API.
8. Start a new evaluation with the same file and fresh requests OFF. Confirm cache labels and zero estimated incremental costs.
9. Evaluate all three models on the same audio; confirm all three appear. Then try each model alone.
10. Test a missing/invalid key for one provider (in a fresh request). Confirm the other provider can still complete.
11. Test upload with audio longer than 7 minutes. Test a file larger than 25 MB for Whisper; it should report a model-specific error.
12. Open Metrics & pricing. Review context, scoring formulas, the 60% accuracy / 80% completeness worked example, and the current decision threshold. Change duration and INR per USD to verify the estimated costs refresh. Confirm there is no multi-recording test tab.

Compare live timings only. The pricing example uses the same provider cost formulas as the evaluation result.

For independent STT accuracy, collect a human verbatim transcript of each recording (including actual misreads), then compare the provider outputs with that transcript rather than using only the written passage. The existing POC accuracy metric measures the learner's read-aloud passage match and retains its original definition. It is not a validated pronunciation assessment. English is used for both providers in this demo.

## Manual verification status

Still to be performed using local keys and real audio: live Sarvam batch and Groq calls, microphone capture, actual recognition quality, latency and billing. No real learner audio was used in the automated tests.
