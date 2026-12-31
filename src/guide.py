"""In-app explanation of the POC, scores, timings, and cost formulas."""

import streamlit as st

from src.compare import (
    CONFIDENCE_BAND,
    DEFAULT_PASS_THRESHOLD,
    VERY_SHORT_MIN_WORDS,
    VERY_SHORT_RATIO,
    compare_reading,
)
from src.cost import RATE_INR_PER_HOUR
from src.evaluate import (
    ENGINES,
    GROQ_MIN_BILLED_SECONDS,
    GROQ_USD_PER_HOUR,
    LABELS,
    SARVAM,
    WHISPER,
    TURBO,
    estimated_cost,
)


def render_guide(pass_threshold: float, usd_to_inr: float) -> None:
    """Explain the real implementation; examples reuse its calculation functions."""
    st.header("Assessment methodology")
    st.markdown(
        """
        ### Context & objective

        This proof of concept helps a mentor review an English read-aloud exercise.
        The learner reads an assigned passage, and the application compares
        speech-to-text output against the original passage to flag potential reading
        mistakes and recommend a decision. It also compares three STT models on
        the **same audio**.

        | Provider | Model | Request configuration |
        | --- | --- | --- |
        | Sarvam AI | Saaras v4 | Batch STT, verbatim, Indian English (en-IN) |
        | Groq | OpenAI Whisper Large V3 | Audio transcriptions, English (en), temperature 0 |
        | Groq | OpenAI Whisper Large V3 Turbo | Audio transcriptions, English (en), temperature 0 |

        Sarvam's Batch STT is its underlying API for asynchronous transcription of
        longer recordings, not a multi-recording test feature in this application.

        ### Evaluation flow

        1. Choose a passage, record or upload one audio file, and listen to it.
           Cancel / re-record discards the microphone take before evaluation.
        2. Click **Evaluate** to send identical audio to each selected STT provider
           (or load a cached transcript).
        3. Retrieve the unedited transcript from each model. No reference passage
           or Whisper prompt is sent.
        4. Score the transcript locally using the same deterministic Python
           alignment and formulas for every model. No LLM scoring is used.
        5. Review the model comparison, highlighted passage, mistakes, elapsed
           time and estimated cost. A mentor reviews the results and listens to
           the audio where necessary.
        """
    )

    st.subheader("1. Word-level performance metrics")
    st.markdown(
        """
        **Preprocessing:** Lowercase both texts, remove punctuation, split into
        words, and ignore the fillers `um` and `uh`. Numbers and word variants
        are not automatically equated.

        **Alignment:** Python's `difflib.SequenceMatcher` aligns the normalized
        token sequences. Matching words count as correct. Replacements are paired
        as wrong words, unpaired reference words count as missed, and additional
        transcript words count as extra. This is a heuristic alignment rather
        than a minimum-edit-distance WER calculation.
        """
    )
    st.markdown(
        """
        | Symbol | Meaning |
        | --- | --- |
        | N | Number of normalized words in the reference passage |
        | W | Wrong (substituted) passage words |
        | M | Missed (omitted) passage words |
        | E | Extra (inserted) transcript words |
        | C | Correctly matched words: max(N − W − M, 0) |
        """
    )
    st.latex(r"\text{Accuracy (\%)}=\frac{C}{N}\times100")
    st.latex(r"\text{Completeness (\%)}=\frac{N-M}{N}\times100")
    st.caption(
        "Both scores are rounded to two decimal places internally and are zero when N = 0. "
        "Extra words are reported but do not reduce these original POC scores. "
        "Wrong words reduce accuracy but not completeness."
    )

    st.markdown("#### Recommendation and confidence")
    st.markdown(
        f"""
        - **APPROVE** when accuracy is at least the chosen threshold;
          **REDO** otherwise. The default is {DEFAULT_PASS_THRESHOLD:g}%;
          your current sidebar threshold is **{pass_threshold:g}%**.
        - **LOW confidence** when accuracy is within {CONFIDENCE_BAND:g} percentage
          points (inclusive) of the threshold, or the transcript has fewer than
          {VERY_SHORT_MIN_WORDS} normalized words or fewer than
          {VERY_SHORT_RATIO:.0%} of the reference word count.
        - **HIGH confidence** otherwise. Confidence is a local rule, not a
          calibrated STT probability, and HIGH does not mean the learner passed.

        Changing the sidebar threshold re-scores stored transcripts without
        another STT call. Red highlights represent wrong words and yellow
        strikethrough represents missed words.
        """
    )

    st.markdown("#### Worked example (illustrative, calculated by the app)")
    passage = "They prayed in the temple"
    transcript = "They prayed at temple today"
    result = compare_reading(passage, transcript, pass_threshold=pass_threshold)
    wrong = sum(m["type"] == "wrong" for m in result["mistakes"])
    missed = sum(m["type"] == "missed" for m in result["mistakes"])
    extra = sum(m["type"] == "extra" for m in result["mistakes"])
    st.markdown(f"**Reference:** {passage}\n\n**Transcript:** {transcript}")
    st.write(
        f"Reference words: {result['passage_word_count']} · Correct: {result['correct_word_count']} · "
        f"Wrong: {wrong} (`in → at`) · Missed: {missed} (`the`) · Extra: {extra} (`today`)"
    )
    a, b, c, d = st.columns(4)
    a.metric("Accuracy (3 ÷ 5)", f"{result['accuracy_percent']:g}%")
    b.metric("Completeness (4 ÷ 5)", f"{result['completeness_percent']:g}%")
    c.metric("Recommendation", result["recommendation"])
    d.metric("Confidence", result["confidence"])

    st.subheader("2. Processing time and fair comparison")
    st.markdown(
        """
        - **Audio duration:** Read from the audio file metadata (WAV frames/sample
          rate, or Mutagen for other formats). It is marked unknown if not readable.
        - **Processing time (seconds):** Local wall-clock elapsed time for each
          model, from the start of cache lookup through transcription and scoring.
          Live timing includes upload/network time, provider processing and
          response handling. Sarvam also includes job polling and download time.
        - Models run sequentially to avoid contention. A failed model is shown as
          an error, not a zero-scoring model; other successful results remain.
        - Cached timings are local retrieval rather than API latency. Enable
          **Run fresh API requests** to compare fresh request times; it can incur
          new API charges. Provider-published speed benchmarks are not measured
          app timings.
        """
    )

    st.subheader("3. Pricing and cost calculation")
    st.caption(
        "Published pay-as-you-go rates checked 31 Dec 2026. The figures below are estimates, "
        "not actual invoices. Provider plans, credits, exchange rates and pricing may change."
    )
    native_rates = {
        SARVAM: f"₹{RATE_INR_PER_HOUR / 60:.2f}/minute (₹{RATE_INR_PER_HOUR:.2f}/hour)",
        WHISPER: f"${GROQ_USD_PER_HOUR[WHISPER]:.3f}/hour",
        TURBO: f"${GROQ_USD_PER_HOUR[TURBO]:.3f}/hour",
    }
    st.markdown(
        f"""
        | Model | Native rate | Billing basis used in POC |
        | --- | --- | --- |
        | {LABELS[SARVAM]} | {native_rates[SARVAM]} | Audio seconds, no diarization |
        | {LABELS[WHISPER]} | {native_rates[WHISPER]} | At least {GROQ_MIN_BILLED_SECONDS:g} seconds per call |
        | {LABELS[TURBO]} | {native_rates[TURBO]} | At least {GROQ_MIN_BILLED_SECONDS:g} seconds per call |

        - **Sarvam INR** = duration in seconds ÷ 3600 × ₹{RATE_INR_PER_HOUR:.2f}.
        - **Groq USD** = max(duration in seconds, {GROQ_MIN_BILLED_SECONDS:g}) ÷ 3600 × model's USD/hour rate.
        - **Groq INR** = estimated USD cost × the sidebar INR per USD rate.
        - Cost estimates for a cache hit are zero incremental API cost. When
          duration is unknown or a request fails, the actual cost is unknown.
        - Taxes, free credits, subscription discounts, provider billing
          adjustments and possible extra retry charges are not included.

        The sidebar exchange rate is user-entered, not a live currency quote.
        """
    )
    st.markdown("#### Estimate cost for one recording (live, no cache)")
    duration = st.number_input(
        "Audio duration (seconds)", min_value=1, max_value=3600, value=60, step=1,
        key="pricing_example_duration",
    )
    st.caption(f"Conversion assumption: ₹{usd_to_inr:.2f} per USD")
    rows = ["| Model | Estimated INR | Estimated USD |", "| --- | ---: | ---: |"]
    total = 0.0
    for engine in ENGINES:
        costs = estimated_cost(engine, float(duration), False, usd_to_inr)
        inr = costs["cost_inr"]
        usd = costs["cost_usd"]
        total += inr
        usd_label = f"${usd:.6f}" if usd is not None else "—"
        rows.append(f"| {LABELS[engine]} | ₹{inr:.4f} | {usd_label} |")
    rows.append(f"| **All three models** | **₹{total:.4f}** | — |")
    st.markdown("\n".join(rows))
    st.markdown(
        "Pricing sources: [Sarvam API pricing](https://docs.sarvam.ai/api/getting-started/pricing) "
        "· [Groq Speech to Text](https://console.groq.com/docs/speech-to-text)"
    )

    st.subheader("4. Interpretation and limitations")
    st.markdown(
        """
        This is a **passage-match score**, not a direct measure of pronunciation
        or STT model accuracy: a learner may misread a passage and a model may
        misrecognize or normalize the spoken words. To independently measure
        transcription quality, obtain a human verbatim transcript of what was
        actually spoken, then compute word error rate (WER) against that
        transcript using minimum edit distance.

        WER = (substitutions + deletions + insertions) ÷ number of words in the
        human reference transcript × 100. WER is not currently calculated by
        this POC. It can exceed 100% when there are many insertions.

        Use the same recording, consistent language settings and fresh API calls
        for comparison; review performance over a representative set of
        recordings before choosing a provider. This POC is configured for English
        read-aloud. The three cloud models may handle disfluencies differently.
        The reference passage and scores stay local; the audio is sent to each
        selected provider only when evaluation starts. Obtain appropriate
        learner consent and protect local transcript caches.
        """
    )
