"""Streamlit proof of concept: Read Aloud AI evaluation."""

from __future__ import annotations

import csv
import html
import io
import json
import tempfile
import time
import uuid
import wave
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.compare import DEFAULT_PASS_THRESHOLD, compare_reading
from src.cost import (
    MAX_DURATION_SECONDS,
    audio_duration_seconds,
    format_cost,
    format_duration,
)
from src.evaluate import (
    DEFAULT_ENGINES,
    ENGINES,
    LABELS,
    TranscriptionError,
    estimated_cost,
    evaluate_file,
)

ROOT = Path(__file__).resolve().parent
PASSAGES_PATH = ROOT / "data" / "passages.json"
RECORDINGS_DIR = ROOT / "data" / "recordings"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
ALLOWED_TYPES = ["wav", "mp3", "m4a", "mp4", "webm"]
MIN_RECORDING_SECONDS = 3.0

load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Read Aloud Evaluation", layout="wide")


def load_passages() -> list[dict]:
    try:
        data = json.loads(PASSAGES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError):
        st.error("Could not load data/passages.json.")
    return []


def save_upload(uploaded, suffix: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return Path(tmp.name)


def save_bytes(audio_bytes: bytes, suffix: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.close()
    return Path(tmp.name)


def wav_duration_from_bytes(audio_bytes: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            if rate:
                return frames / float(rate)
    except Exception:
        pass
    audio_path = None
    try:
        audio_path = save_bytes(audio_bytes, ".wav")
        return audio_duration_seconds(audio_path)
    finally:
        if audio_path is not None:
            audio_path.unlink(missing_ok=True)


def save_recording_to_batch(audio_bytes: bytes, passage_id: str) -> str:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{passage_id}_{stamp}_{uuid.uuid4().hex[:8]}.wav"
    (RECORDINGS_DIR / file_name).write_bytes(audio_bytes)

    new_file = not MANIFEST_PATH.exists()
    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file_name", "passage_id", "mentor_decision"]
        )
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "file_name": file_name,
                "passage_id": passage_id,
                "mentor_decision": "",
            }
        )
    return file_name


def highlighted_html(tokens: list[dict]) -> str:
    parts = []
    for token in tokens:
        text = html.escape(token["text"])
        status = token.get("status", "ok")
        if status == "wrong":
            parts.append(
                f'<span style="background:#fecaca;padding:1px 3px;border-radius:3px;">{text}</span>'
            )
        elif status == "missed":
            parts.append(
                f'<span style="background:#fde68a;padding:1px 3px;border-radius:3px;'
                f'text-decoration:line-through;">{text}</span>'
            )
        else:
            parts.append(text)
    return " ".join(parts)


def recommendation_banner(recommendation: str, confidence: str) -> None:
    if recommendation == "APPROVE":
        st.success(f"AI recommendation: {recommendation}  ·  Confidence: {confidence}")
    else:
        st.error(f"AI recommendation: {recommendation}  ·  Confidence: {confidence}")
    if confidence == "LOW":
        st.warning(
            "Confidence is LOW because the score is close to the pass threshold, "
            "or the transcript is empty or very short. A mentor should listen."
        )


def show_results(stored: dict, pass_threshold: float, usd_to_inr: float) -> None:
    """Show the same audio once, then compare all selected models side by side."""
    st.audio(stored["audio_bytes"], format=stored.get("audio_type") or "audio/wav")
    st.caption(f"Same recording for every model · Duration: {format_duration(stored['duration'])}")
    entries = stored["evaluations"]
    summary = []
    for entry in entries:
        engine = entry["engine"]
        row = {"Model": LABELS[engine], "Accuracy (%)": None, "Completeness (%)": None,
               "Recommendation": "ERROR", "Confidence": "—", "Status": "Failed",
               "Processing (s)": None, "Est. cost (INR)": None, "Est. cost (USD)": None}
        if not entry["error"]:
            score = compare_reading(stored["passage"], entry["transcript"], pass_threshold=pass_threshold)
            costs = estimated_cost(engine, stored["duration"], entry["cached"], usd_to_inr)
            row.update({
                "Accuracy (%)": score["accuracy_percent"],
                "Completeness (%)": score["completeness_percent"],
                "Recommendation": score["recommendation"],
                "Confidence": score["confidence"],
                "Status": "Cached" if entry["cached"] else "Live",
                "Processing (s)": round(entry["elapsed"], 2),
                "Est. cost (INR)": costs["cost_inr"],
                "Est. cost (USD)": costs["cost_usd"],
            })
        summary.append(row)
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    st.caption(
        "Accuracy here measures passage-word matches, not transcription accuracy against a human transcript. "
        "Only compare live processing times; cached times measure local retrieval. "
        "Costs are estimates, excluding failed requests, taxes and free allowances."
    )
    st.caption("Red = wrong word. Yellow strikethrough = missed word.")
    columns = st.columns(len(entries))
    for column, entry in zip(columns, entries):
        with column:
            st.subheader(LABELS[entry["engine"]])
            if entry["error"]:
                st.error(entry["error"])
                continue
            score = compare_reading(stored["passage"], entry["transcript"], pass_threshold=pass_threshold)
            st.markdown("**Passage**")
            st.markdown(highlighted_html(score["highlighted_passage"]), unsafe_allow_html=True)
            st.markdown("**Transcript**")
            st.write(entry["transcript"] if entry["transcript"].strip() else "(empty transcript)")
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{score['accuracy_percent']:.1f}%")
            m2.metric("Completeness", f"{score['completeness_percent']:.1f}%")
            recommendation_banner(score["recommendation"], score["confidence"])
            st.markdown("**Mistakes**")
            if score["mistakes"]:
                st.dataframe(pd.DataFrame(score["mistakes"]), use_container_width=True, hide_index=True)
            else:
                st.write("No mistakes found.")
            costs = estimated_cost(entry["engine"], stored["duration"], entry["cached"], usd_to_inr)
            timing = "Cache retrieval" if entry["cached"] else "Processing time"
            st.caption(f"{timing}: {entry['elapsed']:.2f}s")
            cost_label = format_cost(costs["cost_inr"])
            if costs["cost_usd"] is not None:
                cost_label += f" (USD {costs['cost_usd']:.6f})"
            if entry["cached"]:
                cost_label += " · cached"
            st.caption(f"Estimated cost: {cost_label}")


def show_completion(stored: dict) -> None:
    failures = sum(bool(entry["error"]) for entry in stored["evaluations"])
    if failures == len(stored["evaluations"]):
        st.error("All selected models failed. Review their errors below and start a new evaluation.")
    elif failures:
        st.warning("Evaluation finished with some model errors. Successful results are preserved below.")
    else:
        st.success("Evaluation complete. Review the model results below.")


def reset_record_session() -> None:
    for key in (
        "record_eval",
        "record_bytes",
        "record_saved_name",
    ):
        st.session_state.pop(key, None)
    st.session_state["record_widget_id"] = st.session_state.get("record_widget_id", 0) + 1


def reset_upload_session() -> None:
    st.session_state.pop("single_eval", None)
    st.session_state["upload_widget_id"] = st.session_state.get("upload_widget_id", 0) + 1


def show_next_action(button_label: str, button_key: str, help_text: str) -> bool:
    st.divider()
    st.subheader("Start a new evaluation")
    st.write(help_text)
    return st.button(button_label, type="primary", key=button_key)


def render_upload_section(passages: list[dict], pass_threshold: float, engines: tuple[str, ...], force: bool, usd_to_inr: float) -> None:
    stored = st.session_state.get("single_eval")
    if stored:
        show_completion(stored)
        if show_next_action(
            "Start new upload",
            "start_new_upload_top",
            "This clears the current result and uploaded file so you can evaluate another recording.",
        ):
            reset_upload_session()
            st.rerun()
        show_results(stored, pass_threshold, usd_to_inr)
        if show_next_action(
            "Start new upload",
            "start_new_upload_bottom",
            "This clears the current result and uploaded file so you can evaluate another recording.",
        ):
            reset_upload_session()
            st.rerun()
        return

    st.write(
        "Pick a passage or paste your own, upload the learner recording, "
        "and review the mentor-style result."
    )

    titles = ["Paste my own passage"] + [
        f"{item['id']}: {item['title']}" for item in passages
    ]
    choice = st.selectbox("Passage", titles)
    default_text = ""
    if choice != "Paste my own passage":
        passage_id = choice.split(":", 1)[0]
        match = next((item for item in passages if item["id"] == passage_id), None)
        default_text = match["text"] if match else ""

    passage = st.text_area("Original passage", value=default_text, height=160)
    upload_id = st.session_state.get("upload_widget_id", 0)
    uploaded = st.file_uploader(
        "Learner recording (wav, mp3, m4a, mp4, webm; up to 7 minutes)",
        type=ALLOWED_TYPES,
        key=f"single_audio_{upload_id}",
    )

    if uploaded is not None:
        st.audio(uploaded)

    if st.button("Evaluate recording", type="primary"):
        if not passage.strip():
            st.error("Please pick or paste the original passage.")
            return
        if uploaded is None:
            st.error("Please upload a learner recording.")
            return

        suffix = Path(uploaded.name).suffix.lower() or ".wav"
        audio_path = None
        try:
            audio_path = save_upload(uploaded, suffix)
            with st.spinner("Transcribing with selected models. Sarvam batch jobs can take a few minutes..."):
                payload = evaluate_file(audio_path, passage, pass_threshold, engines, force=force)
            st.session_state["single_eval"] = {
                "passage": passage,
                "audio_bytes": uploaded.getvalue(),
                "audio_type": uploaded.type,
                **payload,
            }
            st.rerun()
        except TranscriptionError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Something went wrong while evaluating this recording. Please try again.")
        finally:
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)


def render_record_section(passages: list[dict], pass_threshold: float, engines: tuple[str, ...], force: bool, usd_to_inr: float) -> None:
    stored = st.session_state.get("record_eval")
    if stored:
        show_completion(stored)
        saved_name = st.session_state.get("record_saved_name")
        if saved_name:
            st.info(
                f"Saved {saved_name} to data/recordings/ and added a row to data/manifest.csv."
            )
        if show_next_action(
            "Start new recording",
            "start_new_recording_top",
            "This clears the current result and recording so you can evaluate the next learner.",
        ):
            reset_record_session()
            st.rerun()
        show_results(stored, pass_threshold, usd_to_inr)
        if show_next_action(
            "Start new recording",
            "start_new_recording_bottom",
            "This clears the current result and recording so you can evaluate the next learner.",
        ):
            reset_record_session()
            st.rerun()
        return

    st.write("Choose a passage, read it aloud, then play it back before you evaluate.")
    st.caption(
        "The browser will ask for microphone permission. Recording works on "
        "localhost or HTTPS only. If the recorder does not start, allow microphone "
        "access and try again."
    )

    if not passages:
        st.error("No passages found in data/passages.json.")
        return

    titles = [f"{item['id']}: {item['title']}" for item in passages]
    choice = st.selectbox("Passage", titles, key="record_passage")
    passage_id = choice.split(":", 1)[0]
    match = next((item for item in passages if item["id"] == passage_id), None)
    passage = match["text"] if match else ""

    st.markdown("**Read this passage aloud**")
    st.markdown(
        f'<p style="font-size:1.7rem; line-height:1.7;">{html.escape(passage)}</p>',
        unsafe_allow_html=True,
    )

    widget_id = st.session_state.get("record_widget_id", 0)
    try:
        recording = st.audio_input(
            "Record now",
            sample_rate=16000,
            key=f"record_audio_{widget_id}",
        )
    except Exception:
        st.error(
            "Could not start the microphone. Allow microphone permission in the "
            "browser, then refresh this page. Recording works on localhost or HTTPS only."
        )
        return

    if recording is None:
        st.info("Record the passage, then play it back. Evaluation starts only when you click Evaluate.")
        return

    audio_bytes = recording.getvalue()
    if st.session_state.get("record_bytes") != audio_bytes:
        st.session_state["record_bytes"] = audio_bytes
        st.session_state.pop("record_saved_name", None)

    st.audio(audio_bytes, format="audio/wav")
    duration = wav_duration_from_bytes(audio_bytes)
    st.write(f"Recording duration: {format_duration(duration)}")

    needs_confirm = duration is not None and (
        duration < MIN_RECORDING_SECONDS or duration > MAX_DURATION_SECONDS
    )
    if duration is not None and duration < MIN_RECORDING_SECONDS:
        st.warning(
            "This recording is under 3 seconds and may be empty. "
            "Confirm below if you still want to send it to the selected models."
        )
    if duration is not None and duration > MAX_DURATION_SECONDS:
        st.warning(
            "This recording is over 7 minutes, which is the supported limit for this POC. "
            "Confirm below if you still want to continue."
        )

    confirmed = True
    if needs_confirm:
        confirmed = st.checkbox(
            "I confirm I want to evaluate this recording",
            key=f"record_confirm_duration_{widget_id}",
        )

    save_to_batch = st.checkbox(
        "Save this recording to the batch test set",
        key=f"record_save_batch_{widget_id}",
    )

    if st.button("Evaluate", type="primary", key="record_evaluate"):
        if not passage.strip():
            st.error("Please choose a passage.")
            return
        if needs_confirm and not confirmed:
            st.error("Please confirm before evaluating a recording that is under 3 seconds or over 7 minutes.")
            return

        audio_path = None
        try:
            audio_path = save_bytes(audio_bytes, ".wav")
            if save_to_batch and not st.session_state.get("record_saved_name"):
                saved_name = save_recording_to_batch(audio_bytes, passage_id)
                st.session_state["record_saved_name"] = saved_name
            with st.spinner("Transcribing with selected models. Sarvam batch jobs can take a few minutes..."):
                payload = evaluate_file(
                    audio_path,
                    passage,
                    pass_threshold,
                    engines,
                    force=force,
                    enforce_max_duration=not (needs_confirm and confirmed),
                )
            st.session_state["record_eval"] = {
                "passage": passage,
                "audio_bytes": audio_bytes,
                "audio_type": "audio/wav",
                **payload,
            }
            st.rerun()
        except TranscriptionError as exc:
            st.error(str(exc))
        except PermissionError:
            st.error(
                "Microphone permission was denied. Allow microphone access in the browser and record again."
            )
        except Exception:
            st.error("Something went wrong while evaluating this recording. Please try again.")
        finally:
            if audio_path is not None:
                audio_path.unlink(missing_ok=True)


def render_single_tab(passages: list[dict], pass_threshold: float, engines: tuple[str, ...], force: bool, usd_to_inr: float) -> None:
    input_mode = st.radio(
        "Audio input",
        ["Record now", "Upload file"],
        horizontal=True,
        key="audio_input_mode",
    )
    if input_mode == "Record now":
        render_record_section(passages, pass_threshold, engines, force, usd_to_inr)
    else:
        render_upload_section(passages, pass_threshold, engines, force, usd_to_inr)


def _passage_lookup(passages: list[dict]) -> dict[str, str]:
    return {item["id"]: item["text"] for item in passages}


def render_batch_tab(passages: list[dict], pass_threshold: float, engines: tuple[str, ...], force: bool, usd_to_inr: float) -> None:
    st.write(
        "Upload many recordings and a CSV with columns "
        "`file_name`, `passage_id`, and optional `mentor_decision`."
    )
    csv_file = st.file_uploader("Batch CSV", type=["csv"], key="batch_csv")
    audio_files = st.file_uploader(
        "Recordings",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
        key="batch_audio",
    )

    if st.button("Run batch test", type="primary"):
        if csv_file is None:
            st.error("Please upload the batch CSV.")
            return
        if not audio_files:
            st.error("Please upload the recordings listed in the CSV.")
            return

        try:
            table = pd.read_csv(csv_file)
        except Exception:
            st.error("Could not read the CSV. Use columns: file_name, passage_id, mentor_decision.")
            return

        required = {"file_name", "passage_id"}
        if not required.issubset(set(table.columns)):
            st.error("CSV must include columns: file_name, passage_id. mentor_decision is optional.")
            return

        files_by_name = {item.name: item for item in audio_files}
        lookup = _passage_lookup(passages)
        rows = []
        progress = st.progress(0.0)
        status = st.empty()

        for index, row in table.iterrows():
            file_name = str(row["file_name"]).strip()
            passage_id = str(row["passage_id"]).strip()
            mentor = ""
            if "mentor_decision" in table.columns and pd.notna(row.get("mentor_decision")):
                mentor = str(row["mentor_decision"]).strip().upper()
            status.write(f"Processing {file_name} ({index + 1}/{len(table)})")
            uploaded = files_by_name.get(file_name)
            passage = lookup.get(passage_id, "")
            base = {"sample_id": index + 1, "file_name": file_name, "passage_id": passage_id,
                    "mentor_decision": mentor, "passage": passage}
            error = ""
            payload = None
            audio_path = None
            try:
                if uploaded is None:
                    raise TranscriptionError("Recording not uploaded.")
                if not passage:
                    raise TranscriptionError(f"Unknown passage_id: {passage_id}")
                audio_path = save_upload(uploaded, Path(file_name).suffix.lower() or ".wav")
                payload = evaluate_file(audio_path, passage, pass_threshold, engines, force=force)
            except TranscriptionError as exc:
                error = str(exc)
            except Exception:
                error = "Unexpected error while processing this file."
            finally:
                if audio_path is not None:
                    audio_path.unlink(missing_ok=True)

            if payload is None:
                rows.extend({**base, "engine": engine, "error": error, "duration": None,
                             "cached": False, "elapsed": None, "transcript": ""}
                            for engine in engines)
            else:
                rows.extend({**base, **entry, "duration": payload["duration"]}
                            for entry in payload["evaluations"])
            progress.progress((index + 1) / len(table))

        status.write("Batch complete.")
        st.session_state["batch_results"] = rows

    rows = st.session_state.get("batch_results")
    if not rows:
        return

    display_rows = []
    for row in rows:
        item = {
            "sample_id": row["sample_id"],
            "file_name": row["file_name"],
            "passage_id": row["passage_id"],
            "model": LABELS[row["engine"]],
            "accuracy_percent": None,
            "completeness_percent": None,
            "recommendation": "",
            "confidence": "",
            "wrong_words": None,
            "missed_words": None,
            "extra_words": None,
            "mentor_decision": row["mentor_decision"],
            "agrees_with_mentor": "",
            "audio_duration": format_duration(row["duration"]),
            "processing_time_s": None,
            "estimated_cost_inr": None,
            "estimated_cost_usd": None,
            "cached": row["cached"],
            "error": row["error"],
            "transcript": row["transcript"],
        }
        if not row["error"]:
            result = compare_reading(row["passage"], row["transcript"], pass_threshold=pass_threshold)
            costs = estimated_cost(row["engine"], row["duration"], row["cached"], usd_to_inr)
            item.update({
                "accuracy_percent": result["accuracy_percent"],
                "completeness_percent": result["completeness_percent"],
                "recommendation": result["recommendation"],
                "confidence": result["confidence"],
                "wrong_words": sum(m["type"] == "wrong" for m in result["mistakes"]),
                "missed_words": sum(m["type"] == "missed" for m in result["mistakes"]),
                "extra_words": sum(m["type"] == "extra" for m in result["mistakes"]),
                "processing_time_s": round(row["elapsed"], 2),
                "estimated_cost_inr": costs["cost_inr"],
                "estimated_cost_usd": costs["cost_usd"],
            })
            if row["mentor_decision"] in {"APPROVE", "REDO"}:
                item["agrees_with_mentor"] = "yes" if result["recommendation"] == row["mentor_decision"] else "no"
        display_rows.append(item)

    results = pd.DataFrame(display_rows)
    successful = results[results["error"] == ""]
    num_models = results["model"].nunique()
    common_ids = successful.groupby("sample_id")["model"].nunique()
    common = successful[successful["sample_id"].isin(common_ids[common_ids == num_models].index)]
    summary = []
    for model, attempted in results.groupby("model", sort=False):
        paired = common[common["model"] == model]
        live = successful[(successful["model"] == model) & (~successful["cached"])]
        judged = paired[paired["agrees_with_mentor"].isin(["yes", "no"])]
        summary.append({
            "Model": model,
            "Successful": len(attempted[attempted["error"] == ""]),
            "Failed": len(attempted[attempted["error"] != ""]),
            "Matched samples": len(paired),
            "Mean accuracy (%)": paired["accuracy_percent"].mean() if not paired.empty else None,
            "Mean completeness (%)": paired["completeness_percent"].mean() if not paired.empty else None,
            "Mentor agreement (%)": (judged["agrees_with_mentor"] == "yes").mean() * 100 if not judged.empty else None,
            "Mentor-rated samples": len(judged),
            "Live requests": len(live),
            "Mean live processing (s)": live["processing_time_s"].mean() if not live.empty else None,
            "Known estimated cost (INR)": attempted["estimated_cost_inr"].sum(min_count=1),
        })
    st.subheader("Batch model comparison")
    st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)
    st.caption("Score and mentor agreement averages use only recordings successfully evaluated by every selected model. "
               "Latency excludes cache hits. Known cost excludes failed requests and unknown durations.")
    st.subheader("Individual results")
    st.dataframe(results, use_container_width=True, hide_index=True)

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download results CSV",
        data=csv_bytes,
        file_name="read_aloud_batch_results.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("Read Aloud AI Evaluation")
    st.caption("Proof of concept: compare Sarvam and OpenAI Whisper (via Groq) on the same audio. No LLM scoring.")

    passages = load_passages()
    pass_threshold = st.sidebar.slider(
        "Pass threshold (accuracy %)",
        min_value=50,
        max_value=100,
        value=int(DEFAULT_PASS_THRESHOLD),
        step=1,
    )
    st.sidebar.write("APPROVE if accuracy is at or above this threshold, otherwise REDO.")
    models = st.sidebar.multiselect(
        "Speech-to-text models", options=ENGINES, default=DEFAULT_ENGINES, format_func=LABELS.get,
    )
    force = st.sidebar.checkbox(
        "Run fresh API requests (ignore transcript cache)",
        help="Use for a live latency comparison. This may incur new charges.",
    )
    usd_to_inr = st.sidebar.number_input(
        "INR per USD (cost estimate)", min_value=1.0, value=85.0, step=1.0,
        help="Illustrative conversion rate; enter your own current billing rate.",
    )
    st.sidebar.caption("English read-aloud: Sarvam en-IN, Whisper en. Sarvam estimate: Rs 30/hour. "
                       "Groq: $0.111/hour (V3), $0.04/hour (Turbo), minimum 10 seconds per call.")
    st.sidebar.caption("Fillers um and uh are ignored. The reference passage is never sent to either provider.")
    if not models:
        st.warning("Select at least one speech-to-text model in the sidebar.")
        return
    engines = tuple(models)

    tab_single, tab_batch = st.tabs(["Evaluate", "Batch test"])
    with tab_single:
        render_single_tab(passages, float(pass_threshold), engines, force, float(usd_to_inr))
    with tab_batch:
        render_batch_tab(passages, float(pass_threshold), engines, force, float(usd_to_inr))


if __name__ == "__main__":
    main()
