import os
from collections import defaultdict
from typing import List, Tuple

import gradio as gr
import numpy as np
import torch
import torchaudio
from transformers import pipeline

try:
    from pyannote.audio import Pipeline as PyannotePipeline
except Exception:
    PyannotePipeline = None


EMOTION_MODEL_ID = "superb/wav2vec2-base-superb-er"
TARGET_SR = 16_000

EMOTION_PIPE = pipeline(
    "audio-classification",
    model=EMOTION_MODEL_ID,
    device=0 if torch.cuda.is_available() else -1,
)

_VAD_PIPELINE = None


def _load_audio(path: str, target_sr: int = TARGET_SR) -> Tuple[torch.Tensor, int]:
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    return waveform.squeeze(0), sr


def _get_vad_pipeline():
    global _VAD_PIPELINE
    if _VAD_PIPELINE is not None:
        return _VAD_PIPELINE

    if PyannotePipeline is None:
        raise gr.Error("pyannote.audio is not installed. Install requirements to enable segmentation.")

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        raise gr.Error(
            "Set HF_TOKEN (or HUGGINGFACE_TOKEN) to use pyannote segmentation. "
            "You also need access to pyannote models on Hugging Face."
        )

    _VAD_PIPELINE = PyannotePipeline.from_pretrained(
        "pyannote/voice-activity-detection", use_auth_token=token
    )
    return _VAD_PIPELINE


def _detect_speech_regions(audio_path: str, total_duration: float, min_duration: float = 0.35) -> List[Tuple[float, float]]:
    pipeline_vad = _get_vad_pipeline()
    diarization = pipeline_vad(audio_path)
    regions: List[Tuple[float, float]] = []

    for segment in diarization.itersegments():
        start = float(segment.start)
        end = float(segment.end)
        if end - start >= min_duration:
            regions.append((max(0.0, start), min(total_duration, end)))

    if not regions:
        regions = [(0.0, total_duration)]
    return regions


def _classify_clip(clip: np.ndarray, sr: int):
    result = EMOTION_PIPE({"array": clip, "sampling_rate": sr}, top_k=5)
    if isinstance(result, dict):
        result = [result]
    return result


def analyze_emotion(audio_path: str, use_pyannote: bool):
    if not audio_path:
        raise gr.Error("Please upload an audio file.")

    waveform, sr = _load_audio(audio_path)
    total_duration = waveform.shape[-1] / sr

    if total_duration < 0.2:
        raise gr.Error("Audio is too short. Please upload at least 0.2 seconds.")

    if use_pyannote:
        regions = _detect_speech_regions(audio_path, total_duration)
    else:
        regions = [(0.0, total_duration)]

    rows = []
    aggregate_scores = defaultdict(float)

    for idx, (start, end) in enumerate(regions, start=1):
        s = int(start * sr)
        e = int(end * sr)
        clip = waveform[s:e].detach().cpu().numpy()
        if clip.size < int(0.2 * sr):
            continue

        preds = _classify_clip(clip, sr)
        top_pred = preds[0]
        rows.append(
            [
                idx,
                round(start, 2),
                round(end, 2),
                round(end - start, 2),
                top_pred["label"],
                round(float(top_pred["score"]), 4),
            ]
        )

        for pred in preds:
            aggregate_scores[pred["label"]] += float(pred["score"])

    if not rows:
        raise gr.Error("No usable speech segment found in this clip.")

    overall_label = max(aggregate_scores, key=aggregate_scores.get)
    score_lines = sorted(aggregate_scores.items(), key=lambda x: x[1], reverse=True)
    summary = "\n".join([f"- {label}: {score:.4f}" for label, score in score_lines])

    return overall_label, summary, rows


with gr.Blocks(title="Voice2Mood") as demo:
    gr.Markdown(
        "# Voice2Mood\n"
        "Upload audio to detect emotion. Optionally run pyannote voice activity detection before classification."
    )

    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(type="filepath", label="Input Audio")
            use_pyannote = gr.Checkbox(label="Use pyannote voice segmentation", value=False)
            run_btn = gr.Button("Analyze Emotion")

        with gr.Column():
            overall = gr.Textbox(label="Overall Emotion")
            summary = gr.Markdown(label="Aggregated Scores")
            segments = gr.Dataframe(
                headers=["segment", "start_s", "end_s", "duration_s", "top_emotion", "confidence"],
                label="Segment-level Results",
                row_count=(1, "dynamic"),
                col_count=(6, "fixed"),
            )

    run_btn.click(analyze_emotion, inputs=[audio_input, use_pyannote], outputs=[overall, summary, segments])


if __name__ == "__main__":
    demo.launch()
