# Voice2Mood

Upload an audio clip and detect emotional tone (`happy`, `sad`, `neutral`, `angry`, etc.) using a Hugging Face audio classifier.

## Stack
- `torchaudio`: audio loading, mono conversion, resampling
- `transformers`: emotion classification model (`superb/wav2vec2-base-superb-er`)
- `pyannote.audio`: optional speech segmentation (VAD) before classification
- `gradio`: web UI

## Project Structure
- `app.py`: Gradio app + inference pipeline
- `requirements.txt`: dependencies

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
python app.py
```

## Pyannote Token Setup (Optional)
If you enable `Use pyannote voice segmentation`, set one of these env vars first:

```powershell
$env:HF_TOKEN="<your_huggingface_token>"
# or
$env:HUGGINGFACE_TOKEN="<your_huggingface_token>"
```

You may need to accept model terms on Hugging Face for pyannote models.

## Finetuning Opportunity
To improve domain-specific emotion accuracy, fine-tune `Wav2Vec2` or `HuBERT` on your own labeled clips.

Suggested workflow:
1. Prepare labeled dataset with classes like `happy/sad/neutral/angry/fear`.
2. Convert all clips to mono 16kHz WAV.
3. Start from a base checkpoint (`facebook/wav2vec2-base`, `facebook/hubert-base-ls960`).
4. Fine-tune with `AutoModelForAudioClassification` using class-weighted loss if data is imbalanced.
5. Push model to Hugging Face Hub and replace `EMOTION_MODEL_ID` in `app.py`.

## Notes
- Segment-level predictions are aggregated to produce one overall emotion.
- If pyannote is disabled, the app classifies the full audio clip.
