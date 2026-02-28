Implemented a new Voice2Mood project in your workspace with the requested stack.

Added
app.py
requirements.txt
README.md
What it does
Upload audio in Gradio and predict emotion via transformers (superb/wav2vec2-base-superb-er).
Uses torchaudio for load/resample/mono conversion (16kHz).
Optional pyannote VAD segmentation (requires HF_TOKEN or HUGGINGFACE_TOKEN).
Returns:
Overall emotion
Aggregated class scores
Segment-level predictions/confidence
Validation
Static syntax check passed for app.py (ast.parse).
I did not run full runtime inference since dependencies/models may not be installed/downloaded yet.
Run
From d:\Rahul\Other\huggingface\Voice2Mood:

python -m venv .venv
Activate.ps1
pip install -r requirements.txt
python app.py
If you want, I can next add a training script scaffold for fine-tuning Wav2Vec2/HuBERT on your emotion-labeled dataset.