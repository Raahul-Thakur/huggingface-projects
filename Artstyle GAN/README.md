# ArtStyleGAN

Upload a photo and restyle it as **Van Gogh**, **Picasso**, or **Anime** using a Diffusers image-to-image pipeline and a Gradio UI.

## Features
- Gradio web app for image upload + style selection
- 3 built-in styles via prompt templates
- Adjustable denoise strength, guidance scale, steps, and seed
- GPU-first with CPU fallback
- Fine-tuning path using DreamBooth + LoRA (guide included)

## Project Structure
- `app.py`: Gradio app + image-to-image generation logic
- `requirements.txt`: Python dependencies
- `training/prepare_dataset.py`: helper for creating caption files for custom style training
- `training/README.md`: DreamBooth/LoRA training walkthrough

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
Then open the local Gradio URL shown in the terminal.

## Notes
- Default base model is `stabilityai/sdxl-turbo`.
- For more stable art consistency, train and load your own LoRA adapter.
- If you use private/gated models, login first: `huggingface-cli login`.
