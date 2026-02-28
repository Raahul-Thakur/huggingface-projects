# MemeMind

Generate meme ideas from plain text input:
- Input: scenario or tweet
- Output: best-fit meme template + witty caption

## Stack
- BLIP (`Salesforce/blip-itm-base-coco`) for text-image matching across meme templates
- GPT-2 (`gpt2`) for caption generation
- Gradio for web app UI

## Files
- `app.py`: end-to-end app (template ranking + caption generation)
- `train_gpt2_memes.py`: fine-tuning scaffold for meme captions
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

## Fine-tuning GPT-2 on Meme Captions
Prepare a dataset in CSV or JSONL format with these columns:
- `scenario`: source text (tweet/situation)
- `caption`: target meme caption

Example CSV:
```csv
scenario,caption
"When prod breaks right before demo","Deploy on Friday, they said."
"Adding one small feature","Narrator: it was not small."
```

Train:
```powershell
python train_gpt2_memes.py --train_file data/memes.csv --output_dir outputs/memegpt2
```

Then use your checkpoint in `app.py` by changing:
- `CAPTION_MODEL_ID = "outputs/memegpt2"` (or a Hugging Face Hub model id)

## Notes
- Included template URLs are a starter set; replace with your own template library for better coverage.
- You can swap GPT-2 with a LLaMA-family model if your hardware supports it.
