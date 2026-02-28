# Fine-tuning Your Own Style (DreamBooth + LoRA)

This project uses `diffusers` for inference and can be extended with a LoRA adapter trained on your own style images.

## 1) Prepare data
- Put 10-50 images of your style into a folder, e.g. `data/my_style`.
- Create captions:

```powershell
python training/prepare_dataset.py --images-dir data/my_style --token "sksstyle"
```

## 2) Install extra training deps
```powershell
pip install bitsandbytes xformers
```

## 3) Run LoRA DreamBooth training
Use the official Diffusers script:

```powershell
accelerate launch train_dreambooth_lora_sdxl.py `
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" `
  --instance_data_dir="data/my_style" `
  --output_dir="outputs/lora-my-style" `
  --instance_prompt="a photo in sksstyle style" `
  --resolution=1024 `
  --train_batch_size=1 `
  --gradient_accumulation_steps=4 `
  --learning_rate=1e-4 `
  --lr_scheduler="constant" `
  --lr_warmup_steps=0 `
  --max_train_steps=800 `
  --mixed_precision="fp16"
```

You can get `train_dreambooth_lora_sdxl.py` from the official Diffusers examples:
https://github.com/huggingface/diffusers/tree/main/examples/dreambooth

## 4) Load your LoRA in `app.py`
After training, add:

```python
PIPE.load_lora_weights("outputs/lora-my-style")
```

Then update prompts to include your style token, e.g. `"sksstyle"`.
