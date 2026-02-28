import random
from typing import Optional

import gradio as gr
import torch
from diffusers import AutoPipelineForImage2Image
from PIL import Image


BASE_MODEL = "stabilityai/sdxl-turbo"

STYLE_PROMPTS = {
    "Van Gogh": "post-impressionist oil painting, thick brush strokes, vivid movement, dramatic lighting, in the style of Vincent van Gogh",
    "Picasso": "cubist painting, geometric abstraction, angular shapes, expressive composition, in the style of Pablo Picasso",
    "Anime": "high quality anime key visual, clean line art, cel shading, vibrant cinematic colors",
}

NEGATIVE_PROMPT = "blurry, low quality, distorted face, extra limbs, watermark, text"


def load_pipeline() -> AutoPipelineForImage2Image:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipeline_kwargs = {"torch_dtype": dtype}
    if dtype == torch.float16:
        pipeline_kwargs["variant"] = "fp16"

    pipe = AutoPipelineForImage2Image.from_pretrained(BASE_MODEL, **pipeline_kwargs)

    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
    else:
        pipe = pipe.to("cpu")

    pipe.set_progress_bar_config(disable=True)
    return pipe


PIPE = load_pipeline()


def _normalize_size(image: Image.Image, max_side: int = 1024) -> Image.Image:
    width, height = image.size
    scale = min(max_side / max(width, height), 1.0)
    if scale == 1.0:
        return image
    new_size = (int(width * scale), int(height * scale))
    return image.resize(new_size, Image.LANCZOS)


def stylize(
    image: Image.Image,
    style: str,
    strength: float,
    guidance_scale: float,
    num_inference_steps: int,
    seed: Optional[int],
):
    if image is None:
        raise gr.Error("Please upload an input image.")

    prompt = STYLE_PROMPTS[style]
    image = _normalize_size(image.convert("RGB"))

    if seed is None or seed < 0:
        seed = random.randint(0, 2**31 - 1)
    seed = int(seed)

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)

    output = PIPE(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=image,
        strength=strength,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    ).images[0]

    return output, seed


with gr.Blocks(title="ArtStyleGAN") as demo:
    gr.Markdown("# ArtStyleGAN\nUpload a photo and transform it into Van Gogh, Picasso, or Anime style.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input Image")
            style = gr.Dropdown(choices=list(STYLE_PROMPTS.keys()), value="Van Gogh", label="Style")
            strength = gr.Slider(minimum=0.15, maximum=0.95, value=0.55, step=0.05, label="Denoise Strength")
            guidance = gr.Slider(minimum=0.0, maximum=10.0, value=2.0, step=0.1, label="Guidance Scale")
            steps = gr.Slider(minimum=2, maximum=30, value=8, step=1, label="Inference Steps")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 for random)")
            run_btn = gr.Button("Generate")

        with gr.Column():
            output_image = gr.Image(type="pil", label="Styled Image")
            used_seed = gr.Number(label="Used Seed", precision=0)

    run_btn.click(
        fn=stylize,
        inputs=[input_image, style, strength, guidance, steps, seed],
        outputs=[output_image, used_seed],
    )


if __name__ == "__main__":
    demo.launch()
