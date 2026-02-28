import io
from dataclasses import dataclass
from typing import Dict, List

import gradio as gr
import requests
import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BlipForImageTextRetrieval,
    BlipProcessor,
)

BLIP_MODEL_ID = "Salesforce/blip-itm-base-coco"
CAPTION_MODEL_ID = "gpt2"
MAX_NEW_TOKENS = 36
TOP_K = 4
TEMPERATURE = 0.95

# Public template image URLs. Replace with your own dataset for production use.
TEMPLATE_CATALOG = [
    {
        "name": "Distracted Boyfriend",
        "url": "https://i.imgflip.com/1ur9b0.jpg",
        "default_caption_hint": "new thing vs old habit",
    },
    {
        "name": "Drake Hotline Bling",
        "url": "https://i.imgflip.com/30b1gx.jpg",
        "default_caption_hint": "reject this, approve that",
    },
    {
        "name": "Two Buttons",
        "url": "https://i.imgflip.com/1g8my4.jpg",
        "default_caption_hint": "hard choice between two options",
    },
    {
        "name": "Change My Mind",
        "url": "https://i.imgflip.com/24y43o.jpg",
        "default_caption_hint": "hot take opinion setup",
    },
    {
        "name": "Expanding Brain",
        "url": "https://i.imgflip.com/1jwhww.jpg",
        "default_caption_hint": "levels of enlightenment",
    },
    {
        "name": "Woman Yelling at Cat",
        "url": "https://i.imgflip.com/345v97.jpg",
        "default_caption_hint": "argument with absurd target",
    },
]


@dataclass
class MemeMatch:
    name: str
    url: str
    hint: str
    score: float


class MemeMindEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
        self.blip_model = BlipForImageTextRetrieval.from_pretrained(BLIP_MODEL_ID).to(self.device)
        self.blip_model.eval()

        self.caption_tokenizer = AutoTokenizer.from_pretrained(CAPTION_MODEL_ID)
        if self.caption_tokenizer.pad_token is None:
            self.caption_tokenizer.pad_token = self.caption_tokenizer.eos_token

        self.caption_model = AutoModelForCausalLM.from_pretrained(CAPTION_MODEL_ID).to(self.device)
        self.caption_model.eval()

        self._image_cache: Dict[str, Image.Image] = {}

    def _load_image(self, url: str) -> Image.Image:
        if url in self._image_cache:
            return self._image_cache[url]

        response = requests.get(url, timeout=20)
        response.raise_for_status()
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        self._image_cache[url] = image
        return image

    @torch.inference_mode()
    def rank_templates(self, text: str, top_k: int = TOP_K) -> List[MemeMatch]:
        matches: List[MemeMatch] = []

        for item in TEMPLATE_CATALOG:
            image = self._load_image(item["url"])
            inputs = self.blip_processor(images=image, text=text, return_tensors="pt").to(self.device)
            outputs = self.blip_model(**inputs, use_itm_head=True)
            logits = outputs.itm_score[0]
            score = torch.softmax(logits, dim=-1)[1].item()

            matches.append(
                MemeMatch(
                    name=item["name"],
                    url=item["url"],
                    hint=item["default_caption_hint"],
                    score=score,
                )
            )

        matches.sort(key=lambda x: x.score, reverse=True)
        return matches[:top_k]

    @torch.inference_mode()
    def generate_caption(self, scenario: str, template_name: str, template_hint: str) -> str:
        prompt = (
            "You are a meme caption writer. "
            "Write one short, witty meme caption with no hashtags and no explanation.\n"
            f"Template: {template_name} ({template_hint})\n"
            f"Scenario: {scenario}\n"
            "Caption:"
        )

        inputs = self.caption_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        output_ids = self.caption_model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            top_p=0.95,
            top_k=50,
            temperature=TEMPERATURE,
            repetition_penalty=1.15,
            pad_token_id=self.caption_tokenizer.eos_token_id,
            eos_token_id=self.caption_tokenizer.eos_token_id,
        )

        decoded = self.caption_tokenizer.decode(output_ids[0], skip_special_tokens=True)
        generated = decoded[len(prompt):].strip()
        first_line = generated.splitlines()[0].strip() if generated else ""
        caption = first_line.strip('" ')

        if not caption:
            caption = f"{template_name}: when {scenario.lower()}"

        return caption


ENGINE = MemeMindEngine()


def create_meme(scenario: str):
    if not scenario or len(scenario.strip()) < 4:
        raise gr.Error("Please enter a longer scenario or tweet.")

    matches = ENGINE.rank_templates(scenario, top_k=TOP_K)
    best = matches[0]
    caption = ENGINE.generate_caption(scenario=scenario, template_name=best.name, template_hint=best.hint)
    best_image = ENGINE._load_image(best.url)

    ranking_rows = [[m.name, round(m.score, 4), m.hint, m.url] for m in matches]

    return best_image, caption, best.name, ranking_rows


with gr.Blocks(title="MemeMind") as demo:
    gr.Markdown(
        "# MemeMind\n"
        "Input a scenario/tweet, then get a meme template match (BLIP) plus a witty caption (GPT-2)."
    )

    with gr.Row():
        with gr.Column(scale=1):
            scenario_in = gr.Textbox(
                label="Scenario or Tweet",
                lines=4,
                placeholder="Example: Team says quick fix, then we spend 3 days debugging one config flag.",
            )
            run_btn = gr.Button("Generate Meme")
        with gr.Column(scale=1):
            template_name = gr.Textbox(label="Selected Template")
            caption_out = gr.Textbox(label="Witty Caption")

    meme_image = gr.Image(label="Template Preview", type="pil")
    ranking_table = gr.Dataframe(
        headers=["template", "match_score", "caption_hint", "url"],
        row_count=(1, "dynamic"),
        col_count=(4, "fixed"),
        label="Top Template Matches",
    )

    run_btn.click(
        create_meme,
        inputs=[scenario_in],
        outputs=[meme_image, caption_out, template_name, ranking_table],
    )


if __name__ == "__main__":
    demo.launch()
