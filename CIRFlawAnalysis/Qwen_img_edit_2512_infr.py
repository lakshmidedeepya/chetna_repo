import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
from PIL import Image
import torch

from diffusers import QwenImageEditPipeline

pipeline = QwenImageEditPipeline.from_pretrained("Qwen/Qwen-Image-Edit")
print("pipeline loaded")
pipeline.to(torch.bfloat16)
pipeline.to("cuda")
pipeline.set_progress_bar_config(disable=None)
image = Image.open("./images.jpg").convert("RGB")
#prompt = "Change the spiderman's hand to purple, with standing pose and a bright background"
POSE_PROMPTS = [
    {"text": "Change the person's pose to sitting down naturally, in a relaxed and physically plausible posture, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person to a standing pose with both arms raised naturally overhead, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person's pose so one arm is raised and the other is lowered, in a natural, balanced stance, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person to a natural side-facing standing pose, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person's pose to a natural mid-stride walking posture, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person's pose to a relaxed standing pose with both arms lowered naturally at the sides, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person's pose to a subtle, natural leaning stance, while keeping every garment unchanged.", "dims": {"pose"}},
    {"text": "Change the person's pose so the arms are crossed naturally in front, while keeping every garment unchanged.", "dims": {"pose"}},
]
prompt = "Change the spiderman's color to purple, with green eyes and a floral background"
inputs = {
    "image": image,
    "prompt": prompt,
    "generator": torch.manual_seed(0),
    "true_cfg_scale": 4.0,
    "negative_prompt": " ",
    "num_inference_steps": 50,
}

with torch.inference_mode():
    output = pipeline(**inputs)
    output_image = output.images[0]
    output_image.save("output_image_edit1.png")
    print("image saved at", os.path.abspath("output_image_edit1.png"))
