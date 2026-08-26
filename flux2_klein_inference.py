import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,3"

import torch
from PIL import Image
from diffusers import Flux2KleinKVPipeline

device = "cuda"
dtype = torch.bfloat16

# Load pipeline
pipe = Flux2KleinKVPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-9b-kv",
    torch_dtype=dtype,
)

pipe.enable_model_cpu_offload()   # or pipe.to("cuda") if VRAM permits

# Load reference image
image = Image.open("1.jpg").convert("RGB")

# Edit prompt
prompt = """
Add ears to the spiderman,change fingers color to yellow and change the background to forest.
"""

generator = torch.Generator(device=device).manual_seed(42)

result = pipe(
    prompt=prompt,
    image=image,
    num_inference_steps=4,
    generator=generator,
).images[0]

result.save("edited.png")