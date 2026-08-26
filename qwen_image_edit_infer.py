import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

model_id = "Qwen/Qwen-Image-Edit"

pipe = QwenImageEditPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
)

pipe.enable_sequential_cpu_offload()

image = Image.open("1.jpg").convert("RGB")

#prompt = "Add ears to the spiderman,change fingers color to yellow and change the background to forest."
prompt="change the spiderman's suit a beautiful red color polka dot dress."
with torch.inference_mode():
    result = pipe(
        image=image,
        prompt=prompt,
        num_inference_steps=50,
    )

output = result.images[0]

print("Output:", output.mode, output.size)
print("Extrema:", output.getextrema())

output.save("edited_output_m1.png")