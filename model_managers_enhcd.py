"""
model_managers.py
==================
Explicit load/unload wrappers for the models used by the perturbation pipeline.
Matches the 3-stage flow: Rule-Based (no model) -> Text VLM (Qwen3-VL) -> Generative (FLUX & Qwen).
"""

import gc
import logging
import os
from contextlib import contextmanager
from typing import List, Optional, Sequence

import torch
from PIL import Image

logger = logging.getLogger("perturbation.models")
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────────────────────
# Workaround for CUDA/NVRTC setup missing libnvrtc-builtins.so
# ─────────────────────────────────────────────────────────────────────────────
_original_tensor_prod = torch.Tensor.prod


def _nvrtc_safe_prod(self, *args, **kwargs):
    try:
        return _original_tensor_prod(self, *args, **kwargs)
    except RuntimeError as e:
        if self.is_cuda and "nvrtc" in str(e).lower():
            logger.warning(
                "torch.Tensor.prod hit the known nvrtc/libnvrtc-builtins gap; "
                "falling back to CPU for this reduction."
            )
            return _original_tensor_prod(self.cpu(), *args, **kwargs).to(self.device)
        raise


torch.Tensor.prod = _nvrtc_safe_prod

GPU_VRAM_GB_PER_DEVICE = 48.0  # RTX A6000


def _fmt_gb(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.1f}GB"


def log_vram(tag: str, device_ids: Sequence[int]) -> None:
    if not torch.cuda.is_available():
        return
    for d in device_ids:
        free, total = torch.cuda.mem_get_info(d)
        logger.info("[%s] cuda:%d free=%s / total=%s", tag, d, _fmt_gb(free), _fmt_gb(total))


def free_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def parse_gpu_ids(gpu_ids_arg: str) -> List[int]:
    gpu_ids_arg = (gpu_ids_arg or "").strip()
    if not gpu_ids_arg:
        return []
    return [int(x) for x in gpu_ids_arg.split(",") if x.strip() != ""]


class BaseModelManager:
    name = "base"

    def __init__(self, gpu_ids: Sequence[int]):
        self.gpu_ids = list(gpu_ids) if gpu_ids else [0]
        self._loaded = False

    def __enter__(self):
        self.load()
        self._loaded = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._loaded:
            self.unload()
            self._loaded = False
        free_cuda_memory()
        return False

    def load(self):
        raise NotImplementedError

    def unload(self):
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 & Validation: Qwen3-VL-8B-Instruct
# ─────────────────────────────────────────────────────────────────────────────
class TextRewriterVLM:
    """
    Qwen3-VL-8B-Instruct using HuggingFace Transformers.
    NO vLLM.

    Supports:
        rewrite(prompt)
        rewrite(prompt, images=[image])
        rewrite(prompt, images=[image1, image2])
    """

    def __init__(self, gpu_ids):
        self.gpu_ids = gpu_ids
        self.model = None
        self.processor = None
        self.model_name = "Qwen/Qwen3-VL-8B-Instruct"

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()

    def load(self):
        print(f"[VLM Manager] Loading {self.model_name} (generation + processor, Transformers)...")

        from transformers import (
            AutoProcessor,
            Qwen3VLForConditionalGeneration,
        )

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

        self.model.eval()
        print("[VLM Manager] Qwen3-VL loaded successfully.")

    def rewrite(
        self,
        prompt,
        images=None,
        max_new_tokens=64,
        temperature=0.0,
    ):
        if self.model is None or self.processor is None:
            raise RuntimeError(
                "TextRewriterVLM is not loaded. Use it inside 'with TextRewriterVLM(...) as vlm:'"
            )

        if images is None:
            images = []
        elif not isinstance(images, (list, tuple)):
            images = [images]

        content = []
        for image in images:
            content.append({
                "type": "image",
                "image": image,
            })

        content.append({
            "type": "text",
            "text": prompt,
        })

        messages = [
            {
                "role": "user",
                "content": content,
            }
        ]

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if images:
            inputs = self.processor(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                text=[text],
                padding=True,
                return_tensors="pt",
            )

        try:
            input_device = next(self.model.parameters()).device
        except StopIteration:
            input_device = torch.device("cuda")

        inputs = {
            k: v.to(input_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_ids = generated_ids[:, input_length:]

        output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output.strip()

    def unload(self):
        print("[VLM Manager] Unloading Qwen3-VL...")
        self.model = None
        self.processor = None
        free_cuda_memory()
        print("[VLM Manager] Qwen3-VL unloaded.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 Generative Model 1: FLUX.2 Klein KV
# ─────────────────────────────────────────────────────────────────────────────
class Flux2KleinEditor(BaseModelManager):
    name = "flux2-klein-editor"

    def __init__(
        self,
        gpu_ids: Sequence[int],
        model_id: str = "black-forest-labs/FLUX.2-klein-9b-kv",
    ):
        super().__init__(gpu_ids)
        self.model_id = model_id
        self.pipe = None

    def load(self):
        print(f"\n[Editor Manager] Loading {self.model_id}...")

        from diffusers import Flux2KleinKVPipeline

        self.pipe = Flux2KleinKVPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
        )

        self.pipe.enable_model_cpu_offload(
            gpu_id=self.gpu_ids[0] if self.gpu_ids else 0
        )

        self.pipe.set_progress_bar_config(disable=True)

    def unload(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None

        free_cuda_memory()

    @torch.inference_mode()
    def edit(
        self,
        image: Image.Image,
        prompt: str,
        num_inference_steps: int = 4,
        seed: int = 42,
    ) -> Image.Image:
        device_str = (
            f"cuda:{self.gpu_ids[0]}"
            if self.gpu_ids
            else "cuda"
        )

        generator = torch.Generator(device=device_str).manual_seed(seed)

        try:
            result = self.pipe(
                prompt=prompt,
                image=image.convert("RGB"),
                num_inference_steps=num_inference_steps,
                generator=generator,
            )

        except Exception:
            print("Prompt:", prompt)
            print("Image:", image)
            print("Image path:", getattr(image, "filename", "<no filename>"))
            print("Mode:", getattr(image, "mode", None))
            print("Size:", getattr(image, "size", None))
            raise

        return result.images[0]


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 Generative Model 2: Qwen Image Editor
# ─────────────────────────────────────────────────────────────────────────────
class QwenEditor(BaseModelManager):
    name = "qwen-editor"

    def __init__(
        self,
        gpu_ids: Sequence[int],
        model_id: str = "Qwen/Qwen-Image-Edit",
    ):
        super().__init__(gpu_ids)
        self.model_id = model_id
        self.pipe = None

    def load(self):
        print(f"\n[Editor Manager] Loading {self.model_id}...")

        from diffusers import QwenImageEditPipeline

        # CUDA_VISIBLE_DEVICES remaps logical GPUs in python to 0, 1, ...
        num_gpus = len(self.gpu_ids) if self.gpu_ids else 1
        max_memory = {i: "74GiB" for i in range(num_gpus)}
        max_memory["cpu"] = "120GiB"

        self.pipe = QwenImageEditPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="balanced",
            max_memory=max_memory,
        )

        self.pipe.set_progress_bar_config(disable=True)
        print("[Editor Manager] Qwen Image Editor loaded successfully.")

    def unload(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None

        free_cuda_memory()
        print("[Editor Manager] Qwen Image Editor unloaded.")

    @torch.inference_mode()
    def edit(
        self,
        image: Image.Image,
        prompt: str,
        num_inference_steps: int = 50,
        seed: int = 42,
        true_cfg_scale: float = 4.0,
        negative_prompt: str = " ",
        max_side: int = 1024,
    ) -> Image.Image:
        # Resize input image if long side exceeds max_side to prevent OOM
        image_rgb = image.convert("RGB")
        w, h = image_rgb.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            image_rgb = image_rgb.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        generator = torch.manual_seed(seed)

        try:
            output = self.pipe(
                image=image_rgb,
                prompt=prompt,
                generator=generator,
                true_cfg_scale=true_cfg_scale,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
            )
            return output.images[0]

        except Exception:
            print("Prompt:", prompt)
            print("Image:", image)
            print("Image path:", getattr(image, "filename", "<no filename>"))
            print("Mode:", getattr(image, "mode", None))
            print("Size:", getattr(image, "size", None))
            raise