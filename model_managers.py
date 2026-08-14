"""
model_managers.py
==================
Explicit load/unload wrappers for the models used by the perturbation pipeline.
Matches the 3-stage flow: Rule-Based (no model) -> Text VLM (Qwen3-VL) -> Generative (FLUX Kontext).
"""

import gc
import logging
import os
from contextlib import contextmanager
from typing import List, Optional, Sequence

import torch

logger = logging.getLogger("perturbation.models")
logging.basicConfig(level=logging.INFO)

# ─────────────────────────────────────────────────────────────────────────────
# Workaround for a recurring environment bug: this process's CUDA/NVRTC setup
# is missing libnvrtc-builtins.so.13.0, which breaks ANY on-the-fly Jiterator
# compilation of a "reduction_prod_kernel" -- i.e. torch.Tensor.prod() on a
# CUDA tensor, for dtype/shape combos with no precompiled kernel. This has now
# hit two unrelated subsystems (SAM2 mask postprocessing, and transformers'
# Qwen2_5_VLModel.get_image_features -> image_grid_thw.prod(-1)), so it's an
# environment-wide gap, not a bug in either library. The real fix is fixing
# the CUDA/nvrtc install (match nvidia-cuda-nvrtc-cu13 to your torch build, or
# pin to a stable CUDA 12.x torch) -- this patch is an unblock-now workaround:
# it only intercepts this specific nvrtc failure and transparently retries the
# same reduction on CPU, moving the (tiny, in every observed case) result back
# to the original device. Every other call to .prod() is unaffected.
# ─────────────────────────────────────────────────────────────────────────────
_original_tensor_prod = torch.Tensor.prod


def _nvrtc_safe_prod(self, *args, **kwargs):
    try:
        return _original_tensor_prod(self, *args, **kwargs)
    except RuntimeError as e:
        if self.is_cuda and "nvrtc" in str(e).lower():
            logger.warning("torch.Tensor.prod hit the known nvrtc/libnvrtc-builtins gap; "
                            "falling back to CPU for this reduction.")
            return _original_tensor_prod(self.cpu(), *args, **kwargs).to(self.device)
        raise


torch.Tensor.prod = _nvrtc_safe_prod

GPU_VRAM_GB_PER_DEVICE = 48.0  # RTX A6000

def _fmt_gb(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.1f}GB"

def log_vram(tag: str, device_ids: Sequence[int]) -> None:
    if not torch.cuda.is_available(): return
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
    if not gpu_ids_arg: return []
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
    def load(self): raise NotImplementedError
    def unload(self): raise NotImplementedError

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
        print(
            f"[VLM Manager] Loading {self.model_name} "
            "(generation + processor, Transformers)..."
        )

        import torch
        from transformers import (
            Qwen3VLForConditionalGeneration,
            AutoProcessor,
        )

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        # Use the visible GPUs.
        #
        # IMPORTANT:
        # With CUDA_VISIBLE_DEVICES=0,1 this gives two logical GPUs.
        # device_map="auto" distributes the model automatically.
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
        """
        Generate a response from Qwen3-VL.

        images:
            None
            PIL.Image
            [PIL.Image]
            [PIL.Image, PIL.Image]
        """

        if self.model is None or self.processor is None:
            raise RuntimeError(
                "TextRewriterVLM is not loaded. "
                "Use it inside 'with TextRewriterVLM(...) as vlm:'"
            )

        # ---------------------------------------------------------
        # Normalize images
        # ---------------------------------------------------------
        if images is None:
            images = []

        elif not isinstance(images, (list, tuple)):
            images = [images]

        # ---------------------------------------------------------
        # Build Qwen3-VL message
        # ---------------------------------------------------------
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

        # ---------------------------------------------------------
        # Apply Qwen3-VL chat template
        # ---------------------------------------------------------
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # ---------------------------------------------------------
        # Processor
        # ---------------------------------------------------------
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

        # ---------------------------------------------------------
        # Move inputs to model device
        # ---------------------------------------------------------
        # With device_map="auto", the model can be spread over GPUs.
        # Inputs should be placed on the first model device.
        try:
            input_device = next(self.model.parameters()).device
        except StopIteration:
            input_device = torch.device("cuda")

        inputs = {
            k: v.to(input_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        # ---------------------------------------------------------
        # Generate
        # ---------------------------------------------------------
        with torch.inference_mode():

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
            )

        # ---------------------------------------------------------
        # Remove input tokens
        # ---------------------------------------------------------
        input_length = inputs["input_ids"].shape[1]

        generated_ids = generated_ids[:, input_length:]

        # ---------------------------------------------------------
        # Decode
        # ---------------------------------------------------------
        output = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output.strip()

    def unload(self):
        print("[VLM Manager] Unloading Qwen3-VL...")

        import gc
        import torch

        self.model = None
        self.processor = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        print("[VLM Manager] Qwen3-VL unloaded.")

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
            dtype=torch.bfloat16,
        )

        # Exactly the same strategy as your standalone script
        self.pipe.enable_model_cpu_offload(
            gpu_id=self.gpu_ids[0]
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
        image,
        prompt: str,
        num_inference_steps: int = 4,
        seed: int = 42,
    ):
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
            print("Mode:", image.mode)
            print("Size:", image.size)
            raise

        return result.images[0]