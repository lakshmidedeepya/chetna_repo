"""
perturbation_engine.py
========================
One function per leaf taxonomy category for Stage 0 (Rule-Based).
No models loaded; strictly PIL/OpenCV/numpy dataset manipulations.
"""

import io
import os
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from perturbation_taxonomy import INFEASIBLE_EDIT_BANK


@dataclass
class PerturbationJob:
    triplet_id: int; leaf: str; candidate_path: str; target_path: str; caption: str
    cand_main: str = "unknown"; cand_sub: str = "unknown"; tgt_main: str = "unknown"; tgt_sub: str = "unknown"
    known_ref_attributes: Optional[List[dict]] = None

@dataclass
class PerturbationResult:
    job: PerturbationJob; new_candidate_path: str; new_target_path: str; new_caption: str; expected_leaf: str
    ok: bool = True; notes: str = ""

@dataclass
class DatasetPools:
    full_df: pd.DataFrame; output_dir: str
    # NOTE: non_fashion_pool must be populated by the caller (main() in
    # run_perturbation_pipeline.py) with actual image paths before jobs run --
    # it defaults to empty here, and p_1_a_3_nonfash / p_1_b_3_nonfash return
    # ok=False for every job as long as it stays empty. Nothing was setting
    # this in the pipeline as given, which is why those two categories were
    # silently producing zero valid samples.
    non_fashion_pool: List[str] = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(42))


def load_rgb(path: str) -> Image.Image: return Image.open(path).convert("RGB")

def save_result_image(img: Image.Image, pools: DatasetPools, job: PerturbationJob, tag: str) -> str:
    out_dir = os.path.join(pools.output_dir, "images", str(job.triplet_id))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{job.leaf}__{tag}.jpg")
    img.convert("RGB").save(out_path, quality=95)
    return out_path

def add_gaussian_noise(img: Image.Image) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.normal(0, 28.0, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

def blur_image(img: Image.Image, rng: random.Random) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.5, 5.5)))

def downsample_upsample(img: Image.Image, rng: random.Random) -> Image.Image:
    """Fakes a genuinely low-resolution capture (as opposed to noise/blur on
    a full-res image) by shrinking hard then stretching back up."""
    w, h = img.size
    factor = rng.uniform(0.15, 0.3)
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)

def heavy_jpeg_reencode(img: Image.Image, rng: random.Random) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=rng.randint(8, 20))
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def degrade_image_quality(img: Image.Image, rng: random.Random) -> Image.Image:
    """1a.1/1b.1 is defined as 'blurry, low res, corrupted' -- three distinct
    failure modes. Applies a random 1-2 of {noise, blur, low-res, heavy JPEG}
    per call so samples of this category vary in HOW they're degraded rather
    than every one being identical Gaussian noise."""
    ops = rng.sample(["noise", "blur", "lowres", "jpeg"], k=rng.choice([1, 2]))
    out = img
    if "noise" in ops:
        out = add_gaussian_noise(out)
    if "blur" in ops:
        out = blur_image(out, rng)
    if "lowres" in ops:
        out = downsample_upsample(out, rng)
    if "jpeg" in ops:
        out = heavy_jpeg_reencode(out, rng)
    return out

def paste_occlusion_patch(img: Image.Image, rng: random.Random) -> Image.Image:
    img = img.copy()
    w, h = img.size
    pw, ph = int(w * 0.7), int(h * 0.7)
    block = Image.new("RGB", (pw, ph), (128, 128, 128))
    img.paste(block, (rng.randint(0, max(0, w - pw)), rng.randint(0, max(0, h - ph))))
    return img

def affine_viewpoint_transform(img: Image.Image, rng: random.Random) -> Image.Image:
    angle = rng.uniform(12, 28) * rng.choice([-1, 1])
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))

def crop_zoom_framing(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulates the 'close-up vs full-body' framing change the taxonomy's
    Section C guidance names explicitly as the defining viewpoint example --
    a pure in-plane rotation doesn't produce that, a crop-then-resize does."""
    w, h = img.size
    zoom = rng.uniform(0.45, 0.7)
    cw, ch = int(w * zoom), int(h * zoom)
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, min(int(h * 0.3), h - ch)))
    cropped = img.crop((left, top, left + cw, top + ch))
    return cropped.resize((w, h), Image.BICUBIC)

def sample_pool_image(pool: List[str], rng: random.Random) -> Optional[str]:
    return pool[rng.randrange(len(pool))] if pool else None

def sample_unrelated_donor(pools: DatasetPools, exclude_triplet_id: int) -> Optional[pd.Series]:
    cands = pools.full_df[pools.full_df["triplet_id"] != exclude_triplet_id]
    return cands.iloc[pools.rng.randrange(len(cands))] if not cands.empty else None

def sample_same_category_donor(pools: DatasetPools, cand_main: str, exclude_id: int) -> Optional[pd.Series]:
    cands = pools.full_df[(pools.full_df["cand_main"] == cand_main) & (pools.full_df["triplet_id"] != exclude_id)]
    return cands.iloc[pools.rng.randrange(len(cands))] if not cands.empty else sample_unrelated_donor(pools, exclude_id)

# ─── DISPATCH OPS ────────────────────────────────────────────────────────────

def p_1_a_1_noisy(job, pools): return PerturbationResult(job, save_result_image(degrade_image_quality(load_rgb(job.candidate_path), pools.rng), pools, job, "r_noise"), job.target_path, job.caption, job.leaf)
def p_1_b_1_noisy(job, pools): return PerturbationResult(job, job.candidate_path, save_result_image(degrade_image_quality(load_rgb(job.target_path), pools.rng), pools, job, "t_noise"), job.caption, job.leaf)
def p_1_a_2_occ(job, pools): return PerturbationResult(job, save_result_image(paste_occlusion_patch(load_rgb(job.candidate_path), pools.rng), pools, job, "r_occ"), job.target_path, job.caption, job.leaf)
def p_1_b_2_occ(job, pools): return PerturbationResult(job, job.candidate_path, save_result_image(paste_occlusion_patch(load_rgb(job.target_path), pools.rng), pools, job, "t_occ"), job.caption, job.leaf)
def p_1_a_3_nonfash(job, pools):
    p = sample_pool_image(pools.non_fashion_pool, pools.rng)

    if p is None:
        return PerturbationResult(
            job=job,
            new_candidate_path="",
            new_target_path=job.target_path,
            new_caption=job.caption,
            expected_leaf=job.leaf,
            ok=False,
            notes="No non-fashion images available.",
        )

    new_candidate = save_result_image(
        load_rgb(p),
        pools,
        job,
        "r_nonfashion",
    )

    return PerturbationResult(
        job=job,
        new_candidate_path=new_candidate,
        new_target_path=job.target_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
    )


def p_1_b_3_nonfash(job, pools):
    p = sample_pool_image(pools.non_fashion_pool, pools.rng)

    if p is None:
        return PerturbationResult(
            job=job,
            new_candidate_path=job.candidate_path,
            new_target_path="",
            new_caption=job.caption,
            expected_leaf=job.leaf,
            ok=False,
            notes="No non-fashion images available.",
        )

    new_target = save_result_image(
        load_rgb(p),
        pools,
        job,
        "t_nonfashion",
    )

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=new_target,
        new_caption=job.caption,
        expected_leaf=job.leaf,
    )


def p_5_6_viewpoint(job, pools):
    op = pools.rng.choice(["rotate", "crop_zoom"])
    tgt = load_rgb(job.target_path)
    out_img = affine_viewpoint_transform(tgt, pools.rng) if op == "rotate" else crop_zoom_framing(tgt, pools.rng)
    return PerturbationResult(job, job.candidate_path, save_result_image(out_img, pools, job, f"t_view_{op}"), job.caption, job.leaf)

def p_3_2_infeasible(job, pools):

    category = job.cand_main.lower()

    phrase = pools.rng.choice(
        INFEASIBLE_EDIT_BANK.get(
            category,
            INFEASIBLE_EDIT_BANK["_default"]
        )
    )

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=job.target_path,
        new_caption=phrase,
        expected_leaf=job.leaf,
    )

STAGE0_DISPATCH: Dict[str, Callable] = {
    "1_a_1_noisy": p_1_a_1_noisy,
    "1_b_1_noisy": p_1_b_1_noisy,
    "1_a_2_heavy_occlusion": p_1_a_2_occ,
    "1_b_2_heavy_occlusion": p_1_b_2_occ,
    "1_a_3_non_fashion": p_1_a_3_nonfash,
    "1_b_3_non_fashion": p_1_b_3_nonfash,
    "3_2_logical_infeasibility": p_3_2_infeasible,
    "5_6_viewpoint": p_5_6_viewpoint,
}