"""
perturbation_stage2_segment.py
================================
Category functions that need Sam3Segmenter (loaded once for the whole
Stage-2 backlog). SAM 3 supplies the *mask*; wherever a hole needs filling
after cutting an object out, we use classical `cv2.inpaint` (Telea) rather
than reaching for the generative model -- it's a 100-year-old-idea, zero-VRAM
classical algorithm that works fine on the mostly-plain backgrounds typical
of fashion product photography, and keeps FLUX Kontext reserved for edits
that genuinely need pixel synthesis rather than hole-filling.
"""

import random
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from perturbation_engine import (
    DatasetPools, PerturbationJob, PerturbationResult, composite_on_background,
    extract_cutout_rgba, hue_shift_within_mask, elastic_warp_within_mask,
    load_rgb, paste_cutout, sample_pool_image, sample_same_category_donor,
    sample_unrelated_donor, save_result_image,
)
from model_managers import Sam3Segmenter

# Non-positional, single-attribute requests used for 3_4_referential_ambiguity
# -- deliberately generic so that whichever of the (now duplicated) objects
# the instruction "matches" is genuinely ambiguous.
GENERIC_AMBIGUOUS_INSTRUCTIONS: List[str] = [
    "make it yellow", "change the color to red", "make the fabric denim",
    "add a floral pattern", "make it more sparkly",
]


def inpaint_remove(img: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.asarray(img)
    mask_u8 = (mask.astype(np.uint8)) * 255
    mask_u8 = cv2.dilate(mask_u8, np.ones((5, 5), np.uint8), iterations=2)  # cover mask edge halo
    filled = cv2.inpaint(arr, mask_u8, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
    return Image.fromarray(filled)


def _best_instance(sam: Sam3Segmenter, image: Image.Image, prompts: List[str], min_score: float = 0.35):
    for prompt in prompts:
        instances = sam.segment(image, prompt)
        if instances and instances[0]["score"] >= min_score:
            return prompt, instances[0]
    return None, None


def p_3_4_referential_ambiguity(job: PerturbationJob, pools: DatasetPools, sam: Sam3Segmenter) -> PerturbationResult:
    ref_img = load_rgb(job.candidate_path)
    prompt, inst = _best_instance(sam, ref_img, [job.cand_main, "clothing item", "garment"])
    if inst is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="SAM3 found no segmentable garment in reference")
    cutout, (x0, y0, x1, y1) = extract_cutout_rgba(ref_img, inst["mask"])
    w, h = ref_img.size
    cw, ch = cutout.size
    # Paste a duplicate in whichever horizontal half has more room, so both
    # instances are visible (this is what actually creates >1 valid target).
    new_x = 10 if x0 > w / 2 else max(w - cw - 10, 0)
    new_y = max(min(y0, h - ch), 0)
    duplicated = paste_cutout(ref_img, cutout, (new_x, new_y))
    out_path = save_result_image(duplicated, pools, job, "ref_duplicated_object")
    new_caption = pools.rng.choice(GENERIC_AMBIGUOUS_INSTRUCTIONS)
    return PerturbationResult(job, out_path, job.target_path, new_caption, job.leaf,
                               notes=f"duplicated SAM3 instance of prompt='{prompt}'")


def p_5_2_attribute_preservation_failure(job: PerturbationJob, pools: DatasetPools,
                                          sam: Sam3Segmenter) -> PerturbationResult:
    tgt_img = load_rgb(job.target_path)
    prompt, inst = _best_instance(sam, tgt_img, [job.tgt_main, "garment", "clothing"])
    if inst is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="SAM3 found no segmentable garment in target")
    hue_shift = pools.rng.uniform(45, 160)
    shifted = hue_shift_within_mask(tgt_img, inst["mask"], hue_shift_degrees=hue_shift)
    out_path = save_result_image(shifted, pools, job, "tgt_attr_drift")
    return PerturbationResult(job, job.candidate_path, out_path, job.caption, job.leaf,
                               notes=f"hue-shifted {hue_shift:.0f} deg within '{prompt}' mask, unrelated to instruction")


def p_5_3_structural_distortion(job: PerturbationJob, pools: DatasetPools, sam: Sam3Segmenter) -> PerturbationResult:
    tgt_img = load_rgb(job.target_path)
    prompt, inst = _best_instance(sam, tgt_img, [job.tgt_main, "garment", "clothing"])
    if inst is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="SAM3 found no segmentable garment in target; "
                                                    "consider the Stage3/Kontext fallback for this sample")
    warped = elastic_warp_within_mask(tgt_img, inst["mask"], rng_seed=job.triplet_id)
    out_path = save_result_image(warped, pools, job, "tgt_structural_distortion")
    return PerturbationResult(job, job.candidate_path, out_path, job.caption, job.leaf)


def p_5_4_inter_object_relationship(job: PerturbationJob, pools: DatasetPools,
                                     sam: Sam3Segmenter) -> PerturbationResult:
    tgt_img = load_rgb(job.target_path)
    prompt, inst = _best_instance(sam, tgt_img, pools.object_donor_prompts, min_score=0.35)

    if inst is not None:
        # A secondary object already exists in the scene: cut it, inpaint the
        # hole it leaves, and re-paste it at a clearly different position
        # relative to the main subject -- a genuine reposition.
        cutout, (x0, y0, x1, y1) = extract_cutout_rgba(tgt_img, inst["mask"])
        healed = inpaint_remove(tgt_img, inst["mask"])
        w, h = healed.size
        new_x = max(w - cutout.size[0] - 15, 0) if x0 < w / 2 else 15
        new_y = max(h - cutout.size[1] - 15, 0)
        out_img = paste_cutout(healed, cutout, (new_x, new_y))
        note = f"repositioned existing '{prompt}' instance"
    else:
        # Nothing suitable already present: introduce a secondary object from
        # a donor image instead. Still a valid inter-object-relationship
        # change (a new spatial relationship appears), just via a different
        # mechanism -- documented so recall analysis can separate the two.
        donor = sample_unrelated_donor(pools, job.triplet_id, pools.rng)
        if donor is None:
            return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf, ok=False)
        donor_img = load_rgb(donor["target_path"])
        d_prompt, d_inst = _best_instance(sam, donor_img, pools.object_donor_prompts, min_score=0.3)
        if d_inst is None:
            return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                       ok=False, notes="no donor object found either")
        cutout, _ = extract_cutout_rgba(donor_img, d_inst["mask"])
        w, h = tgt_img.size
        out_img = paste_cutout(tgt_img, cutout, (pools.rng.randint(0, max(w - cutout.size[0], 1)),
                                                  pools.rng.randint(0, max(h - cutout.size[1], 1))))
        note = f"introduced donor '{d_prompt}' object (no existing secondary object found)"

    out_path = save_result_image(out_img, pools, job, "tgt_inter_object")
    return PerturbationResult(job, job.candidate_path, out_path, job.caption, job.leaf, notes=note)


def p_5_7_global_environment(job: PerturbationJob, pools: DatasetPools, sam: Sam3Segmenter) -> PerturbationResult:
    if not pools.background_pool:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="no --background_pool supplied; skipped")
    tgt_img = load_rgb(job.target_path)
    prompt, inst = _best_instance(sam, tgt_img, ["person", "model wearing clothes", job.tgt_main])
    if inst is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="SAM3 found no foreground subject to isolate")
    h, w = inst["mask"].shape
    full_alpha = (inst["mask"].astype(np.uint8) * 255)
    fg_rgba = Image.fromarray(np.dstack([np.asarray(tgt_img), full_alpha]), mode="RGBA")
    bg_path = sample_pool_image(pools.background_pool, pools.rng)
    bg_img = load_rgb(bg_path).resize((w, h))
    composited = composite_on_background(fg_rgba, bg_img)
    out_path = save_result_image(composited, pools, job, "tgt_new_background")
    return PerturbationResult(job, job.candidate_path, out_path, job.caption, job.leaf)


def p_5_8_object_count(job: PerturbationJob, pools: DatasetPools, sam: Sam3Segmenter) -> PerturbationResult:
    """Default direction is count+1 (cut a donor object, paste it into the
    target) -- cheaper and more reliable than count-1, which would need a
    clean removal (see the 5_4 reposition path for the inpaint approach if
    you want to extend this to a count-1 variant)."""
    donor = sample_unrelated_donor(pools, job.triplet_id, pools.rng)
    if donor is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf, ok=False)
    donor_img = load_rgb(donor["target_path"])
    prompt, inst = _best_instance(sam, donor_img, pools.object_donor_prompts, min_score=0.3)
    if inst is None:
        return PerturbationResult(job, job.candidate_path, job.target_path, job.caption, job.leaf,
                                   ok=False, notes="no donor object found")
    cutout, _ = extract_cutout_rgba(donor_img, inst["mask"])
    tgt_img = load_rgb(job.target_path)
    w, h = tgt_img.size
    cw, ch = cutout.size
    pos = (max(w - cw - 10, 0), max(h - ch - 10, 0))  # bottom-right corner, usually clear of the subject
    out_img = paste_cutout(tgt_img, cutout, pos)
    out_path = save_result_image(out_img, pools, job, "tgt_object_added")
    return PerturbationResult(job, job.candidate_path, out_path, job.caption, job.leaf,
                               notes=f"added donor '{prompt}' object (count+1)")


STAGE2_DISPATCH: Dict[str, Callable] = {
    "3_4_referential_ambiguity": p_3_4_referential_ambiguity,
    "5_2_attribute_preservation_failure": p_5_2_attribute_preservation_failure,
    "5_3_structural_distortion": p_5_3_structural_distortion,
    "5_4_inter_object_relationship": p_5_4_inter_object_relationship,
    "5_7_global_environment": p_5_7_global_environment,
    "5_8_object_count": p_5_8_object_count,
}
