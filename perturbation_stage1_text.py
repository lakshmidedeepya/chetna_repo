"""
perturbation_stage1_text.py
=============================
Text VLM rewrites via Qwen3-VL-8B, alongside Pre-Checks for generative tasks.
"""

import json
import re
from typing import Callable, Dict, Optional
from perturbation_engine import DatasetPools, PerturbationJob, PerturbationResult, load_rgb
from perturbation_taxonomy import (
    HEDGE_SEED_PHRASES, UNDERSPECIFIED_SEED_PHRASES, POSITIONAL_WORDS,
    ALL_ATTRIBUTE_DIMS, GARMENT_KEYWORDS,
)
from model_managers import TextRewriterVLM
import re

# Optional failsafe to clean LLM/VLM metadata or brackets if generated
def _clean(text: str) -> str:
    return re.sub(r'\[.*?\]', '', text).strip(' "\'\n')

def _rewrite(vlm: TextRewriterVLM, caption: str, directive: str, image=None) -> str:
    prompt = f"Rewrite this instruction so it {directive}. Output ONLY the new instruction:\n'{caption}'"
    return vlm.rewrite(prompt, images=[image] if image else None, max_new_tokens=64).strip('"').strip()

def p_2_1_contradictory_noisy(job, pools, vlm): 
    directive = (
        "rewrite the caption so that it contains a clear internal contradiction "
        "(e.g., claiming two mutually exclusive features like smooth yet rough, or solid color yet multi-patterned). "
        "Output ONLY the final revised caption as natural text. "
        "Do NOT include explanations, system tags, metadata, or square brackets []."
    )
    
    rewritten_caption = _rewrite(vlm, job.caption, directive)
    
    return PerturbationResult(
        job, 
        job.candidate_path, 
        job.target_path, 
        rewritten_caption, 
        job.leaf
    )

def p_2_2_subjective_hedge(job, pools, vlm):
    """
    Fixes over-poetic / rambling generations.
    Forces concise, subjective slang/hedges (e.g., 'make it cooler', 'more stylish') 
    without generating long descriptive paragraphs.
    """
    directive = (
        "rewrite the caption to replace concrete visual descriptors with concise, "
        "vague subjective hedge terms (e.g., 'make it cooler', 'give it a sleeker vibe', 'looks more stylish'). "
        "Keep the revised caption short, natural, and simple. "
        "Do NOT write long rambling descriptions or include square brackets []. "
        "Output ONLY the revised caption."
    )
    raw_res = _rewrite(vlm, job.caption, directive)
    return PerturbationResult(job, job.candidate_path, job.target_path, _clean(raw_res), job.leaf)

def p_2_3_absolute_target_desc(job, pools, vlm): 
    cap = vlm.rewrite("Write a standalone absolute caption describing this garment instead of describing a relative edit. Do NOT phrase it as an instruction.", 
                      images=[load_rgb(job.target_path)])
    return PerturbationResult(job, job.candidate_path, job.target_path, cap.strip('"').strip(), job.leaf)

def p_2_4_underspecified(job, pools, vlm):
    """
    Fixes verbatim copying of prompt examples like 'Modify pattern'.
    Instructs the VLM to dynamically make the given caption underspecified.
    """
    directive = (
        "rewrite the caption so it is severely underspecified and vague, removing target constraints "
        "(e.g., reducing precise attribute instructions down to generic requests like 'change the skirt' or 'modify texture'). "
        "Do NOT copy example phrases verbatim—apply this vagueness dynamically to the specific garment in the caption. "
        "Output ONLY the revised caption."
    )
    raw_res = _rewrite(vlm, job.caption, directive)
    return PerturbationResult(job, job.candidate_path, job.target_path, _clean(raw_res), job.leaf)

def p_3_1_noop(job, pools, vlm):
    """
    Fixes the issue where the original instruction was returned completely unchanged.
    Forces the VLM to output an ACTIVE request, but one that asks to change an 
    attribute to a value the candidate image ALREADY possesses.
    """
    directive = (
        "rewrite the caption as an explicit action/modification request that asks to change an attribute "
        "to a feature or value that the reference/candidate image ALREADY HAS (e.g., asking to 'make the skirt brown' "
        "when the reference skirt is already brown). "
        "Do NOT return the original text unchanged. Output an active request for a redundant change. "
        "Output ONLY the revised caption."
    )
    raw_res = _rewrite(vlm, job.caption, directive)
    return PerturbationResult(job, job.candidate_path, job.target_path, _clean(raw_res), job.leaf)

def p_3_2_spatial_ambiguity(job, pools, vlm):
    """
    Fixes missing spatial ambiguity.
    Explicitly forces the removal or replacement of precise positional terms 
    ('front', 'back', 'left', 'right', 'top', 'bottom') with ambiguous terms.
    """
    directive = (
        "rewrite the caption to create spatial ambiguity by explicitly removing or stripping out precise "
        "positional words (such as 'front', 'back', 'left', 'right', 'top', 'bottom'). "
        "Replace them with ambiguous phrases (e.g., 'move the logo to the side', 'place the slit somewhere on the skirt') "
        "or omit the location entirely so the placement is ungrounded. "
        "Output ONLY the revised caption."
    )
    raw_res = _rewrite(vlm, job.caption, directive)
    return PerturbationResult(job, job.candidate_path, job.target_path, _clean(raw_res), job.leaf)

def p_3_5_grounding_failure(job, pools, vlm):
    """
    Fixes the issue where target and candidate attributes were swapped instead of introducing a non-existent feature.
    Ensures the instruction references an attribute that is COMPLETELY ABSENT from the candidate image.
    """
    directive = (
        "rewrite the caption to create a reference grounding failure by referring to a feature, pattern, or item "
        "as being on the reference/candidate image that DOES NOT EXIST on the candidate image at all "
        "(e.g., saying 'instead of the leather belt' or 'remove the hood' when the candidate image has no belt/hood). "
        "Do NOT simply swap the target and candidate features. Introduce a completely fabricated baseline attribute. "
        "Output ONLY the revised caption."
    )
    raw_res = _rewrite(vlm, job.caption, directive)
    return PerturbationResult(job, job.candidate_path, job.target_path, _clean(raw_res), job.leaf)
def p_4_1_missing(job, pools, vlm):
    return PerturbationResult(job, job.candidate_path, job.target_path, 
                              _rewrite(vlm, job.caption, "creates a missing attribute or constraint inthe target"), 
                              job.leaf)

def p_4_2_value_fail(job, pools, vlm):
    return PerturbationResult(job, job.candidate_path, job.target_path, 
                              _rewrite(vlm, job.caption, "fails to specify a valid value for an attribute in the target (e.g., asking for a color that is not in the target image)"), 
                              job.leaf)

def p_4_3_global_edit_fail(job, pools, vlm):
    return PerturbationResult(job, job.candidate_path, job.target_path, 
                              _rewrite(vlm, job.caption, "adds some extra condition on background or other global edit that is not present in the target image"), 
                              job.leaf)


STAGE1_DISPATCH: Dict[str, Callable] = {
    "2_1_contradictory_noisy": p_2_1_contradictory_noisy, 
    "2_2_subjective_hedge": p_2_2_subjective_hedge,
    "2_3_absolute_target_desc": p_2_3_absolute_target_desc, 
    "2_4_underspecified": p_2_4_underspecified,
    "3_1_noop": p_3_1_noop, 
    "3_3_spatial_ambiguity": p_3_2_spatial_ambiguity, 
    "3_5_Modtext_Reference_grounding_Failure": p_3_5_grounding_failure,
    "4_1_missing_attribute": p_4_1_missing,
    "4_2_value_edit_failure": p_4_2_value_fail,
    "4_3_global_edit_failure": p_4_3_global_edit_fail
}

# =============================================================================
# PRE-CHECKS FOR GENERATIVE TASKS (Runs in Stage 1)
# =============================================================================

def _detect_existing_object(vlm: TextRewriterVLM, job: PerturbationJob) -> Optional[str]:
    """
    Looks for ONE clearly visible secondary object already in the target
    image. Shared by both 5_4 (which needs an existing object to reposition)
    and 5_8 (which can now optionally REMOVE an existing object instead of
    only ever adding more -- see precheck_5_8_object_count).
    """
    pre_prompt = """
    Analyze the reference image.

    Find ONE clearly visible secondary object that already exists
    in the image and whose spatial relationship to the person or
    another object can reasonably be changed.

    Do NOT invent an object.

    Return ONLY valid JSON:

    {"exists": true, "object": "handbag"}

    or:

    {"exists": false}
    """
    try:
        image = load_rgb(job.target_path)
        answer = vlm.rewrite(pre_prompt, images=[image], max_new_tokens=64)

        match = re.search(r"\{.*\}", answer, re.DOTALL)
        if not match:
            return None

        data = json.loads(match.group(0))
        if not data.get("exists", False):
            return None

        obj = data.get("object")
        if not obj or not isinstance(obj, str) or obj.lower() in {"unknown", "none", "null"}:
            return None
        return obj

    except Exception as e:
        print(f"[Pre-Check] object detection failed for triplet {job.triplet_id}: {e}")
        return None


def precheck_5_4_inter_object_relationship(
    job: PerturbationJob,
    vlm: TextRewriterVLM,
) -> bool:
    """
    Analyzes whether an image contains a secondary object suitable for 5.4.
    If true, attaches metadata to the job so FLUX knows exactly what to edit.
    """
    try:
        obj = _detect_existing_object(vlm, job)
        if not obj:
            return False

        if not hasattr(job, "metadata") or not isinstance(job.metadata, dict):
            job.metadata = {}

        job.metadata["relationship_object"] = obj
        return True

    except Exception as e:
        print(f"[Pre-Check] 5_4 failed for triplet {job.triplet_id}: {e}")
        return False


def _extract_target_garment(caption: str) -> Optional[str]:
    """
    Deterministic keyword scan for which specific garment the instruction
    names (e.g. "the skirt is shorter..." -> "skirt"), so Stage 3 can scope
    a generative edit to that garment instead of ambiguously saying "the
    garment" when an image shows more than one (e.g. a skirt + a top in the
    same outfit shot -- an observed failure mode where a structural edit
    meant for "the skirt" changed the shirt's sleeves instead).

    GARMENT_KEYWORDS is ordered most-specific-first so compound terms
    ("tank top") win over their generic substrings ("top"). Deterministic
    on purpose -- FACap captions consistently name the garment explicitly
    (every example instruction we've seen opens with "the <garment> is..."),
    so this is more reliable than another fallible VLM JSON round-trip.
    """
    if not caption:
        return None
    lowered = caption.lower()
    for kw in GARMENT_KEYWORDS:
        if kw in lowered:
            return kw
    return None


def _classify_instruction_dims(vlm: TextRewriterVLM, job: PerturbationJob) -> set:
    """
    Figures out which attribute categories the ALREADY-CORRECT edit
    (candidate -> target, as instructed by job.caption) actually changed.

    This is the precondition the generative categories 5_2/5_3/5_5/5_7/5_8
    were missing: their Stage-2 perturbation should only touch attributes
    the instruction did NOT ask about. If a category's injected flaw
    re-touches (or contradicts) the dimension the instruction legitimately
    changed -- e.g. instruction says "make it blue", target is a blue floral
    dress, and 5_2 then also tries to change the color -- the sample stops
    testing "did the edit preserve everything else" and just becomes a
    confusing double-edit. The intuition: the target should still correctly
    reflect the instruction, and ONLY the untouched attributes are what the
    injected flaw is allowed to break.

    Compares the candidate and target images directly (more reliable than
    parsing job.caption alone, which can be terse/underspecified, e.g.
    "Modify pattern"), cross-referenced against the instruction text.
    """
    dims_list = ", ".join(ALL_ATTRIBUTE_DIMS)
    prompt = f"""
Image 1 is a reference photo. Image 2 is the same garment/person after this
edit instruction was applied: "{job.caption}"

From this list of attribute categories: {dims_list}
Which ones actually differ between image 1 and image 2?

Return ONLY valid JSON:
{{"dims": ["<matching category>", ...]}}
Use an empty list if none clearly differ.
"""
    try:
        ref = load_rgb(job.candidate_path)
        tgt = load_rgb(job.target_path)
        answer = vlm.rewrite(prompt, images=[ref, tgt], max_new_tokens=64)

        match = re.search(r"\{.*\}", answer, re.DOTALL)
        if not match:
            return set()

        data = json.loads(match.group(0))
        dims = data.get("dims", [])
        if not isinstance(dims, list):
            return set()

        return {d for d in dims if isinstance(d, str) and d in ALL_ATTRIBUTE_DIMS}

    except Exception as e:
        print(f"[Pre-Check] instruction-dim classification failed for triplet {job.triplet_id}: {e}")
        return set()


def precheck_instruction_attribute_dims(job: PerturbationJob, vlm: TextRewriterVLM) -> bool:
    """
    Shared Stage-1 precondition for 5_2_attribute_preservation_failure,
    5_3_structural_distortion, 5_5_pose_action, and 5_7_global_environment
    (5_8_object_count uses precheck_5_8_object_count below, which wraps
    this same logic and adds an object-removal check). Stores:
      - job.metadata['excluded_dims']: dims the instruction already covers
        (see _classify_instruction_dims), so Stage 3's _pick_prompt /
        _preservation_clause avoid re-touching or contradicting them.
      - job.metadata['target_garment']: which specific garment (if any) the
        instruction names, so Stage 3 can scope an edit to it and protect
        every other garment in the shot instead of saying generic "the
        garment" when there's more than one in frame.

    Unlike precheck_5_4_inter_object_relationship, this doesn't really "fail"
    on legitimate images -- an empty excluded set / no garment name found are
    both normal, valid results, they just mean less filtering happens. It
    only returns False if job.metadata itself can't be set up, matching
    5_4's posture of failing closed on a hard error.
    """
    try:
        excluded = _classify_instruction_dims(vlm, job)
        target_garment = _extract_target_garment(job.caption)
        if not hasattr(job, "metadata") or not isinstance(job.metadata, dict):
            job.metadata = {}
        job.metadata["excluded_dims"] = sorted(excluded)
        job.metadata["target_garment"] = target_garment
        return True
    except Exception as e:
        print(f"[Pre-Check] attribute-dim exclusion failed for triplet {job.triplet_id}: {e}")
        return False


def precheck_5_8_object_count(job: PerturbationJob, vlm: TextRewriterVLM) -> bool:
    """
    5_8's taxonomy definition is "the number of objects in the scene is
    unintentionally increased OR decreased" -- but the old Stage-3 prompt
    bank only ever added objects, never removed one, so "decreased" was
    never actually exercised. This precheck additionally looks for an
    existing secondary object (reusing _detect_existing_object, the same
    detector 5_4 uses) so Stage 3 (p_5_8_object_count) can choose to REMOVE
    it instead of only adding more. If nothing removable is found, Stage 3
    still proceeds -- it just always adds in that case, same as before.
    """
    try:
        if not precheck_instruction_attribute_dims(job, vlm):
            return False
        job.metadata["existing_secondary_object"] = _detect_existing_object(vlm, job)
        return True
    except Exception as e:
        print(f"[Pre-Check] 5_8 object-count pre-check failed for triplet {job.triplet_id}: {e}")
        return False


PRECHECK_DISPATCH: Dict[str, Callable] = {
    "5_4_inter_object_relationship": precheck_5_4_inter_object_relationship,
    "5_2_attribute_preservation_failure": precheck_instruction_attribute_dims,
    "5_3_structural_distortion": precheck_instruction_attribute_dims,
    "5_5_pose_action": precheck_instruction_attribute_dims,
    "5_7_global_environment": precheck_instruction_attribute_dims,
    "5_8_object_count": precheck_5_8_object_count,
}