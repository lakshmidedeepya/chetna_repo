"""
perturbation_taxonomy.py
=========================
Single source of truth mapping every leaf flaw category in the FACap audit
taxonomy to:
  - which STAGE generates it (rule-based / text-VLM / generative),
  - which side of the triplet it perturbs (reference image, target image,
    modification text, or a combination),
  - the expected flag_ column(s) the downstream audit pipeline should fire.

Pipeline Flow:
  Clean Triplets -> Rule-Based Engine -> Qwen3-VL Reasoning -> FLUX Kontext -> Taxonomy Validation

Model budget (deliberately kept lightweight, reusing models):
  STAGE_RULE_BASED -> no model; PIL/OpenCV/numpy + dataset lookups.
  STAGE_TEXT_VLM   -> Qwen/Qwen3-VL-8B-Instruct (caption edits, logical flaws, selection, validation).
  STAGE_GENERATIVE -> Qwen/Qwen-Image-Edit (used only when localized semantic edits 
#                       are genuinely required, such as structural changes or attribute-preservation).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional


class Stage(Enum):
    RULE_BASED = "rule_based"      # OpenCV + Templates + Dataset Retrieval
    TEXT_VLM = "text_vlm"          # Qwen3-VL-8B
    GENERATIVE = "generative"      # FLUX.1 Kontext dev


class Side(Enum):
    REFERENCE = "reference"
    TARGET = "target"
    TEXT = "text"
    REFERENCE_AND_TEXT = "reference_and_text"


@dataclass
class CategorySpec:
    leaf: str                      # e.g. "5_5_pose_action"
    section: str                   # e.g. "5_semantic_preservation_failure"
    stage: Stage
    side: Side
    fallback_stage: Optional[Stage] = None   # used if primary stage's op fails
    description: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# The 26 leaf categories, exactly mirroring TAXONOMY_SECTIONS in the base
# pipeline (flaw_audit_pipeline.py). Keep in 1:1 sync with that file.
# ─────────────────────────────────────────────────────────────────────────────
CATEGORY_SPECS: List[CategorySpec] = [
    # ---- 1a / 1b: image quality (single-image perturbations, no model) ----
    CategorySpec("1_a_1_noisy", "1_a_ref_image_quality", Stage.RULE_BASED, Side.REFERENCE,
                 description="Gaussian noise + heavy JPEG re-encode on reference."),
    CategorySpec("1_a_2_heavy_occlusion", "1_a_ref_image_quality", Stage.RULE_BASED, Side.REFERENCE,
                 description="Large opaque patch pasted over reference."),
    CategorySpec("1_a_3_non_fashion", "1_a_ref_image_quality", Stage.RULE_BASED, Side.REFERENCE,
                 description="Reference swapped wholesale for a pooled non-fashion image."),
    CategorySpec("1_b_1_noisy", "1_b_trgt_image_quality", Stage.RULE_BASED, Side.TARGET,
                 description="Gaussian noise + heavy JPEG re-encode on target."),
    CategorySpec("1_b_2_heavy_occlusion", "1_b_trgt_image_quality", Stage.RULE_BASED, Side.TARGET,
                 description="Large opaque patch pasted over target."),
    CategorySpec("1_b_3_non_fashion", "1_b_trgt_image_quality", Stage.RULE_BASED, Side.TARGET,
                 description="Target swapped wholesale for a pooled non-fashion image."),

    # ---- 2: modification text issues (pure text, Qwen3-VL rewrite) ----
    CategorySpec("2_1_contradictory_noisy", "2_modification_text_issues", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction rewritten to contain an internal contradiction."),
    CategorySpec("2_2_subjective_hedge", "2_modification_text_issues", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction rewritten with subjective/vague qualifiers."),
    CategorySpec("2_3_absolute_target_desc", "2_modification_text_issues", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction replaced by a standalone caption of the target (vision-conditioned)."),
    CategorySpec("2_4_underspecified", "2_modification_text_issues", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction rewritten to be open-ended / underconstrained."),

    # ---- 3: logical constraint (R<->M; mostly text, 3.4 also touches R) ----
    CategorySpec("3_1_noop", "3_logical_constraint", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction requests a change to a value the reference already has."),
    CategorySpec("3_2_logical_infeasibility", "3_logical_constraint", Stage.RULE_BASED, Side.TEXT,
                 fallback_stage=Stage.TEXT_VLM,
                 description="Instruction requests a category-incompatible edit (templated, VLM-diversified)."),
    CategorySpec("3_3_spatial_ambiguity", "3_logical_constraint", Stage.TEXT_VLM, Side.TEXT,
                 description="Positional grounding words stripped from an instruction that needs them."),
    CategorySpec("3_4_referential_ambiguity", "3_logical_constraint", Stage.GENERATIVE, Side.REFERENCE_AND_TEXT,
                 description="A second copy of the referenced object is added generatively to the reference; "
                             "instruction becomes non-positional so >1 valid target exists."),
    CategorySpec("3_5_Modtext_Reference_grounding_Failure", "3_logical_constraint", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction targets an attribute known to be absent from the reference."),

    # ---- 4: ModTxt<->Target compliance ----
    CategorySpec("4_1_missing_attribute", "4_ModTxt_Trgt_attribute_compliance", Stage.RULE_BASED, Side.TARGET,
                 description="Target replaced with an unedited copy of the reference; instruction still requests a change."),
    CategorySpec("4_2_value_edit_failure", "4_ModTxt_Trgt_attribute_compliance", Stage.RULE_BASED, Side.TARGET,
                 fallback_stage=Stage.GENERATIVE,
                 description="Target swapped for a donor sample with a different value of the mentioned attribute; "
                             "falls back to a generative recolor when no suitable donor exists in the pool."),
    CategorySpec("4_3_global_edit_failure", "4_ModTxt_Trgt_attribute_compliance", Stage.TEXT_VLM, Side.TEXT,
                 description="Instruction edit that fails to achieve the requested change at the global level."),

    # ---- 5: semantic preservation (R<->M<->T) ----
    CategorySpec("5_1_identity_violation", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Target swapped for an unrelated donor's target (different garment identity)."),
    CategorySpec("5_2_attribute_preservation_failure", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Generative hue/pattern/material shift unrelated to the instruction."),
    CategorySpec("5_3_structural_distortion", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Qwen localized edit generating structural changes to the garment silhouette."),
    CategorySpec("5_4_inter_object_relationship", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="A secondary object is generatively repositioned or altered within the target."),
    CategorySpec("5_5_pose_action", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Qwen-instructed pose/action change, appearance otherwise preserved."),
    CategorySpec("5_6_viewpoint", "5_semantic_preservation_failure", Stage.RULE_BASED, Side.TARGET,
                 fallback_stage=Stage.GENERATIVE,
                 description="Classical affine viewpoint change (rotate/flip/crop-zoom); Qwen alt for camera-angle edits."),
    CategorySpec("5_7_global_environment", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Generative background replacement / environment shift."),
    CategorySpec("5_8_object_count", "5_semantic_preservation_failure", Stage.GENERATIVE, Side.TARGET,
                 description="Generative addition or removal of a secondary object to change count."),
]

CATEGORY_BY_LEAF: Dict[str, CategorySpec] = {c.leaf: c for c in CATEGORY_SPECS}

STAGE_ORDER: List[Stage] = [Stage.RULE_BASED, Stage.TEXT_VLM, Stage.GENERATIVE]


def categories_for_stage(stage: Stage) -> List[CategorySpec]:
    return [c for c in CATEGORY_SPECS if c.stage == stage]


# ─────────────────────────────────────────────────────────────────────────────
# Hand-authored template banks (kept small and diversified further by the
# text-VLM stage rather than used verbatim, to avoid every perturbation of a
# given category looking identical).
# ─────────────────────────────────────────────────────────────────────────────

# category-incompatible edit requests, keyed by garment macro-category
# (cand_main from the loader). Extend freely; used by 3_2_logical_infeasibility.
INFEASIBLE_EDIT_BANK: Dict[str, List[str]] = {
    "dress": ["add long sleeves and a zipper front", "convert this into a two-piece suit with trousers"],
    "pants": ["add a collar and lapels", "make it sleeveless on both legs"],
    "trousers": ["add a hood", "give it a plunging neckline"],
    "shirt": ["remove the sleeves and add wheels on the hem", "turn this into a pair of boots"],
    "top": ["add a waistband with belt loops like trousers", "make it have four sleeves"],
    "skirt": ["add a shirt collar and buttons at the top", "give it long sleeves"],
    "jacket": ["make it backless with a plunging skirt slit", "remove all fabric but keep it wearable"],
    "_default": ["add sleeves made of glass", "make it float without any fabric", "give it a second neckline on the back"],
}

# subjective/vague qualifiers used to seed 2_2_subjective_hedge rewrites.
HEDGE_SEED_PHRASES: List[str] = [
    "make it look cooler", "give it a nicer vibe", "make it more stylish",
    "make it pop a bit more", "give it a fresher feel", "make it look better overall",
]

# words that encode positional/spatial grounding; used to detect instructions
# worth stripping for 3_3_spatial_ambiguity, and to confirm the VLM actually
# removed them.
POSITIONAL_WORDS: List[str] = [
    "left", "right", "top", "bottom", "front", "back", "side", "upper", "lower",
    "above", "below", "near", "next to", "center", "middle", "corner",
]

# a few underspecified / open-ended rewrite seeds for 2_4_underspecified.
UNDERSPECIFIED_SEED_PHRASES: List[str] = [
    "change it so it's not like this anymore", "make it different somehow",
    "just make it better in some way", "change something about it",
]

# ─────────────────────────────────────────────────────────────────────────────
# Attribute-dimension vocabulary shared between Stage 1 and Stage 3 for the
# generative "semantic preservation" categories (5_2, 5_3, 5_5, 5_7, 5_8).
#
# Expanded to mirror the richer key set the downstream audit pipeline
# actually checks (ATTRIBUTE_MANDATORY_KEYS / SEMANTIC_MANDATORY_KEYS in
# flaw_audit_pipeline.py: closure, garment length, pocket, logo/graphic,
# viewpoint, inter-object relationship) rather than our previous narrower
# 13-dim list. A narrower vocabulary was actively harmful here: with only
# 3-6 dims possible per bank, an instruction matching most/all of a bank's
# dims could exclude every template in it, and -- combined with the
# _preservation_clause bug described below -- was producing near-identical
# targets for 5_2/5_3 instead of a real perturbation.
#
# Stage 1 (perturbation_stage1_text.py::_classify_instruction_dims) asks the
# VLM which of these dims the instruction+edit already legitimately covers.
# Stage 3 (perturbation_stage3_generative.py::_pick_prompt /
# _preservation_clause) then (a) avoids picking a perturbation template that
# targets the same dim -- so the injected flaw doesn't re-touch or contradict
# the very change the instruction correctly asked for -- and (b) explicitly
# tells FLUX to leave that dim alone. This is what keeps a preservation-
# failure sample meaningful: target correctly reflects the instruction, and
# ONLY the untouched attributes are what the injected flaw breaks.
# ─────────────────────────────────────────────────────────────────────────────
ALL_ATTRIBUTE_DIMS: List[str] = [
    "color", "material", "pattern", "finish", "closure", "logo",
    "silhouette", "cut", "sleeve_length", "neckline", "hemline",
    "torso_proportion", "garment_length", "pocket",
    "pose", "viewpoint", "background", "object_count", "inter_object_relationship",
]

DIM_DESCRIPTIONS: Dict[str, str] = {
    "color": "its current color",
    "material": "its current material",
    "pattern": "its current pattern",
    "finish": "its current glossy/matte finish",
    "closure": "its current closure (buttons, zip, etc.)",
    "logo": "its current logo or graphic",
    "silhouette": "its current silhouette",
    "cut": "its current cut",
    "sleeve_length": "its current sleeve length",
    "neckline": "its current neckline",
    "hemline": "its current hemline",
    "torso_proportion": "its current torso proportions",
    "garment_length": "its current overall length",
    "pocket": "its current pockets",
    "pose": "the person's current pose",
    "viewpoint": "the current camera viewpoint/angle",
    "background": "the current background",
    "object_count": "the current number of secondary objects",
    "inter_object_relationship": "the current position of other objects relative to the person",
}

# ─────────────────────────────────────────────────────────────────────────────
# Garment vocabulary used to figure out which specific garment an instruction
# is talking about, so generative edits (5_2/5_3/5_5/5_7/5_8) that mention
# "the garment" can be scoped to the right one when an image has more than
# one (e.g. skirt + top in the same shot) instead of ambiguously landing on
# whichever garment FLUX happens to attend to -- an observed failure mode
# where a structural edit meant for "the skirt" changed the shirt instead.
# Ordered most-specific-first so multi-word / narrower terms match before
# broader ones (e.g. "tank top" before "top", "trousers" before a bare "pant").
# ─────────────────────────────────────────────────────────────────────────────
GARMENT_KEYWORDS: List[str] = [
    "tank top", "camisole", "romper", "jumpsuit", "gown", "dress",
    "trousers", "jeans", "leggings", "shorts", "skirt", "pants",
    "blazer", "cardigan", "hoodie", "sweater", "jacket", "coat", "vest",
    "blouse", "shirt", "top",
]

# Garments that can plausibly have sleeves/a neckline -- keeps
# STRUCTURAL_PROMPTS from proposing a sleeve or neckline edit on a
# bottom-wear-only garment like a skirt or trousers.
UPPER_BODY_GARMENTS = {
    "tank top", "camisole", "romper", "jumpsuit", "gown", "dress",
    "blazer", "cardigan", "hoodie", "sweater", "jacket", "coat", "vest",
    "blouse", "shirt", "top",
}

LOWER_BODY_GARMENTS = {"trousers", "jeans", "leggings", "shorts", "skirt", "pants"}

# Garments where shortening overall length risks crossing into a different
# garment identity entirely (pants -> shorts) rather than a within-category
# structural variation (a mini vs. maxi skirt is still unambiguously "a
# skirt"). Used to keep 5_3_structural_distortion from proposing an edit
# that isn't really a *distortion* of the garment anymore but a different
# garment -- e.g. shortening trousers into what would effectively be shorts.
LENGTH_SHORTENING_UNSAFE = {"trousers", "jeans", "leggings", "pants"}