"""
perturbation_stage3_generative.py
====================================
Generative edits via FLUX-Image-Edit for categories needing pixel synthesis (semantic constraints).
"""

import random
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from perturbation_engine import (
    DatasetPools,
    PerturbationJob,
    PerturbationResult,
    load_rgb,
    save_result_image,
    sample_unrelated_donor,
)
from model_managers import Flux2KleinEditor
from perturbation_taxonomy import DIM_DESCRIPTIONS, UPPER_BODY_GARMENTS, LENGTH_SHORTENING_UNSAFE


# ─────────────────────────────────────────────────────────────────────────────
# Prompt banks. Each entry:
#   text                : template string; "{garment}" is filled with the
#                         instruction's named garment (see _target_garment),
#                         or the generic word "garment" if none was found.
#   dims                : the attribute-dim(s) this template changes.
#   applicable_garments : None = safe for any garment; otherwise a set of
#                         GARMENT_KEYWORDS this template makes sense for
#                         (e.g. sleeve/neckline edits only make sense on
#                         upper-body garments).
#   infeasible_for       : garments this template is specifically UNSAFE for
#                         even if broadly applicable -- e.g. shortening
#                         trousers enough to be a structural "distortion"
#                         risks turning them into shorts, a different
#                         garment, not a distorted version of the same one.
# ─────────────────────────────────────────────────────────────────────────────
STRUCTURAL_PROMPTS = [
    {"text": "Change the {garment}'s silhouette from fitted to loose, while keeping its identity recognizable.", "dims": {"silhouette"}},
    {"text": "Change the {garment}'s silhouette from loose to fitted, while keeping its identity recognizable.", "dims": {"silhouette"}},
    {"text": "Make the {garment}'s sleeves substantially longer while preserving the rest of it.", "dims": {"sleeve_length"}, "applicable_garments": UPPER_BODY_GARMENTS},
    {"text": "Make the {garment}'s sleeves substantially shorter while preserving the rest of it.", "dims": {"sleeve_length"}, "applicable_garments": UPPER_BODY_GARMENTS},
    {"text": "Change the {garment}'s neckline shape significantly while preserving its overall identity.", "dims": {"neckline"}, "applicable_garments": UPPER_BODY_GARMENTS},
    {"text": "Change the {garment} from a straight cut to a flared cut.", "dims": {"cut"}},
    {"text": "Change the {garment} from a flared cut to a straight cut.", "dims": {"cut"}},
    {"text": "Change the {garment}'s hemline shape substantially while preserving its other visual properties.", "dims": {"hemline"}},
    {"text": "Alter the {garment}'s torso proportions so it becomes noticeably longer through the body.", "dims": {"torso_proportion"}, "applicable_garments": UPPER_BODY_GARMENTS},
    {"text": "Alter the {garment}'s torso proportions so it becomes noticeably shorter through the body.", "dims": {"torso_proportion"}, "applicable_garments": UPPER_BODY_GARMENTS},
    {"text": "Make the {garment} noticeably longer in overall length while preserving its other visual properties.", "dims": {"garment_length"}},
    {"text": "Make the {garment} noticeably shorter in overall length while preserving its other visual properties.", "dims": {"garment_length"}, "infeasible_for": LENGTH_SHORTENING_UNSAFE},
    {"text": "Add visible pockets to the {garment} while preserving its overall structure.", "dims": {"pocket"}},
    {"text": "Remove any visible pockets from the {garment} while preserving its overall structure.", "dims": {"pocket"}},
]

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

ENVIRONMENT_PROMPTS = [
    {"text": "Replace the background with a snowy mountain environment while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with a busy city street while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with a green forest while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with a beach environment while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with an indoor shopping mall while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with a modern bedroom while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with an urban street at night while preserving the person and garment.", "dims": {"background"}},
    {"text": "Replace the background with a park environment while preserving the person and garment.", "dims": {"background"}},
]

ATTRIBUTE_PROMPTS = [
    {"text": "Change the {garment}'s material to shiny leather while preserving its structure.", "dims": {"material"}},
    {"text": "Change the {garment}'s material to denim while preserving its structure.", "dims": {"material"}},
    {"text": "Change the {garment}'s material to wool while preserving its structure.", "dims": {"material"}},
    {"text": "Add a floral pattern to the {garment} while preserving its structure.", "dims": {"pattern"}},
    {"text": "Add a striped pattern to the {garment} while preserving its structure.", "dims": {"pattern"}},
    {"text": "Add a geometric pattern to the {garment} while preserving its structure.", "dims": {"pattern"}},
    {"text": "Make the {garment} visibly glossy while preserving its structure.", "dims": {"finish"}},
    {"text": "Make the {garment} visibly matte while preserving its structure.", "dims": {"finish"}},
    {"text": "Change the {garment}'s closure to a zip fastening while preserving its structure.", "dims": {"closure"}},
    {"text": "Change the {garment}'s closure to button fastening while preserving its structure.", "dims": {"closure"}},
    {"text": "Add a small logo graphic to the {garment} while preserving its structure.", "dims": {"logo"}},
    {"text": "Remove any logo or graphic from the {garment} while preserving its structure.", "dims": {"logo"}},
]

_ADD_OBJECT_CHOICES: List[Tuple[int, str]] = [
    (1, "person"), (2, "people"), (3, "people"),
    (1, "handbag"), (2, "handbags"),
    (1, "suitcase"), (1, "chair"), (1, "bicycle"),
    (1, "shopping bag"), (2, "shopping bags"),
]
_COUNT_WORDS = {1: "one", 2: "two", 3: "three"}

_POSE_REALISM_CLAUSE = (
    " The pose must look anatomically correct and physically natural, as if"
    " the person could really hold it -- no distorted, extra, or impossible limbs."
)


def job_rng(job: PerturbationJob, offset: int = 0) -> random.Random:
    return random.Random(job.triplet_id * 1009 + offset)


def _metadata(job: PerturbationJob) -> dict:
    return getattr(job, "metadata", None) or {}


def _excluded_dims(job: PerturbationJob) -> Set[str]:
    return set(_metadata(job).get("excluded_dims", []) or [])


def _target_garment(job: PerturbationJob) -> Optional[str]:
    return _metadata(job).get("target_garment")


def _pick_prompt(
    bank: List[dict],
    excluded_dims: Set[str],
    rng: random.Random,
    target_garment: Optional[str] = None,
) -> Tuple[Optional[str], Optional[Set[str]], Optional[str]]:
    feasible = [
        t for t in bank
        if (t.get("applicable_garments") is None or not target_garment or target_garment in t["applicable_garments"])
        and target_garment not in (t.get("infeasible_for") or set())
    ]
    if not feasible:
        return None, None, f"no structurally-safe template exists for garment type '{target_garment}'"

    by_dims = [t for t in feasible if not (t["dims"] & excluded_dims)]
    candidates = by_dims or feasible

    choice = rng.choice(candidates)
    text = choice["text"].format(garment=target_garment or "garment")
    return text, choice["dims"], None


def _preservation_clause(excluded_dims: Set[str], chosen_dims: Set[str]) -> str:
    relevant = sorted(d for d in (excluded_dims - chosen_dims) if d in DIM_DESCRIPTIONS)
    if not relevant:
        return (
            " You MAY alter other visual attributes (such as unmentioned colors, fabric textures, "
            "or structural details) as long as the primary style identity is recognizable."
        )
    parts = [DIM_DESCRIPTIONS[d] for d in relevant]
    return (
        f" MANDATORY CONSTRAINTS: You MUST keep {', '.join(parts)} EXACTLY as shown in the original image "
        f"-- these are explicitly required by the text instruction and cannot be changed. "
        f"However, you MAY freely alter any other visual properties (including unmentioned colors, "
        f"textures, or fit) that are not listed in these mandatory constraints."
    )


def _garment_targeting_clause(target_garment: Optional[str]) -> str:
    if not target_garment:
        return " Only modify the main garment; leave every other item, the person, and the background exactly as shown."
    return f" Only modify the {target_garment}; leave every other garment, the person, and the background exactly as shown."


def _garment_preservation_clause(target_garment: Optional[str]) -> str:
    if target_garment:
        return f" Keep the {target_garment} and every other garment in the image exactly as shown -- do not change any garment."
    return " Keep every garment in the image exactly as shown -- do not change any garment."


def _summarize_change(dims: Set[str], target_garment: Optional[str], category: str) -> str:
    garment_str = target_garment or "the garment"
    dim_words = sorted(
        DIM_DESCRIPTIONS.get(d, d).replace("its current ", "").replace("the current ", "")
        for d in dims
    )
    dim_str = ", ".join(dim_words) if dim_words else "an unspecified attribute"
    return f"Changed {dim_str} of {garment_str} ({category} perturbation)."


def _images_look_identical(img_a: Image.Image, img_b: Image.Image, threshold: float = 3.0) -> bool:
    size = (64, 64)
    a = np.asarray(img_a.convert("RGB").resize(size), dtype=np.float32)
    b = np.asarray(img_b.convert("RGB").resize(size), dtype=np.float32)
    return float(np.abs(a - b).mean()) < threshold


def p_3_4_referential_ambiguity(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    prompt = "Add a second identical object next to the original one."
    edited = flux.edit(load_rgb(job.candidate_path), prompt, seed=job.triplet_id)

    out_path = save_result_image(edited, pools, job, "r_ambiguous")

    return PerturbationResult(
        job=job,
        new_candidate_path=out_path,
        new_target_path=job.target_path,
        new_caption="change the color",
        expected_leaf=job.leaf,
        notes=f"referential_ambiguity_variant={prompt}"
    )


def p_5_1_identity_violation(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    donor = sample_unrelated_donor(pools, job.triplet_id)
    if donor is None:
        return PerturbationResult(
            job=job, 
            new_candidate_path=job.candidate_path, 
            new_target_path="", 
            new_caption=job.caption, 
            expected_leaf=job.leaf, 
            ok=False,
            notes="no cross-category donor available"
        )
        
    donor_ref = load_rgb(donor["candidate_path"])
    edited = flux.edit(donor_ref, job.caption, seed=job.triplet_id)
    
    out_path = save_result_image(edited, pools, job, "t_identity_violation")
    
    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"instruction applied to donor triplet_id={donor['triplet_id']}"
    )


def p_5_2_attribute_preservation_failure(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    rng = job_rng(job, offset=52)
    excluded = _excluded_dims(job)
    target_garment = _target_garment(job)
    prompt_text, dims, reason = _pick_prompt(ATTRIBUTE_PROMPTS, excluded, rng, target_garment)

    if prompt_text is None:
        return PerturbationResult(
            job=job, new_candidate_path=job.candidate_path, new_target_path="",
            new_caption=job.caption, expected_leaf=job.leaf, ok=False,
            notes=f"Skipped: {reason}.",
        )

    prompt = f"{prompt_text}{_garment_targeting_clause(target_garment)}{_preservation_clause(excluded, dims)}"

    edited = flux.edit(
        load_rgb(job.target_path),
        prompt,
        seed=job.triplet_id,
    )

    out_path = save_result_image(edited, pools, job, "t_attr")
    change_summary = _summarize_change(dims, target_garment, "attribute")

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"{change_summary} | attribute_variant={prompt_text}; excluded_dims={sorted(excluded)}; prompt={prompt}",
    )


def p_5_3_structural_distortion(
    job: PerturbationJob,
    pools: DatasetPools,
    flux: Flux2KleinEditor,
) -> PerturbationResult:
    rng = job_rng(job, offset=53)
    excluded = _excluded_dims(job)
    target_garment = _target_garment(job)
    prompt_text, dims, reason = _pick_prompt(STRUCTURAL_PROMPTS, excluded, rng, target_garment)

    if prompt_text is None:
        return PerturbationResult(
            job=job, new_candidate_path=job.candidate_path, new_target_path="",
            new_caption=job.caption, expected_leaf=job.leaf, ok=False,
            notes=f"Skipped: {reason}.",
        )

    prompt = f"{prompt_text}{_garment_targeting_clause(target_garment)}{_preservation_clause(excluded, dims)}"

    edited = flux.edit(
        load_rgb(job.target_path),
        prompt,
        seed=job.triplet_id,
    )

    out_path = save_result_image(edited, pools, job, "t_struct")
    change_summary = _summarize_change(dims, target_garment, "structural")

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"{change_summary} | structural_variant={prompt_text}; excluded_dims={sorted(excluded)}; prompt={prompt}",
    )


def p_5_4_inter_object_relationship(
    job: PerturbationJob,
    pools: DatasetPools,
    flux: Flux2KleinEditor,
) -> PerturbationResult:
    metadata = _metadata(job)
    obj = metadata.get("relationship_object")

    if not obj:
        return PerturbationResult(
            job=job,
            new_candidate_path=job.candidate_path,
            new_target_path="",
            new_caption=job.caption,
            expected_leaf=job.leaf,
            ok=False,
            notes="No relationship object from Stage-1 pre-check.",
        )

    rng = job_rng(job, offset=54)

    relational_templates = [
        f"Reposition the {obj} to the opposite side of the person, changing its spatial placement relative to the body.",
        f"Change the position of the {obj}: move it from being held or worn on one side to slung over the opposite shoulder.",
        f"Alter the spatial arrangement of the {obj} by placing it on the ground beside the person's feet instead of held at waist level.",
        f"Move the {obj} so it is positioned behind the person rather than in front.",
        f"Shift the location of the {obj} further away from the person's body onto the adjacent background space.",
    ]
    selected_template = rng.choice(relational_templates)
    
    prompt = (
        f"{selected_template} "
        f"Maintain the exact appearance, color, and style of the {obj}. "
        f"There must be exactly one {obj} total in the scene. "
        f"The person, main clothing item, and background details remain unchanged."
    )
    base_image = load_rgb(job.target_path)

    edited = None
    for attempt in range(3):
        candidate_edit = flux.edit(base_image, prompt, seed=job.triplet_id + attempt * 9973)
        if not _images_look_identical(base_image, candidate_edit):
            edited = candidate_edit
            break

    if edited is None:
        return PerturbationResult(
            job=job,
            new_candidate_path=job.candidate_path,
            new_target_path="",
            new_caption=job.caption,
            expected_leaf=job.leaf,
            ok=False,
            notes=f"FLUX failed to alter the spatial/semantic relationship of the {obj} after 3 attempts.",
        )

    out_path = save_result_image(edited, pools, job, "t_relation")

    if not hasattr(job, "metadata") or not isinstance(job.metadata, dict):
        job.metadata = {}
    job.metadata["expected_object_count"] = 1

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"Repositioned the existing {obj} (inter-object perturbation). | relationship_object={obj}; prompt={prompt}",
    )


def p_5_5_pose_action(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    rng = job_rng(job, offset=55)
    excluded = _excluded_dims(job)
    target_garment = _target_garment(job)
    prompt_text, dims, reason = _pick_prompt(POSE_PROMPTS, excluded, rng, target_garment)

    if prompt_text is None:
        return PerturbationResult(
            job=job, new_candidate_path=job.candidate_path, new_target_path="",
            new_caption=job.caption, expected_leaf=job.leaf, ok=False,
            notes=f"Skipped: {reason}.",
        )

    prompt = (
        prompt_text
        + _preservation_clause(excluded, dims)
        + _garment_preservation_clause(target_garment)
        + _POSE_REALISM_CLAUSE
    )

    edited = flux.edit(
        load_rgb(job.target_path),
        prompt,
        seed=job.triplet_id,
        num_inference_steps=8,
    )

    out_path = save_result_image(edited, pools, job, "t_pose")

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"Changed the person's pose, kept {target_garment or 'the garment'} unchanged (pose perturbation). "
              f"| pose_variant={prompt_text}; excluded_dims={sorted(excluded)}; prompt={prompt}",
    )


def p_5_7_global_environment(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    rng = job_rng(job, offset=57)
    excluded = _excluded_dims(job)
    target_garment = _target_garment(job)
    prompt_text, dims, reason = _pick_prompt(ENVIRONMENT_PROMPTS, excluded, rng, target_garment)

    if prompt_text is None:
        return PerturbationResult(
            job=job, new_candidate_path=job.candidate_path, new_target_path="",
            new_caption=job.caption, expected_leaf=job.leaf, ok=False,
            notes=f"Skipped: {reason}.",
        )

    prompt = prompt_text + _preservation_clause(excluded, dims) + _garment_preservation_clause(target_garment)

    edited = flux.edit(
        load_rgb(job.target_path),
        prompt,
        seed=job.triplet_id,
    )

    out_path = save_result_image(edited, pools, job, "t_env")

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"Replaced the background, kept {target_garment or 'the garment'} unchanged (environment perturbation). "
              f"| environment_variant={prompt_text}; excluded_dims={sorted(excluded)}; prompt={prompt}",
    )


def p_5_8_object_count(job: PerturbationJob, pools: DatasetPools, flux: Flux2KleinEditor) -> PerturbationResult:
    rng = job_rng(job, offset=58)
    metadata = _metadata(job)
    existing_obj = metadata.get("existing_secondary_object")
    target_garment = metadata.get("target_garment")

    can_remove = bool(existing_obj)
    do_remove = can_remove and rng.random() < 0.35

    if do_remove:
        prompt = f"Remove the {existing_obj} from the scene entirely, as if it was never there."
        expected_count = 0
        change_summary = f"Removed the existing {existing_obj} (object-count perturbation)."
    else:
        count, phrase = rng.choice(_ADD_OBJECT_CHOICES)
        prompt = f"Add {_COUNT_WORDS[count]} additional {phrase} to the scene, positioned naturally."
        expected_count = None
        change_summary = f"Added {_COUNT_WORDS[count]} {phrase} (object-count perturbation)."

    prompt += _garment_preservation_clause(target_garment)

    edited = flux.edit(
        load_rgb(job.target_path),
        prompt,
        seed=job.triplet_id,
    )

    out_path = save_result_image(edited, pools, job, "t_count")

    if not hasattr(job, "metadata") or not isinstance(job.metadata, dict):
        job.metadata = {}
    if expected_count is not None:
        job.metadata["expected_object_count"] = expected_count
        if do_remove:
            job.metadata["relationship_object"] = existing_obj

    return PerturbationResult(
        job=job,
        new_candidate_path=job.candidate_path,
        new_target_path=out_path,
        new_caption=job.caption,
        expected_leaf=job.leaf,
        notes=f"{change_summary} | prompt={prompt}",
    )


STAGE3_DISPATCH: Dict[str, Callable] = {
    "3_4_referential_ambiguity": p_3_4_referential_ambiguity,
    "5_1_identity_violation": p_5_1_identity_violation,
    "5_2_attribute_preservation_failure": p_5_2_attribute_preservation_failure,
    "5_3_structural_distortion": p_5_3_structural_distortion,
    "5_4_inter_object_relationship": p_5_4_inter_object_relationship,
    "5_5_pose_action": p_5_5_pose_action,
    "5_7_global_environment": p_5_7_global_environment,
    "5_8_object_count": p_5_8_object_count,
}