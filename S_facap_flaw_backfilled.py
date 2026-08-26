"""
FACap Triplet Flaw Audit Pipeline (Enhanced Backfill + Robust Semantic Detection)
===================================================================================
Audits FACap CIR triplets with improved backfill, prompt engineering, and statistics.

FIXES APPLIED (see inline "# FIX:" comments for details):
  1. Category-1 (ref/target image quality) flaws were silently dropped from
     `any_flaw` and from the exported summary, because the per-row aggregation
     collapsed "1_a_..." and "1_b_..." into the same non-existent "cat1_flaw"
     column instead of the real "cat1_a_flaw"/"cat1_b_flaw" columns.
  2. SUBCATEGORY_FLAG_RE didn't match "flag_1_a_*"/"flag_1_b_*" columns (it
     required digit_digit, but these are digit_letter), so Category 1 was
     invisible in export_results (no folder, no summary counts) even though
     the underlying flags were being set correctly.
  3. ATTRIBUTE_MANDATORY_KEYS was missing ("overall", "garment length"), even
     though the prompt explicitly asks the VLM for it as a 10th mandatory row
     in Section A — it could never be tracked, backfilled, or counted toward
     flag_incomplete_matrix.
  4. Removed a stray `print(f"Raw VLM Output: ...")` in _parse_vlm_json that
     sat before the docstring (silently turning it into a no-op expression)
     and would spam full raw model output to stdout on every call.
  5. Replaced the ad hoc, semantic-only performed/unexpected_change
     correction (which only ever touched SEMANTIC_MANDATORY_KEYS rows and
     left every garment-attribute row trusting whatever the VLM emitted) with
     one deterministic rule applied uniformly to every row, original or
     backfilled — see _derive_edit_status().
  6. 4_2/5_x taxonomy reasons only ever recorded the FIRST offending row per
     sub-category; every other offending row was silently dropped from the
     reason text. Now every offending row is accumulated and folded into one
     combined, detailed reason per sub-category.
  7. 5_1_identity_violation used to fire for ANY text difference in the
     garment/primary-category row, including pure pattern/print/color
     changes baked into the free-text description even though the base
     garment TYPE never changed. It now only fires when the garment TYPE
     itself changes (dress -> shirt, etc.); anything else is reclassified
     to 5_2_attribute_preservation_failure.
  8. The garment/primary-category/identity row is now sanitized down to
     just the bare type keyword at ingestion (_sanitize_identity_row), so a
     VLM/backfill answer like "white t-shirt with graphic print" can never
     leak color/pattern wording into identity comparisons.
  9. instruction_request values that land on the wrong mandatory row (e.g.
     "standard length" attached to sleeve/design-length with no mention of
     "sleeve") are detected via _ROW_DISAMBIGUATION_KEYWORDS and downgraded
     to "-" instead of being trusted as a real, row-specific request.
 10. _states_match() now recognizes two differently-worded ABSENCE phrases
     about the same thing (e.g. "lacks any graphic" vs "no graphic") as
     equivalent, instead of requiring literal substring equality.
 11. FIX (this pass): _caption_supports_change() required at least HALF of
     a segment's new words to be literally present in the caption before
     excusing that segment from being flagged. That's too strict for rows
     whose new content mixes one caption-named concept (e.g. "lace") with
     incidental descriptive words the caption never bothers to repeat
     (e.g. "sleeves", "black") — the genuinely caption-relevant word got
     outvoted by incidental ones and the row was flagged anyway. Now ANY
     shared, meaningful (non-stopword) word is enough to excuse a segment.
 12. FIX (this pass): even when a segment/row's change WAS excused as
     caption-supported, _derive_edit_status() only cleared
     unexpected_change and otherwise left requested_change=False and
     performed=None -- so a genuinely caption-requested edit (e.g. "lace
     details" landing on the pattern or sleeve row) was invisible in the
     matrix stats and still showed instruction_request="-". Now, when a
     row's reference_state and target_state actually differ AND every
     part of that difference is caption-supported, the row is promoted to
     requested_change=True / performed=True, and instruction_request is
     filled in with the caption words that explain the change (only when
     it was still "-"), instead of being left blank.
"""

import argparse
import json
import os
import re
import warnings
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[warn] torch / transformers not found")

# ─────────────────────────────────────────────────────────────────────────────
# 1. MANDATORY KEYS, TAXONOMY & ENHANCED PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

ATTRIBUTE_MANDATORY_KEYS: Set[Tuple[str, str]] = {
    ("overall", "color"),
    ("overall", "pattern"),
    ("sleeve", "design/length"),
    ("neckline", "cut/collar"),
    ("overall", "fit/silhouette"),
    ("closure", "type (e.g., button, zip)"),
    ("overall", "fabric/material"),
    ("overall", "garment length"),
    ("overall", "pocket"),
    ("overall", "logo/graphic"),
}

SEMANTIC_MANDATORY_KEYS: Set[Tuple[str, str]] = {
    ("garment", "primary category/identity"),
    ("model", "pose/action"),
    ("camera", "viewpoint/angle"),
    ("scene", "background/lighting"),
    ("scene", "object count"),
    ("scene", "inter-object relationship"),
}

SEMANTIC_ROW_TO_TAXONOMY: Dict[Tuple[str, str], str] = {
    ("garment", "primary category/identity"): "5_1_identity_violation",
    ("model", "pose/action"): "5_5_pose_action",
    ("camera", "viewpoint/angle"): "5_6_viewpoint",
    ("scene", "background/lighting"): "5_7_global_environment",
    ("scene", "object count"): "5_8_object_count",
    ("scene", "inter-object relationship"): "5_4_inter_object_relationship",
}

RAW_MANDATORY_KEYS = ATTRIBUTE_MANDATORY_KEYS | SEMANTIC_MANDATORY_KEYS

# Rows where the VLM has historically mis-attributed an instruction_request
# that doesn't actually name this row's specific attribute (e.g. "standard
# length" landing on the SLEEVE length row with no mention of sleeves, or
# "simpler design" landing on fit/silhouette with no fit vocabulary at all).
# If none of a row's required keywords appear in instruction_request, the
# text is not actually about this row — treat it as unspecified ("-").
_ROW_DISAMBIGUATION_KEYWORDS: Dict[Tuple[str, str], Set[str]] = {
    ("sleeve", "design/length"): {"sleeve", "sleeves", "cuff", "cuffs"},
    ("overall", "fit/silhouette"): {
        "fit", "fitted", "fitting", "silhouette", "loose", "tight", "relaxed",
        "slim", "oversized", "baggy", "snug", "boxy", "straight", "a-line",
    },
}

# Words that mark a phrase as asserting the ABSENCE of something.
_NEGATION_TRIGGERS = {"no", "without", "lacks", "lacking", "lack", "none", "absent", "free", "rather than"}


def _canon_attr(attribute) -> str:
    """Normalize attribute names to handle minor VLM wording differences."""
    a = re.sub(r"\(.*?\)", "", str(attribute)).strip().lower()
    a = re.sub(r"\s+", " ", a)
    return a


def _canon_key(part, attribute) -> Tuple[str, str]:
    """Robust key matching handling swapped or malformed VLM outputs."""
    p = str(part).strip().lower()
    a = _canon_attr(attribute)

    for mand_p, mand_a in RAW_MANDATORY_KEYS:
        mp_clean = mand_p.strip().lower()
        ma_clean = _canon_attr(mand_a)
        if (p, a) == (mp_clean, ma_clean) or (a, p) == (mp_clean, ma_clean):
            return (mand_p, mand_a)

    combined = f"{p} {a}".lower()
    for mand_p, mand_a in RAW_MANDATORY_KEYS:
        mand_p_clean = mand_p.lower()
        mand_a_clean = _canon_attr(mand_a)

        p_match = mand_p_clean in combined
        a_terms = [t.strip() for t in re.split(r'[/, ]', mand_a_clean) if len(t.strip()) > 2]
        a_match = any(t in combined for t in a_terms) if a_terms else mand_a_clean in combined

        if p_match and a_match:
            return (mand_p, mand_a)

    return (p, a)


ALL_MANDATORY_KEYS = {_canon_key(p, a) for p, a in RAW_MANDATORY_KEYS}

TAXONOMY_SECTIONS = {
    "1_a_ref_image_quality": ["1_a_1_noisy", "1_a_2_heavy_occlusion", "1_a_3_non_fashion"],
    "1_b_trgt_image_quality": ["1_b_1_noisy", "1_b_2_heavy_occlusion", "1_b_3_non_fashion"],
    "2_modification_text_issues": ["2_1_contradictory_noisy", "2_2_subjective_hedge",
                                     "2_3_absolute_target_desc", "2_4_underspecified"],
    "3_logical_constraint": ["3_1_noop", "3_2_logical_infeasibility", "3_3_spatial_ambiguity",
                                  "3_4_referential_ambiguity", "3_5_Modtext_Reference_grounding_Failure"],
    "4_ModTxt_Trgt_attribute_compliance": ["4_1_missing_attribute", "4_2_value_edit_failure", "4_3_Global_Level_Edit_Incompleteness"],
    "5_semantic_preservation_failure": ["5_1_identity_violation", "5_2_attribute_preservation_failure",
                                         "5_3_structural_distortion", "5_4_inter_object_relationship",
                                         "5_5_pose_action", "5_6_viewpoint",
                                         "5_7_global_environment", "5_8_object_count"],
}

UNVERIFIABLE_STATE_TOKENS = {"unknown", "", "-", "none", "n/a"}
UNVERIFIABLE_CONF_FLOOR = 0.40


def _is_unverifiable_state(state: str) -> bool:
    """Check if a state is unverifiable/unknown."""
    return str(state).strip().lower() in UNVERIFIABLE_STATE_TOKENS


GARMENT_TYPE_KEYWORDS = [
    "dress", "gown", "jumpsuit", "romper", "overalls",
    "shirt", "t-shirt", "tshirt", "blouse", "top", "tank", "tunic",
    "pants", "trousers", "jeans", "shorts", "leggings",
    "skirt", "jacket", "coat", "blazer", "sweater", "cardigan",
    "hoodie", "vest", "suit",
]
_IDENTITY_KEY: Tuple[str, str] = ("garment", "primary category/identity")


def _extract_garment_type(text: str) -> Optional[str]:
    """Extract the primary garment-type keyword (dress, shirt, pants, ...)
    from a free-text state description. Returns None if no known garment
    type keyword is present."""
    t = str(text or "").strip().lower()
    for kw in GARMENT_TYPE_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", t):
            return kw
    return None


def _sanitize_identity_row(row: dict) -> dict:
    """The garment/primary-category/identity row must hold ONLY the bare
    garment-type keyword (e.g. "t-shirt", "dress") -- never a full
    descriptive string with color/pattern/attribute words baked in
    ("white t-shirt with graphic print"). The VLM (unified audit AND
    backfill) routinely ignores this and writes full descriptions, which
    then falsely trips unexpected_change on every attribute-only edit.
    Collapse both reference_state and target_state down to the extracted
    type keyword right here, at ingestion, so nothing downstream -- JSON
    export, CSV, _derive_edit_status -- ever sees the polluted string.
    If no known type keyword is found, keep the original text as a
    fallback but mark the row low-confidence so flag_unverifiable / review
    picks it up instead of silently trusting free text.
    """
    key = _canon_key(row.get("part", ""), row.get("attribute", ""))
    if key != _IDENTITY_KEY:
        return row

    for field in ("reference_state", "target_state"):
        raw = row.get(field, "")
        extracted = _extract_garment_type(raw)
        if extracted is not None:
            row[field] = extracted
        elif not _is_unverifiable_state(raw):
            # Couldn't find a known garment-type keyword in non-empty text.
            # Don't silently keep the noisy free text as if it were a clean
            # category label -- flag it so it surfaces for review instead.
            row["confidence"] = min(float(row.get("confidence", 1.0) or 0.0), 0.35)

    return row


def _is_identity_violation(ref_state: str, tgt_state: str) -> bool:
    """True ONLY when the base garment TYPE differs between reference and
    target (e.g. dress -> shirt, pants -> skirt). Differences in pattern,
    color, print, or other styling within the SAME garment type are NOT
    identity violations — they are attribute drift and route to 5_2."""
    ref_type = _extract_garment_type(ref_state)
    tgt_type = _extract_garment_type(tgt_state)
    if ref_type is None or tgt_type is None:
        return False
    return ref_type != tgt_type

# ─────────────────────────────────────────────────────────────────────────────
# ENHANCED UNIFIED AUDIT PROMPT
# ─────────────────────────────────────────────────────────────────────────────

UNIFIED_AUDIT_PROMPT = """TASK: Comprehensive audit of a fashion CIR triplet. RETURN ONLY VALID JSON.
DO NOT GENERATE COMMENTARY, MARKDOWN, OR EXTRA TEXT. JSON ONLY.

You audit:
1. REFERENCE image (source garment/scene)
2. TARGET image (modified/retrieved garment/scene)
3. MODIFICATION INSTRUCTION (text request)

===========================================================
CRITICAL SEMANTIC PRESERVATION RULES (SECTION C)
===========================================================

POSE/ACTION (model/pose/action):
- Record the exact body articulation: body angle (front/side/3/4 view), arm positions, hand placement
- Examples: "front facing, arms at sides", "left side profile, hand on hip", "3/4 view, hands clasped"
- CRITICAL: If body angle/arm position/hand placement differs between Ref and Target WITHOUT being requested, set unexpected_change: true
- Compare body orientation precisely (left vs right, front vs profile)

VIEWPOINT/ANGLE (camera/viewpoint/angle):
- Record: framing type (full-body vs close-up vs extreme close-up), camera angle (eye-level vs high-angle vs low-angle)
- ALSO record whether the shot shows the FRONT or BACK of the garment/model (front view vs rear/back view). This is a viewpoint fact, not a pose fact -- record it here even if arm/hand articulation elsewhere is unchanged.
- Examples: "full-body frontal, eye-level", "close-up torso, back view", "medium shot 3/4 view, front"
- CRITICAL: If camera framing, viewing angle, OR front/back facing changes WITHOUT being requested, set unexpected_change: true
- Camera position changes are DIFFERENT from pose changes

STRUCTURAL DISTORTION (neckline, fit, silhouette, length):
- Record silhouette shape, neckline type, sleeve configuration, garment length
- Examples: "V-neck fitted waist, knee-length", "round neck A-line full-length"
- Only flag as distortion if structural shape changes unintentionally
- Distinguish from color/pattern changes

ATTRIBUTE PRESERVATION (color, pattern, fabric, details):
- Record observable material/visual properties
- Flag only unintended changes to attributes not mentioned in instruction

IDENTITY VIOLATION (garment primary category):
- Record: jacket, dress, shirt, pants, skirt, top, bottom, etc.
- Only flag if primary garment TYPE changes (not styling, not fit)

===========================================================
Task 1: Comprehensive Triplet Flaw Taxonomy
===========================================================

Category 1: Image Quality
- 1a.1_noisy / 1b.1_noisy: Blurry, low res, corrupted.
- 1a.2_heavy_occlusion / 1b.2_heavy_occlusion: Garment mostly hidden.
- 1a.3_non_fashion / 1b.3_non_fashion: Unrelated domain.

Category 2: Modification Text Issues
- 2.1_contradictory_noisy: Instruction contradicts itself.
- 2.2_subjective_hedge: Uses subjective terms ("nicer", "cooler", "better").
- 2.3_absolute_target_desc: Describes target AS IF it were a standalone caption
  (e.g., "the dress has short sleeves", "features a white base")
  rather than requesting a change (e.g., "change sleeves to short").
  Flag if sentence primarily describes target state, not transformation.
- 2.4_underspecified: Vague changes without specifying exact new value
  (e.g., "different neckline" without naming it).

Category 3: Logical Constraint (R<->M)
- 3.1_noop: Text requests what reference already has.
- 3.2_logical_infeasibility: Impossible edit (e.g., "add sleeves to pants").
- 3.3_spatial_ambiguity: Missing positional grounding.
- 3.4_referential_ambiguity: Multiple valid targets in reference.
- 3.5_Modtext_Reference_grounding_Failure: Requests changing absent attribute.

Category 4: Modification Text Attribute Compliance (M<->T)
- 4.1_missing_attribute: Requested attribute missing in target.
- 4.2_value_edit_failure: Edit performed with wrong value.
- 4.3_Global_Level_Edit_Incompleteness: Higher-level transformation partially implemented.

Category 5: Semantic Preservation Failure (R<->M<->T)
- 5.1_identity_violation: Primary garment category changes unexpectedly.
- 5.2_attribute_preservation_failure: Visual attributes change unintentionally.
- 5.3_structural_distortion: Structural shape/construction changes unintentionally.
- 5.4_inter_object_relationship: Object spatial relations change unexpectedly.
- 5.5_pose_action: Model body articulation changes unexpectedly.
- 5.6_viewpoint: Camera angle/framing changes unexpectedly.
- 5.7_global_environment: Background/lighting changes unexpectedly.
- 5.8_object_count: Number of distinct objects changes unexpectedly.

===========================================================
Task 2: Hybrid Boolean Attribute Matrix
===========================================================

SECTION A: Mandatory Garment Attributes (10 rows, 1-4 word states)
1. overall/color  2. overall/pattern  3. sleeve/design/length
4. neckline/cut/collar  5. overall/fit/silhouette
6. closure/type  7. overall/fabric/material  8. overall/garment length
9. overall/pocket  10. overall/logo/graphic

SECTION B: Optional Localized Attributes (0-3 rows, only if clearly visible/changed)
- bag/color, bag/type, footwear/type, hem/shape, cuff/design
- Do NOT use view-dependent parts

SECTION C: Mandatory Semantic Preservation (6 rows, <=12 words per state)
1. garment/primary category/identity -- ONLY the bare garment-type category word (e.g. "dress", "t-shirt", "jacket", "jeans"). 
   DO NOT include color, pattern, print, fit, or any other descriptor here -- those belong in Section A rows.
   WRONG: "white t-shirt with graphic print"   RIGHT: "t-shirt"
   WRONG: "red floral maxi dress"              RIGHT: "dress"
2. model/pose/action -- EXACT body angle + arm/hand position (e.g., "front facing, hands clasped at waist")
3. camera/viewpoint/angle -- Framing + angle (e.g., "full-body eye-level", "close-up high-angle")
4. scene/background/lighting -- Background context and illumination
5. scene/object count -- Distinct objects in scene
6. scene/inter-object relationship -- Spatial arrangement between objects

For EACH row: requested_change (bool), performed (bool|null), unexpected_change (bool), confidence (float 0-1).

Output STRICTLY this JSON (no markdown, no trailing commas):

{{
  "1_a_ref_image_quality": {{
    "1_a_1_noisy": {{"has_flaw": false, "reason": ""}},
    "1_a_2_heavy_occlusion": {{"has_flaw": false, "reason": ""}},
    "1_a_3_non_fashion": {{"has_flaw": false, "reason": ""}}
  }},
  "1_b_trgt_image_quality": {{
    "1_b_1_noisy": {{"has_flaw": false, "reason": ""}},
    "1_b_2_heavy_occlusion": {{"has_flaw": false, "reason": ""}},
    "1_b_3_non_fashion": {{"has_flaw": false, "reason": ""}}
  }},
  "2_modification_text_issues": {{
    "2_1_contradictory_noisy": {{"has_flaw": false, "reason": ""}},
    "2_2_subjective_hedge": {{"has_flaw": false, "reason": ""}},
    "2_3_absolute_target_desc": {{"has_flaw": false, "reason": ""}},
    "2_4_underspecified": {{"has_flaw": false, "reason": ""}}
  }},
  "3_logical_constraint": {{
    "3_1_noop": {{"has_flaw": false, "reason": ""}},
    "3_2_logical_infeasibility": {{"has_flaw": false, "reason": ""}},
    "3_3_spatial_ambiguity": {{"has_flaw": false, "reason": ""}},
    "3_4_referential_ambiguity": {{"has_flaw": false, "reason": ""}},
    "3_5_Modtext_Reference_grounding_Failure": {{"has_flaw": false, "reason": ""}}
  }},
  "4_ModTxt_Trgt_attribute_compliance": {{
    "4_1_missing_attribute": {{"has_flaw": false, "reason": ""}},
    "4_2_value_edit_failure": {{"has_flaw": false, "reason": ""}},
    "4_3_Global_Level_Edit_Incompleteness": {{"has_flaw": false, "reason": ""}}
  }},
  "5_semantic_preservation_failure": {{
    "5_1_identity_violation": {{"has_flaw": false, "reason": ""}},
    "5_2_attribute_preservation_failure": {{"has_flaw": false, "reason": ""}},
    "5_3_structural_distortion": {{"has_flaw": false, "reason": ""}},
    "5_4_inter_object_relationship": {{"has_flaw": false, "reason": ""}},
    "5_5_pose_action": {{"has_flaw": false, "reason": ""}},
    "5_6_viewpoint": {{"has_flaw": false, "reason": ""}},
    "5_7_global_environment": {{"has_flaw": false, "reason": ""}},
    "5_8_object_count": {{"has_flaw": false, "reason": ""}}
  }},
  "attribute_table": [
    {{"part": "overall", "attribute": "color", "reference_state": "black", "instruction_request": "white", "target_state": "white", "requested_change": true, "performed": true, "unexpected_change": false, "confidence": 0.95}},
    {{"part": "model", "attribute": "pose/action", "reference_state": "front facing, hands on hips", "instruction_request": "-", "target_state": "3/4 turn, one hand on hip", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.85}}
  ]
}}
MODIFICATION INSTRUCTION: "{caption}"
"""

# ─────────────────────────────────────────────────────────────────────────────
# ENHANCED BACKFILL PROMPT
# ─────────────────────────────────────────────────────────────────────────────

BACKFILL_PROMPT_TEMPLATE = """CRITICAL: Re-answer ONLY these specific rows. Do not repeat previous answers.
For EACH row, provide CONCRETE visual observations from the images.

REFERENCE and TARGET images are provided. Your job: describe exactly what you observe.

MODIFICATION INSTRUCTION: "{caption}"

ROWS TO ANSWER (one per line, answer in this exact order):
{missing_rows_list}

If unknown/not visible, use "unknown" only if the region is completely out of frame in BOTH images.
Otherwise describe what you see, even with lower confidence.

POSE/VIEWPOINT: Use precise descriptions:
- Pose: Include body facing angle (front/left/right/3/4) + arm/hand positions
- Viewpoint: Include framing (full-body/close-up/medium) + camera angle (eye-level/high/low), AND whether the FRONT or BACK of the garment/model is visible

OUTPUT: Valid JSON array, one object per row, in order asked. Example:
[
  {{"part": "model", "attribute": "pose/action", "reference_state": "front, hands down", "instruction_request": "-", "target_state": "side, hand raised", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.85}}
]
"""

# ─────────────────────────────────────────────────────────────────────────────
# 2. HELPER & PARSING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def normalize_and_deduplicate_attribute_table(attr_table: List[dict]) -> List[dict]:
    """Normalize part/attribute names in place and eliminate redundant duplicates."""
    if not attr_table:
        return []

    deduped: Dict[Tuple[str, str], dict] = {}

    for r in attr_table:
        if not isinstance(r, dict):
            continue

        canon_p, canon_a = _canon_key(r.get("part", ""), r.get("attribute", ""))
        r["part"] = canon_p
        r["attribute"] = canon_a
        _sanitize_identity_row(r)
        key = (canon_p, canon_a)

        if key not in deduped:
            deduped[key] = r
        else:
            existing = deduped[key]
            r_gen = r.get("system_generated", False) or r.get("backfilled_inferred", False)
            ex_gen = existing.get("system_generated", False) or existing.get("backfilled_inferred", False)

            if ex_gen and not r_gen:
                deduped[key] = r
            elif r_gen == ex_gen:
                r_conf = float(r.get("confidence", 0.0) or 0.0)
                ex_conf = float(existing.get("confidence", 0.0) or 0.0)
                if r_conf > ex_conf:
                    deduped[key] = r

    return list(deduped.values())


def _repair_truncated_json(candidate: str) -> str:
    """Repair truncated JSON by closing open brackets/braces."""
    s = candidate.rstrip()
    s = re.sub(r",\s*$", "", s)
    stack: List[str] = []
    in_string, escaped = False, False

    for ch in s:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()

    if in_string:
        s += '"'

    for opener in reversed(stack):
        s += "}" if opener == "{" else "]"

    return s


def _parse_vlm_json(raw: str) -> Optional[dict]:
    """Parse VLM JSON output with robust error handling."""
    if not raw or not isinstance(raw, str):
        return None

    raw = re.sub(r"```(?:json)?", "", raw).strip()
    raw = re.sub(r"^[^{]*", "", raw)

    if not raw or "{" not in raw:
        return None

    start = raw.find("{")
    if start == -1:
        return None

    candidate = raw[start:]
    end = candidate.rfind("}")
    if end == -1:
        return None

    for slice_end in [end + 1, end, end - 1, len(candidate)]:
        if slice_end <= start:
            continue
        try_text = candidate[:slice_end]
        try:
            result = json.loads(try_text)
            if isinstance(result, dict) and "attribute_table" in result:
                return result
        except json.JSONDecodeError:
            pass

    try:
        repaired = _repair_truncated_json(candidate)
        result = json.loads(repaired)
        if isinstance(result, dict) and "attribute_table" in result:
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def _parse_vlm_json_array(raw: str) -> Optional[list]:
    """Parse VLM JSON array output."""
    if not raw or not isinstance(raw, str):
        return None

    raw = re.sub(r"```(?:json)?", "", raw).strip()
    raw = re.sub(r"^[^\[]*", "", raw)

    if not raw or "[" not in raw:
        return None

    start = raw.find("[")
    if start == -1:
        return None

    candidate = raw[start:]
    end = candidate.rfind("]")
    if end == -1:
        return None

    for slice_end in [end + 1, end, end - 1, len(candidate)]:
        if slice_end <= start + 1:
            continue
        try_text = candidate[:slice_end]
        try:
            result = json.loads(try_text)
            if isinstance(result, list) and len(result) > 0:
                return result
        except json.JSONDecodeError:
            pass

    try:
        repaired = _repair_truncated_json(candidate)
        result = json.loads(repaired)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def _pick_attn_implementation(preferred: str) -> str:
    """Pick attention implementation with fallback."""
    if preferred == "flash_attention_2":
        try:
            import flash_attn
            return "flash_attention_2"
        except ImportError:
            return "sdpa"
    return preferred

# ─────────────────────────────────────────────────────────────────────────────
# 3. VLM VERIFIER
# ─────────────────────────────────────────────────────────────────────────────

class VLMVerifier:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
                 device: str = "cuda:0", attn_implementation: str = "flash_attention_2",
                 max_new_tokens: int = 3072, min_pixels: Optional[int] = None,
                 max_pixels: Optional[int] = None):
        if not HAS_TORCH:
            raise ImportError(
                "torch and transformers>=4.57.0 are required. Install with:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
                "  pip install \"transformers>=4.57.0\" accelerate qwen-vl-utils"
            )

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        attn_impl = _pick_attn_implementation(attn_implementation)

        print(f"[Setup] Loading {model_id} on {device} (attn={attn_impl})...")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device, attn_implementation=attn_impl
        )
        self.model.eval()

        processor_kwargs = {}
        if min_pixels is not None: processor_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None: processor_kwargs["max_pixels"] = max_pixels
        self.processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

    def _run(self, messages_batch: List[list]) -> List[str]:
        """Run inference on batch of messages."""
        from qwen_vl_utils import process_vision_info

        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
        image_inputs, video_inputs = process_vision_info(messages_batch)

        inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt").to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                temperature=0.1, top_p=0.90, repetition_penalty=1.0,
                pad_token_id=self.processor.tokenizer.pad_token_id
            )

        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)

    def run_unified_audit(self, captions: List[str], cand_paths: List[str],
                         target_paths: List[str]) -> List[dict]:
        """Run initial unified audit."""
        messages_batch, valid_indices = [], []

        for i, (cap, cand_p, tgt_p) in enumerate(zip(captions, cand_paths, target_paths)):
            if not cand_p or not tgt_p or not os.path.isfile(cand_p) or not os.path.isfile(tgt_p):
                continue

            prompt = UNIFIED_AUDIT_PROMPT.format(caption=cap)
            messages_batch.append([{
                "role": "user",
                "content": [
                    {"type": "text", "text": "REFERENCE IMAGE:"},
                    {"type": "image", "image": cand_p},
                    {"type": "text", "text": "TARGET IMAGE:"},
                    {"type": "image", "image": tgt_p},
                    {"type": "text", "text": prompt},
                ],
            }])
            valid_indices.append(i)

        results = [{"error": "image_not_found"}] * len(captions)
        if not messages_batch:
            return results

        try:
            raw_outputs = self._run(messages_batch)
            for idx, raw in zip(valid_indices, raw_outputs):
                parsed = _parse_vlm_json(raw)
                results[idx] = parsed if parsed else {"error": "json_parse_failed", "raw": raw[-300:]}
        except Exception as e:
            for idx in valid_indices:
                results[idx] = {"error": f"inference_failed: {str(e)[:100]}"}

        return results

    def run_backfill_audit(self, captions: List[str], cand_paths: List[str],
                          target_paths: List[str],
                          missing_keys_list: List[List[Tuple[str, str]]]) -> List[Optional[list]]:
        """Run backfill audit for missing rows."""
        messages_batch, valid_indices = [], []

        for i, (cap, cand_p, tgt_p, missing_keys) in enumerate(
                zip(captions, cand_paths, target_paths, missing_keys_list)):
            if not missing_keys or not cand_p or not tgt_p:
                continue
            if not os.path.isfile(cand_p) or not os.path.isfile(tgt_p):
                continue

            rows_txt = "\n".join(f'- part="{p}", attribute="{a}"' for p, a in missing_keys)
            prompt = BACKFILL_PROMPT_TEMPLATE.format(caption=cap, missing_rows_list=rows_txt)
            messages_batch.append([{
                "role": "user",
                "content": [
                    {"type": "text", "text": "REFERENCE IMAGE:"},
                    {"type": "image", "image": cand_p},
                    {"type": "text", "text": "TARGET IMAGE:"},
                    {"type": "image", "image": tgt_p},
                    {"type": "text", "text": prompt},
                ],
            }])
            valid_indices.append(i)

        results: List[Optional[list]] = [None] * len(captions)
        if not messages_batch:
            return results

        try:
            raw_outputs = self._run(messages_batch)
            for idx, raw in zip(valid_indices, raw_outputs):
                results[idx] = _parse_vlm_json_array(raw)
        except Exception:
            pass

        return results

# ─────────────────────────────────────────────────────────────────────────────
# 4. DATA LOADER & UTILS
# ─────────────────────────────────────────────────────────────────────────────

def resolve_image_path(dataset_root: str, rel_path: str) -> str:
    """Safely resolve image paths."""
    if not isinstance(rel_path, str):
        return ""

    candidates = [
        os.path.join(dataset_root, rel_path),
        os.path.join(dataset_root, rel_path.replace(".jpg", ".png")),
        os.path.join(dataset_root, rel_path.replace(".png", ".jpg"))
    ]

    if rel_path.startswith("f200k_images"):
        candidates.extend([os.path.join(dataset_root, os.path.basename(rel_path))])
    elif rel_path.startswith("dfmm_images"):
        filename = os.path.basename(rel_path)
        candidates.extend([os.path.join(dataset_root, "dfmm_images", "images", filename)])

    for p in candidates:
        if os.path.isfile(p):
            return p

    return rel_path


def load_fashionIQ_triplets(dataset_root: str) -> pd.DataFrame:
    """Load FashionIQ triplets."""
    records, global_id = [], 0
    triplet_dir = os.path.join(dataset_root, "captions")
    json_files = [os.path.join(triplet_dir, f) for f in sorted(os.listdir(triplet_dir))
                  if f.endswith(".json")]

    for fp in json_files:
        filename = os.path.basename(fp)
        parts = filename.split(".")
        category = parts[1] if len(parts) >= 3 else "unknown"

        with open(fp, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        items = json.loads(raw) if raw.startswith("[") else [
            json.loads(line) for line in raw.splitlines() if line.strip()]

        for item in items:
            cand, tgt = item.get("candidate", "").strip(), item.get("target", "").strip()
            caps = item.get("captions", [""])
            for cap in caps:
                records.append({
                    "triplet_id": global_id,
                    "candidate_path": os.path.join("images", cand + ".jpg"),
                    "target_path": os.path.join("images", tgt + ".jpg"),
                    "cand_main": category,
                    "cand_sub": category,
                    "tgt_main": category,
                    "tgt_sub": category,
                    "caption": cap.lower().strip() if cap else "",
                })
                global_id += 1

    return pd.DataFrame(records)


def load_facap_triplets(dataset_name: str, dataset_root: str) -> pd.DataFrame:
    """Load FACap triplets."""
    records, global_id = [], 0
    triplet_dir = os.path.join(dataset_root, "cir_triplets")
    json_files = [os.path.join(triplet_dir, f) for f in sorted(os.listdir(triplet_dir))
                  if f.endswith(".json")]

    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        items = json.loads(raw) if raw.startswith("[") else [
            json.loads(line) for line in raw.splitlines() if line.strip()]

        for item in items:
            cand, tgt = item.get("candidate", "").strip(), item.get("target", "").strip()
            caps = item.get("captions", [""])
            c_parts, t_parts = cand.split("/"), tgt.split("/")
            records.append({
                "triplet_id": global_id, "candidate_path": cand, "target_path": tgt,
                "cand_main": c_parts[1] if len(c_parts) > 1 else "unknown",
                "cand_sub": c_parts[2] if len(c_parts) > 2 else "unknown",
                "tgt_main": t_parts[1] if len(t_parts) > 1 else "unknown",
                "tgt_sub": t_parts[2] if len(t_parts) > 2 else "unknown",
                "caption": caps[0].lower().strip() if caps else "",
            })
            global_id += 1

    return pd.DataFrame(records)

# ─────────────────────────────────────────────────────────────────────────────
# 5. IMPROVED VLM SCORING WITH SMART BACKFILL
# ─────────────────────────────────────────────────────────────────────────────

def _is_unverifiable_row(r: dict) -> bool:
    """Check if row is unverifiable due to low confidence or unknown states."""
    if r.get("system_generated", False):
        return True

    ref_s = str(r.get("reference_state", "")).strip().lower()
    tgt_s = str(r.get("target_state", "")).strip().lower()

    if ref_s in UNVERIFIABLE_STATE_TOKENS or tgt_s in UNVERIFIABLE_STATE_TOKENS:
        return True

    try:
        conf = float(r.get("confidence", 1.0))
    except (TypeError, ValueError):
        conf = 0.0

    return conf < UNVERIFIABLE_CONF_FLOOR


def ensure_mandatory_rows(attr_table: List[dict]) -> List[dict]:
    """Ensure all mandatory rows exist, deduplicating and creating placeholders if needed."""
    attr_table = normalize_and_deduplicate_attribute_table(attr_table)
    existing = {_canon_key(r.get("part", ""), r.get("attribute", "")) for r in attr_table}

    def make_placeholder(part, attr):
        return {
            "part": part, "attribute": attr, "reference_state": "unknown",
            "instruction_request": "-", "target_state": "unknown",
            "requested_change": False, "performed": None, "unexpected_change": False,
            "confidence": 0.0, "system_generated": True
        }

    for row in attr_table:
        row.setdefault("system_generated", False)

    for part, attr in ATTRIBUTE_MANDATORY_KEYS:
        ck = _canon_key(part, attr)
        if ck not in existing:
            attr_table.append(make_placeholder(ck[0], ck[1]))
            existing.add(ck)

    for part, attr in SEMANTIC_MANDATORY_KEYS:
        ck = _canon_key(part, attr)
        if ck not in existing:
            attr_table.append(make_placeholder(ck[0], ck[1]))
            existing.add(ck)

    return attr_table


_STOPWORDS = {
    "a", "an", "the", "with", "and", "or", "of", "in", "on", "at", "to", "is",
    "has", "have", "overall", "state", "for", "this", "that", "was", "were",
}


def _significant_words(text: str) -> Set[str]:
    """Lowercase content words (len > 2, non-stopword) from a short text."""
    words = re.findall(r"[a-z]+", str(text or "").lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _negation_core_words(text: str) -> Optional[Set[str]]:
    """If `text` reads as expressing the ABSENCE of something (e.g. 'lacks
    any graphic', 'no graphic', 'without a logo'), return the significant
    content words describing what's absent, so two differently-worded
    absence phrases about the same thing can be matched. Returns None if
    `text` isn't a negation/absence phrase at all."""
    words = re.findall(r"[a-z]+", str(text or "").lower())
    if not any(w in _NEGATION_TRIGGERS for w in words):
        return None
    content = _significant_words(text) - _NEGATION_TRIGGERS
    return content or None


def _states_match(a: str, b: str) -> bool:
    """Lightweight normalized equality/containment check between two short
    free-text state descriptions (case-insensitive, whitespace-collapsed).
    Two unverifiable/empty states are never considered a match. Also treats
    two absence-phrases about the same thing (e.g. "lacks any graphic" vs
    "no graphic") as a match even when neither is a literal substring of
    the other.
    """
    a = re.sub(r"\s+", " ", str(a or "").strip().lower())
    b = re.sub(r"\s+", " ", str(b or "").strip().lower())
    if not a or not b:
        return False
    if a in UNVERIFIABLE_STATE_TOKENS or b in UNVERIFIABLE_STATE_TOKENS:
        return False
    if a == b or a in b or b in a:
        return True

    neg_a, neg_b = _negation_core_words(a), _negation_core_words(b)
    if neg_a is not None and neg_b is not None and (neg_a & neg_b):
        return True

    return False


def _caption_supports_change(ref_segment: str, tgt_segment: str, caption: str) -> bool:
    """Fallback check used when instruction_request was left empty for a row
    (or a segment of one). Looks at the words that are NEW in target_segment
    relative to reference_segment, and checks whether the caption mentions
    them.
    FIX: previously required at least HALF of the new words to be literally
    present in the caption before excusing the segment. That penalized
    segments whose new content mixed one caption-named concept (e.g.
    "lace") with incidental descriptive words the caption never repeats
    (e.g. "sleeves", "black") -- the real, caption-supported word got
    outvoted by incidental ones. Any single shared, meaningful word is now
    enough: if the caption is talking about a word that's genuinely new in
    the target, that's real evidence the change was requested."""
    if not caption:
        return False
    new_words = _significant_words(tgt_segment) - _significant_words(ref_segment)
    if not new_words:
        return False
    cap_words = _significant_words(caption)
    return bool(new_words & cap_words)


def _caption_overlap_words(ref_state: str, tgt_state: str, caption: str) -> Set[str]:
    """The specific new-in-target words that the caption actually explains
    -- used to fill instruction_request with something concrete (e.g.
    "lace") instead of leaving it blank once a change has been credited as
    caption-supported."""
    new_words = _significant_words(tgt_state) - _significant_words(ref_state)
    return new_words & _significant_words(caption)


def _split_segments(text: str) -> List[str]:
    """Split a compound state description on commas (the VLM sometimes
    bundles multiple garment parts into one row, e.g. "<top state>, <shorts
    state>"). A single-part string returns a one-item list unchanged."""
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    return parts or [str(text or "").strip()]


def _diff_unexplained_segments(ref_state: str, tgt_state: str, caption: str) -> List[Tuple[str, str]]:
    """Compare reference_state and target_state segment-by-segment and
    return only the (ref_segment, tgt_segment) pairs that actually changed
    AND whose change the caption does not support — i.e. the genuinely
    unexpected part(s). A row that bundles one caption-supported change
    (e.g. a requested top texture) with one unrequested change (e.g. an
    unrequested shorts wash color) is reported precisely instead of
    all-or-nothing, so the caption-supported part is never flagged."""
    ref_segs = _split_segments(ref_state)
    tgt_segs = _split_segments(tgt_state)

    if len(ref_segs) != len(tgt_segs) or len(ref_segs) <= 1:
        # Segments don't align (or there's nothing to split) -> evaluate as one unit.
        if _states_match(ref_state, tgt_state):
            return []
        if _caption_supports_change(ref_state, tgt_state, caption):
            return []
        return [(str(ref_state), str(tgt_state))]

    unexplained: List[Tuple[str, str]] = []
    for rs, ts in zip(ref_segs, tgt_segs):
        if _states_match(rs, ts):
            continue
        if _caption_supports_change(rs, ts, caption):
            continue
        unexplained.append((rs, ts))
    return unexplained


def _derive_edit_status(row: dict, caption: str = "") -> dict:
    key = _canon_key(row.get("part", ""), row.get("attribute", ""))
    instr = str(row.get("instruction_request", "")).strip().lower()
    ref_s = row.get("reference_state", "")
    tgt_s = row.get("target_state", "")

    applicable = instr not in UNVERIFIABLE_STATE_TOKENS
    if applicable:
        required_kws = _ROW_DISAMBIGUATION_KEYWORDS.get(key)
        if required_kws and not any(kw in instr for kw in required_kws):
            # instruction_request doesn't actually name this row's specific
            # attribute (e.g. "standard length" with no mention of sleeves
            # on the sleeve/design/length row) -> the VLM mis-attributed it.
            # Treat as unspecified and fall through to the caption-diff path.
            applicable = False
            instr = "-"
            row["instruction_request"] = "-"

    requested = applicable
    row["requested_change"] = requested

    if requested:
        row["performed"] = _states_match(instr, tgt_s)
        row["unexpected_change"] = False
        row.pop("_unexplained_segments", None)
        return row

    # No (usable) instruction_request for this row.
    row["performed"] = None
    ref_is_verifiable = not _is_unverifiable_state(ref_s)
    tgt_is_verifiable = not _is_unverifiable_state(tgt_s)

    if not (ref_is_verifiable and tgt_is_verifiable):
        row["unexpected_change"] = False
        row.pop("_unexplained_segments", None)
        return row

    if _states_match(ref_s, tgt_s):
        # Genuinely unchanged -- nothing to report.
        row["unexpected_change"] = False
        row.pop("_unexplained_segments", None)
        return row

    unexplained = _diff_unexplained_segments(ref_s, tgt_s, caption)
    if unexplained:
        row["unexpected_change"] = True
        row["_unexplained_segments"] = unexplained
        return row

    # FIX: ref_s != tgt_s (a real change happened) AND every part of that
    # change is caption-supported -- this is a genuinely requested edit
    # that was simply never written into instruction_request. Credit it
    # properly instead of leaving requested_change=False / performed=None,
    # and fill instruction_request with the caption words that explain it
    # (only if it was still blank/"-").
    row["requested_change"] = True
    row["performed"] = True
    row["unexpected_change"] = False
    row.pop("_unexplained_segments", None)
    if str(row.get("instruction_request", "")).strip().lower() in UNVERIFIABLE_STATE_TOKENS:
        overlap = _caption_overlap_words(ref_s, tgt_s, caption)
        row["instruction_request"] = ", ".join(sorted(overlap)) if overlap else str(tgt_s)

    return row


def run_vlm_scoring(df: pd.DataFrame, dataset_root: str, verifier: VLMVerifier,
                    batch_size: int = 16, review_threshold: float = 0.7,
                    enable_backfill: bool = True) -> pd.DataFrame:
    """Run VLM scoring with improved backfill strategy."""
    n = len(df)
    vlm_results: List[dict] = [{}] * n

    print("\n  [Step 1] Running unified VLM audit...")
    for start in tqdm(range(0, n, batch_size), desc="[VLM Unified Audit]"):
        batch_idx = list(range(start, min(start + batch_size, n)))
        batch = df.iloc[batch_idx]
        results = verifier.run_unified_audit(batch["caption"].tolist(), batch["candidate_path"].tolist(), batch["target_path"].tolist())
        for i, res in zip(batch_idx, results):
            vlm_results[i] = res

    # Clean and normalize initial VLM outputs
    for i, res in enumerate(vlm_results):
        if res and "attribute_table" in res:
            res["attribute_table"] = normalize_and_deduplicate_attribute_table(res["attribute_table"])

    # ───── IMPROVED BACKFILL STRATEGY ─────
    if enable_backfill:
        missing_per_row: List[List[Tuple[str, str]]] = [[] for _ in range(n)]
        incomplete_indices = []

        for i, res in enumerate(vlm_results):
            if res is None or "error" in res:
                continue

            table = res.get("attribute_table", [])
            present = {_canon_key(r.get("part"), r.get("attribute")) for r in table}
            missing = [(p, a) for (p, a) in (ATTRIBUTE_MANDATORY_KEYS | SEMANTIC_MANDATORY_KEYS)
                      if _canon_key(p, a) not in present]

            if missing:
                missing_per_row[i] = missing
                incomplete_indices.append(i)

        if incomplete_indices:
            print(f"\n  [Step 2] Backfilling {len(incomplete_indices)} / {n} incomplete triplets...")

            for start in tqdm(range(0, len(incomplete_indices), batch_size), desc="[VLM Backfill]"):
                chunk = incomplete_indices[start:start + batch_size]
                extra = verifier.run_backfill_audit(
                    [df.iloc[i]["caption"] for i in chunk],
                    [df.iloc[i]["candidate_path"] for i in chunk],
                    [df.iloc[i]["target_path"] for i in chunk],
                    [missing_per_row[i] for i in chunk],
                )

                for i, extra_rows in zip(chunk, extra):
                    if not extra_rows:
                        table = vlm_results[i].setdefault("attribute_table", [])
                        have = {_canon_key(r.get("part"), r.get("attribute")) for r in table}

                        for p, a in missing_per_row[i]:
                            ck = _canon_key(p, a)
                            if ck in have:
                                continue
                            table.append({
                                "part": ck[0], "attribute": ck[1],
                                "reference_state": "unknown", "instruction_request": "-",
                                "target_state": "unknown",
                                "requested_change": False, "performed": None,
                                "unexpected_change": False, "confidence": 0.3,
                                "system_generated": True, "backfilled_inferred": True
                            })
                        continue

                    table = vlm_results[i].setdefault("attribute_table", [])
                    have = {_canon_key(r.get("part"), r.get("attribute")) for r in table}

                    for row in extra_rows:
                        if not isinstance(row, dict):
                            continue

                        k = _canon_key(row.get("part"), row.get("attribute"))
                        if k in have:
                            continue

                        row["part"] = k[0]
                        row["attribute"] = k[1]
                        row.setdefault("system_generated", False)
                        row["backfilled"] = True

                        table.append(row)
                        have.add(k)

    # ───── TAXONOMY PROCESSING ─────
    print(f"\n  [Step 3] Processing taxonomy and overrides...")

    all_flag_cols = [f"flag_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    all_reason_cols = [f"reason_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    semantic_keys = {_canon_key(p, a) for p, a in SEMANTIC_MANDATORY_KEYS}
    row_records: List[Dict] = []
    n_parse_failed = 0

    for i, res in enumerate(vlm_results):
        caption = df.iloc[i]["caption"].lower()
        row: Dict = {c: 0 for c in all_flag_cols}
        row.update({c: "" for c in all_reason_cols})
        row.update({
            "cat1_a_flaw": 0, "cat1_a_sub": "error", "cat1_b_flaw": 0, "cat1_b_sub": "error",
            "cat2_flaw": 0, "cat2_sub": "error", "cat3_flaw": 0, "cat3_sub": "error",
            "cat4_flaw": 0, "cat4_sub": "error", "cat5_flaw": 0, "cat5_sub": "error",
            "flag_incomplete_matrix": 0, "attr_matrix_mismatch": 0, "attr_matrix_drift": 0,
            "semantic_matrix_drift": 0, "flag_matrix_override": 0, "override_details": "",
            "vlm_avg_confidence": 0.0, "vlm_min_confidence": 0.0, "flag_needs_review": 1,
            "flag_unverifiable": 0, "unverifiable_rows": "",
        })

        is_error = res is None or "error" in res
        if is_error:
            n_parse_failed += 1
            row["vlm_audit_detail"] = json.dumps(res)
            row_records.append(row)
            continue

        original_table = res.get("attribute_table", [])
        original_keys = {_canon_key(r.get("part"), r.get("attribute")) for r in original_table}
        row["flag_incomplete_matrix"] = int(not ALL_MANDATORY_KEYS.issubset(original_keys))

        attr_table = ensure_mandatory_rows(original_table)
        res["attribute_table"] = attr_table

        attr_drift = semantic_drift = has_mismatch = False
        override_notes = []

        value_edit_failures = []
        semantic_reasons = {}

        identity_key = _canon_key("garment", "primary category/identity")

        for r in attr_table:
            if r.get("system_generated") and r.get("confidence", 0) < 0.4:
                continue
            _derive_edit_status(r, caption)

        for r in attr_table:
            if r.get("system_generated", False):
                continue

            key = _canon_key(r.get("part"), r.get("attribute"))
            unexpected = bool(r.get("unexpected_change", False))
            mismatch = bool(r.get("requested_change") is True and r.get("performed") is False)
            is_semantic = key in semantic_keys

            ref_s = r.get("reference_state", "-")
            tgt_s = r.get("target_state", "-")
            instr_s = r.get("instruction_request", "-")

            if mismatch:
                has_mismatch = True
                value_edit_failures.append(
                    '{}/{}: instruction requested "{}" but target shows "{}" (reference was "{}").'.format(
                        key[0], key[1], instr_s, tgt_s, ref_s
                    )
                )

            if unexpected:
                segments = r.get("_unexplained_segments")
                if segments:
                    seg_desc = "; ".join(
                        '"{}" -> "{}"'.format(rs, ts) for rs, ts in segments
                    )
                else:
                    seg_desc = '"{}" -> "{}"'.format(ref_s, tgt_s)

                if is_semantic:
                    sub = SEMANTIC_ROW_TO_TAXONOMY.get(key)

                    if key == identity_key and not _is_identity_violation(ref_s, tgt_s):
                        sub = "5_2_attribute_preservation_failure"

                    if sub:
                        semantic_drift = True
                        detail = '"{}/{}": {} -- this change was not requested in the modification instruction.'.format(
                            key[0], key[1], seg_desc
                        )
                        semantic_reasons.setdefault(sub, []).append(detail)
                else:
                    attr_drift = True
                    attr_str = key[1].lower()

                    if any(kw in attr_str for kw in ["fit", "silhouette", "length", "cut", "collar", "neckline"]):
                        sub = "5_3_structural_distortion"
                    else:
                        sub = "5_2_attribute_preservation_failure"

                    detail = '"{}/{}": {} -- this change was not requested in the modification instruction.'.format(
                        key[0], key[1], seg_desc
                    )
                    semantic_reasons.setdefault(sub, []).append(detail)

        if value_edit_failures:
            cat, sub = "4_ModTxt_Trgt_attribute_compliance", "4_2_value_edit_failure"
            res.setdefault(cat, {}).setdefault(sub, {})
            res[cat][sub]["has_flaw"] = True
            res[cat][sub]["reason"] = " | ".join(value_edit_failures)
            override_notes.append("4_2: {} attribute(s) unperformed".format(len(value_edit_failures)))

        for sub, details in semantic_reasons.items():
            cat = "5_semantic_preservation_failure"
            res.setdefault(cat, {}).setdefault(sub, {})
            res[cat][sub]["has_flaw"] = True
            res[cat][sub]["reason"] = " | ".join(details)
            override_notes.append("{}: {} drift(s) detected".format(sub, len(details)))

        row["attr_matrix_mismatch"] = int(has_mismatch)
        row["attr_matrix_drift"] = int(attr_drift)
        row["semantic_matrix_drift"] = int(semantic_drift)

        unverifiable_notes = []
        for r in attr_table:
            key = _canon_key(r.get("part"), r.get("attribute"))
            if key not in ALL_MANDATORY_KEYS:
                continue
            if _is_unverifiable_row(r):
                unverifiable_notes.append(f"{key[0]}/{key[1]}")

        row["flag_unverifiable"] = int(bool(unverifiable_notes))
        row["unverifiable_rows"] = ", ".join(unverifiable_notes)

        row["override_details"] = "; ".join(override_notes)
        row["flag_matrix_override"] = int(bool(override_notes))

        # Strip internal bookkeeping key before serializing — it's only used
        # to build precise reason text above and isn't part of the row schema.
        for r in attr_table:
            r.pop("_unexplained_segments", None)

        row["vlm_audit_detail"] = json.dumps(res)

        for section_key, sub_keys in TAXONOMY_SECTIONS.items():
            section = res.get(section_key, {})
            fired = []
            for sub_key in sub_keys:
                if bool(section.get(sub_key, {}).get("has_flaw", False)):
                    row[f"flag_{sub_key}"] = 1
                    row[f"reason_{sub_key}"] = section[sub_key].get("reason", "Flagged")
                    fired.append(sub_key)

            cat_num = re.match(r"^(\d+(?:_[ab])?)", section_key).group(1)
            row[f"cat{cat_num}_flaw"] = int(bool(fired))
            row[f"cat{cat_num}_sub"] = ",".join(fired) if fired else "none"

        conf_scores = [float(r.get("confidence", 1.0)) for r in attr_table
                      if isinstance(r.get("confidence"), (int, float)) and not r.get("system_generated", False)]
        row["vlm_avg_confidence"] = sum(conf_scores) / len(conf_scores) if conf_scores else 0.0
        row["vlm_min_confidence"] = min(conf_scores) if conf_scores else 0.0
        row["flag_needs_review"] = int(
            row["vlm_min_confidence"] < review_threshold
            or row["flag_incomplete_matrix"]
            or row["flag_unverifiable"]
        )

        row_records.append(row)

    if n_parse_failed:
        print(f"\n  [Warn] {n_parse_failed} / {n} triplets had parse errors")

    result_df = pd.DataFrame(row_records)
    df = pd.concat([df.reset_index(drop=True), result_df], axis=1)

    df["any_flaw"] = (
        df["cat1_a_flaw"] | df["cat1_b_flaw"] | df["cat2_flaw"] | df["cat3_flaw"] |
        df["cat4_flaw"] | df["cat5_flaw"] | df["attr_matrix_mismatch"] |
        df["attr_matrix_drift"] | df["semantic_matrix_drift"] |
        df["flag_incomplete_matrix"] | df["flag_unverifiable"]
    ).astype(int)

    return df

# ─────────────────────────────────────────────────────────────────────────────
# 6. EXPORT & RUNNER
# ─────────────────────────────────────────────────────────────────────────────

SUBCATEGORY_FLAG_RE = re.compile(r"^flag_(\d+(?:_[ab])?)_\d+_")
CATEGORY_MATRIX_EXTRAS: Dict[str, List[str]] = {
    "2": ["attr_matrix_mismatch"],
    "3": ["attr_matrix_drift", "semantic_matrix_drift"],
}


def _write_triplet_jsons(subset: pd.DataFrame, out_dir: str) -> None:
    """Write individual triplet JSON files."""
    for _, r in subset.iterrows():
        detail = {
            "triplet_id": r["triplet_id"],
            "candidate_path": r["candidate_path"],
            "target_path": r["target_path"],
            "caption": r["caption"],
            "min_confidence": r.get("vlm_min_confidence"),
            "matrix_override_details": r.get("override_details", ""),
            "unverifiable_rows": r.get("unverifiable_rows", ""),
            "vlm_analysis": _parse_vlm_json(r.get("vlm_audit_detail", "{}")),
        }
        with open(os.path.join(out_dir, f"triplet_{r['triplet_id']}.json"), "w") as f:
            json.dump(detail, f, indent=2, default=str)


def _export_condition(df: pd.DataFrame, condition, out_dir: str) -> int:
    """Export subset of dataframe matching condition."""
    subset = df[condition]
    if len(subset) == 0:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    subset.to_csv(os.path.join(out_dir, "samples.csv"), index=False)
    _write_triplet_jsons(subset, out_dir)
    return len(subset)


def export_results(df: pd.DataFrame, output_dir: str) -> None:
    """Export comprehensive audit results with hierarchical structure."""
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, "flaw_audit_results.csv"), index=False)

    subcat_cols = [c for c in df.columns if SUBCATEGORY_FLAG_RE.match(c)]
    summary_rows = []
    n = len(df)

    summary = {
        "dataset": {}, "main_categories": {}, "subcategories": {},
        "meta": {}, "overlap": {}, "statistics": {}, "matrix_statistics": {}
    }

    correct = int((df["any_flaw"] == 0).sum())
    flawed = n - correct
    summary["dataset"] = {
        "total_triplets": n,
        "clean_triplets": correct,
        "flawed_triplets": flawed,
        "clean_percent": round(100 * correct / max(n, 1), 2),
        "flawed_percent": round(100 * flawed / max(n, 1), 2),
    }

    categories = sorted({SUBCATEGORY_FLAG_RE.match(c).group(1) for c in subcat_cols})
    CATEGORY_NAMES = {
        "1_a": "ref_image_quality",
        "1_b": "trgt_image_quality",
        "2": "modification_text_quality",
        "3": "logical_constraint",
        "4": "ModTxt_Tgt_attribute_compliance",
        "5": "semantic_preservation_failure"
    }

    for cat_num in categories:
        cat_cols = [c for c in subcat_cols if SUBCATEGORY_FLAG_RE.match(c).group(1) == cat_num]
        extra_cols = [c for c in CATEGORY_MATRIX_EXTRAS.get(cat_num, []) if c in df.columns]
        condition = df[cat_cols + extra_cols].any(axis=1)
        count = _export_condition(df, condition, os.path.join(output_dir, CATEGORY_NAMES[cat_num]))
        summary_rows.append({
            "level": "category",
            "name": CATEGORY_NAMES[cat_num],
            "count": count,
            "pct": round(100 * count / max(n, 1), 2)
        })
        summary["main_categories"][CATEGORY_NAMES[cat_num]] = count

    for col in subcat_cols:
        name = col.replace("flag_", "")
        count = _export_condition(df, df[col] == 1, os.path.join(output_dir, "Subcategories", name))
        summary_rows.append({
            "level": "subcategory",
            "name": name,
            "count": count,
            "pct": round(100 * count / max(n, 1), 2)
        })
        summary["subcategories"][name] = count

    for cols in CATEGORY_MATRIX_EXTRAS.values():
        for col in cols:
            if col not in df.columns:
                continue
            count = _export_condition(df, df[col] == 1, os.path.join(output_dir, "Subcategories", col))
            summary_rows.append({
                "level": "subcategory",
                "name": col,
                "count": count,
                "pct": round(100 * count / max(n, 1), 2)
            })
            summary["subcategories"][col] = count

    meta_conditions = [
        ("MatrixOverride", df["flag_matrix_override"] == 1),
        ("IncompleteMatrix", df["flag_incomplete_matrix"] == 1),
        ("Unverifiable", df["flag_unverifiable"] == 1),
        ("NeedsReview", df["flag_needs_review"] == 1),
        ("Correct", df["any_flaw"] == 0),
    ]

    for name, condition in meta_conditions:
        count = _export_condition(df, condition, os.path.join(output_dir, name))
        summary_rows.append({
            "level": "meta",
            "name": name,
            "count": count,
            "pct": round(100 * count / max(n, 1), 2)
        })
        summary["meta"][name] = count

    overlap = Counter()
    for _, row in df.iterrows():
        cats = []
        if row["cat1_a_flaw"]: cats.append("Reference")
        if row["cat1_b_flaw"]: cats.append("Target")
        if row["cat2_flaw"]: cats.append("ModTxtIssue")
        if row["cat3_flaw"]: cats.append("Logical")
        if row["cat4_flaw"]: cats.append("ModTxtAttribute")
        if row["cat5_flaw"]: cats.append("Semantic")

        if len(cats) == 0:
            overlap["Correct"] += 1
        elif len(cats) == 1:
            overlap[f"Only {cats[0]}"] += 1
        elif len(cats) == 2:
            overlap[" + ".join(sorted(cats))] += 1
        else:
            overlap["Three or More"] += 1

    summary["overlap"] = dict(overlap)

    requested = performed = unexpected = 0
    for audit in df["vlm_audit_detail"]:
        parsed = _parse_vlm_json(audit)
        if not parsed:
            continue
        for attr in parsed.get("attribute_table", []):
            if attr.get("requested_change"):
                requested += 1
                if attr.get("performed"):
                    performed += 1
            if attr.get("unexpected_change"):
                unexpected += 1

    summary["matrix_statistics"] = {
        "requested_edits": requested,
        "performed_edits": performed,
        "failed_edits": requested - performed,
        "unexpected_changes": unexpected
    }

    total_main = sum(summary["main_categories"].values())
    total_sub = sum(summary["subcategories"].values())
    summary["statistics"] = {
        "avg_main_categories_per_flawed": round(total_main / max(flawed, 1), 2),
        "avg_subcategories_per_flawed": round(total_sub / max(flawed, 1), 2),
        "matrix_override_rate": round(100 * df["flag_matrix_override"].mean(), 2),
        "needs_review": int(df["flag_needs_review"].sum())
    }

    pd.DataFrame(summary_rows).to_csv(os.path.join(output_dir, "summary.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  [Export] Summary statistics:")
    print(f"    Total: {n} triplets | Clean: {correct} ({summary['dataset']['clean_percent']}%) | Flawed: {flawed} ({summary['dataset']['flawed_percent']}%)")
    print(f"    Matrix stats: {requested} requested, {performed} performed, {unexpected} unexpected changes")
    print(f"    Categories flagged: {total_main} | Subcategories flagged: {total_sub}")


def _row_fill_source(r: dict) -> str:
    """
    Determine how a mandatory attribute row entered the final attribute table.

    Returns:
        original   - produced by the initial unified VLM audit
        backfilled - produced by the dedicated backfill VLM
        inferred   - synthetic placeholder created when backfill failed
    """
    if r.get("backfilled_inferred", False):
        return "inferred"

    if r.get("backfilled", False):
        return "backfilled"

    return "original"


def export_backfill_report(df: pd.DataFrame, output_dir: str) -> None:
    """Write a SEPARATE report auditing backfill efficiency."""
    os.makedirs(output_dir, exist_ok=True)

    per_row_records = []
    per_triplet_records = []

    for _, row in df.iterrows():
        parsed = _parse_vlm_json(row.get("vlm_audit_detail", "{}"))
        if not parsed:
            continue
        attr_table = parsed.get("attribute_table", [])

        counts = {"original": 0, "backfilled": 0, "inferred": 0}
        for r in attr_table:
            key = _canon_key(r.get("part"), r.get("attribute"))
            if key not in ALL_MANDATORY_KEYS:
                continue
            source = _row_fill_source(r)
            counts[source] += 1
            per_row_records.append({
                "triplet_id": row["triplet_id"],
                "part": key[0],
                "attribute": key[1],
                "fill_source": source,
                "confidence": r.get("confidence"),
            })

        attempted = counts["backfilled"] + counts["inferred"]
        per_triplet_records.append({
            "triplet_id": row["triplet_id"],
            "original_rows": counts["original"],
            "backfilled_rows": counts["backfilled"],
            "inferred_rows": counts["inferred"],
            "total_mandatory_rows": sum(counts.values()),
            "backfill_success_rate": round(counts["backfilled"] / max(attempted, 1), 4) if attempted else None,
        })

    per_row_df = pd.DataFrame(per_row_records)
    per_triplet_df = pd.DataFrame(per_triplet_records)

    per_row_df.to_csv(os.path.join(output_dir, "backfill_rows_detail.csv"), index=False)
    per_triplet_df.to_csv(os.path.join(output_dir, "backfill_per_triplet.csv"), index=False)

    if len(per_row_df):
        total_original = int((per_row_df["fill_source"] == "original").sum())
        total_backfilled = int((per_row_df["fill_source"] == "backfilled").sum())
        total_inferred = int((per_row_df["fill_source"] == "inferred").sum())

        by_attr = (
            per_row_df[per_row_df["fill_source"] != "original"]
            .groupby(["part", "attribute", "fill_source"])
            .size()
            .unstack(fill_value=0)
        )
        by_attr.to_csv(os.path.join(output_dir, "backfill_by_attribute.csv"))
    else:
        total_original = total_backfilled = total_inferred = 0

    attempted = total_backfilled + total_inferred
    summary = {
        "total_mandatory_row_slots": len(per_row_df),
        "original_rows": total_original,
        "backfilled_rows": total_backfilled,
        "inferred_rows": total_inferred,
        "backfill_attempted": attempted,
        "backfill_success_rate": round(total_backfilled / attempted, 4) if attempted else None,
    }
    with open(os.path.join(output_dir, "backfill_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    rate_str = f"{summary['backfill_success_rate'] * 100:.1f}%" if summary["backfill_success_rate"] is not None else "n/a"
    print(f"\n  [Backfill Report] {total_backfilled}/{attempted} backfill attempts succeeded "
          f"({rate_str}), written to {output_dir}")


def run_pipeline(args: argparse.Namespace) -> pd.DataFrame:
    """Run complete audit pipeline."""
    print("\n" + "=" * 80)
    print("  FACap Flaw Audit Pipeline v3 (Enhanced Backfill + Semantic Detection)")
    print("=" * 80)

    if args.dataset_name.lower() == "fashioniq":
        df = load_fashionIQ_triplets(args.dataset_root)
    else:
        df = load_facap_triplets(args.dataset_name, args.dataset_root)

    print(f"  [Load] {len(df)} triplets loaded from {args.dataset_root}")

    if args.subset_n and args.subset_n < len(df):
        df = df.sample(n=args.subset_n, random_state=args.seed).reset_index(drop=True)
        print(f"  [Sample] Using {len(df)} triplets")

    df["candidate_path"] = df["candidate_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )
    df["target_path"] = df["target_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )

    verifier = VLMVerifier(
        model_id=args.vlm_model,
        device=args.device,
        attn_implementation=args.attn_implementation,
        max_new_tokens=args.vlm_max_tokens,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels
    )

    df = run_vlm_scoring(
        df, args.dataset_root, verifier,
        batch_size=args.vlm_batch_size,
        review_threshold=args.review_threshold,
        enable_backfill=not args.disable_backfill
    )

    export_results(df, args.output_dir)
    export_backfill_report(df, os.path.join(args.output_dir, "backfill_report"))
    print(f"\n  [Done] Output saved to {args.output_dir}\n")

    return df


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description="FACap Triplet Flaw Audit Pipeline v3")
    p.add_argument("--dataset_name", required=True, help="Dataset name (facap or fashioniq)")
    p.add_argument("--dataset_root", required=True, help="Root directory of dataset")
    p.add_argument("--subset_n", type=int, default=10, help="Number of triplets to audit")
    p.add_argument("--output_dir", default="./facap_outputs_v3", help="Output directory")
    p.add_argument("--vlm_model", default="Qwen/Qwen3-VL-8B-Instruct", help="VLM model ID")
    p.add_argument("--device", default="cuda:1", help="Device (e.g., cuda:0)")
    p.add_argument("--gpu_id", type=str, default=None, help="Pin CUDA_VISIBLE_DEVICES to this GPU")
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   choices=["flash_attention_2", "sdpa", "eager"], help="Attention implementation")
    p.add_argument("--vlm_max_tokens", type=int, default=3072, help="Max tokens per generation")
    p.add_argument("--vlm_batch_size", type=int, default=16, help="Batch size for VLM")
    p.add_argument("--min_pixels", type=int, default=None, help="Min pixels for processor")
    p.add_argument("--max_pixels", type=int, default=None, help="Max pixels for processor")
    p.add_argument("--review_threshold", type=float, default=0.7, help="Confidence threshold for review flag")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--disable_backfill", action="store_true", help="Disable backfill pass")

    args = p.parse_args()

    if args.gpu_id is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        print(f"[Setup] CUDA_VISIBLE_DEVICES set to: {args.gpu_id}")

    return args


if __name__ == "__main__":
    run_pipeline(parse_args())
