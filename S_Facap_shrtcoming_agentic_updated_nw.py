import argparse
import json
import os
import re
import warnings
from collections import Counter, defaultdict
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
# 1. MANDATORY KEYS, TAXONOMY & PROMPT TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

# Default fallback mandatory garment attributes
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

# Garment taxonomy based on visual attributes
GARMENT_TAXONOMY = {
    # C1: Casual upper (top, blouse, shirt, knitwear)
    "c1_casual_upper": {
        "members": ["top", "blouse", "shirt", "knitwear", "t-shirt", "tee", "sweater", "pullover", "hoodie"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("sleeve", "design/length"),
            ("neckline", "cut/collar"),
            ("overall", "fit/silhouette"),
            ("overall", "fabric/material"),
        },
        "optional_attributes": {
            ("closure", "type (e.g., button, zip)"),
            ("overall", "pocket"),
            ("overall", "logo/graphic"),
        }
    },
    # C2: Structured outer (jacket, coat, blazer, outerwear, suit)
    "c2_structured_outer": {
        "members": ["jacket", "coat", "blazer", "outerwear", "suit", "blazer", "cardigan", "trench"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("sleeve", "design/length"),
            ("overall", "fit/silhouette"),
            ("closure", "type (e.g., button, zip)"),
            ("overall", "fabric/material"),
            ("overall", "collar/lapel"),
        },
        "optional_attributes": {
            ("overall", "pocket"),
            ("overall", "logo/graphic"),
            ("overall", "length"),
        }
    },
    # C3: Full body (dress, jumpsuit, romper)
    "c3_full_body": {
        "members": ["dress", "jumpsuit", "romper", "playsuit", "gown", "maxi dress", "mini dress"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("overall", "fit/silhouette"),
            ("overall", "garment length"),
            ("overall", "fabric/material"),
        },
        "optional_attributes": {
            ("neckline", "cut/collar"),
            ("sleeve", "design/length"),
            ("overall", "pocket"),
            ("overall", "logo/graphic"),
            ("closure", "type (e.g., button, zip)"),
        }
    },
    # C4: Bottom only (skirt)
    "c4_bottom_only": {
        "members": ["skirt", "skirts"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("overall", "fit/silhouette"),
            ("overall", "garment length"),
            ("overall", "fabric/material"),
        },
        "optional_attributes": {
            ("closure", "type (e.g., button, zip)"),
            ("overall", "pocket"),
            ("overall", "logo/graphic"),
        }
    },
    # C5: Trouser (pants, jeans, shorts, activewear)
    "c5_trouser": {
        "members": ["pants", "jeans", "shorts", "trousers", "activewear", "leggings", "sweatpants"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("overall", "fit/silhouette"),
            ("overall", "garment length"),
            ("overall", "fabric/material"),
            ("closure", "type (e.g., button, zip)"),
        },
        "optional_attributes": {
            ("overall", "pocket"),
            ("overall", "logo/graphic"),
        }
    },
    # C6: Intimate (swimwear, lingerie)
    "c6_intimate": {
        "members": ["swimwear", "lingerie", "bra", "underwear", "bikini", "one-piece"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("neckline", "cut/collar"),
            ("overall", "fabric/material"),
        },
        "optional_attributes": {
            ("overall", "fit/silhouette"),
            ("closure", "type (e.g., button, zip)"),
        }
    },
    # C7: Compound (set)
    "c7_compound": {
        "members": ["set", "outfit", "ensemble", "combination"],
        "mandatory_attributes": {
            ("overall", "color"),
            ("overall", "pattern"),
            ("overall", "fit/silhouette"),
            ("overall", "fabric/material"),
        },
        "optional_attributes": {
            ("neckline", "cut/collar"),
            ("sleeve", "design/length"),
        }
    },
    # Accessories
    "accessory_footwear": {
        "members": ["shoe", "shoes", "sneaker", "boot", "heel", "sandal", "loafer", "flip-flop"],
        "mandatory_attributes": {
            ("footwear", "type"),
            ("footwear", "color"),
        },
        "optional_attributes": {
            ("footwear", "material"),
            ("footwear", "pattern"),
        }
    },
    "accessory_bag": {
        "members": ["bag", "purse", "handbag", "backpack", "satchel", "tote", "clutch"],
        "mandatory_attributes": {
            ("bag", "type"),
            ("bag", "color"),
        },
        "optional_attributes": {
            ("bag", "material"),
            ("bag", "pattern"),
        }
    },
}

# Global attributes (always mandatory in semantic section)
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

_STOPWORDS = {"a", "an", "the", "with", "and", "in", "of", "to", "for", "is", "are", "has", "featuring"}
_GENERIC_HEAD_NOUNS = {"jacket", "shirt", "pants", "dress", "garment", "item", "clothing", "top", "bottom"}

# ─────────────────────────────────────────────────────────────────────────────
# 2. GARMENT DETECTION & INSTRUCTION PARSING
# ─────────────────────────────────────────────────────────────────────────────

def detect_garments_in_instruction(caption: str) -> Dict[str, List[str]]:
    """
    Detect which garment types and accessories are mentioned in the instruction.
    Returns dict mapping taxonomy class to list of detected terms.
    """
    caption_lower = caption.lower()
    detected = defaultdict(list)
    
    for tax_class, config in GARMENT_TAXONOMY.items():
        for member in config["members"]:
            if member in caption_lower:
                detected[tax_class].append(member)
    
    return dict(detected)


def get_mandatory_keys_for_garments(detected_garments: Dict[str, List[str]]) -> Set[Tuple[str, str]]:
    """
    Get combined mandatory attribute keys for all detected garment classes in multi-garment taxonomy.
    """
    if not detected_garments:
        return ATTRIBUTE_MANDATORY_KEYS
    
    keys = set()
    for tax_class in detected_garments:
        if tax_class in GARMENT_TAXONOMY:
            keys.update(GARMENT_TAXONOMY[tax_class]["mandatory_attributes"])
            
    return keys if keys else ATTRIBUTE_MANDATORY_KEYS


def is_explicit_change_request(caption: str, attribute: str) -> bool:
    """
    Check if a caption describes a change or a target state for an attribute,
    handling direct action verbs, state descriptors, and implicit attribute values.
    """
    caption_lower = caption.lower().strip()
    attr_lower = attribute.lower().strip()
    
    # 1. Value/Descriptor Matching 
    # Crucial for when the attribute name (e.g., "color") isn't stated, 
    # but its value (e.g., "metallic", "black") is.
    descriptor_groups = {
        "color": ["black", "white", "red", "blue", "green", "yellow", "pink", "purple", "orange", "brown", "beige", "navy", "grey", "gray", "cream", "tan", "gold", "silver", "multicolor", "darker", "lighter"],
        "pattern": ["solid", "striped", "stripe", "floral", "plaid", "checkered", "polka dot", "print", "graphic"],
        "fit": ["fitted", "slim", "loose", "relaxed", "oversized", "straight", "flowy", "tighter", "silhouette"],
        "length": ["longer", "shorter", "long", "short", "cropped", "standard length", "full length"],
        "sleeve": ["sleeveless", "short sleeve", "long sleeve", "racerback", "strapless", "strap"],
        "neckline": ["round", "v-neck", "crew", "collar", "neck"],
        "fabric": ["sheen", "smooth", "texture", "metallic", "leather", "cotton", "denim", "silk"]
    }
    
    # Check if any descriptor for the targeted attribute is mentioned in the caption
    for group, values in descriptor_groups.items():
        if group in attr_lower:
            if any(re.search(rf"\b{re.escape(val)}\b", caption_lower) for val in values):
                return True

    # 2. Core Attribute Name Extraction
    # Extracts keywords like "neckline", "graphic", "length" from complex attribute names like "overall/garment length"
    attr_keywords = [
        kw for kw in re.sub(r"\(.*?\)", "", attr_lower).replace("/", " ").split()
        if len(kw) > 2
    ]
    
    # Check if the core attribute itself is directly mentioned (e.g., "lacks any graphic", "round neckline")
    for kw in attr_keywords:
        if re.search(rf"\b{re.escape(kw)}\b", caption_lower):
            return True

    # 3. Direct Verb Matching (Your original logic as a fallback)
    change_verbs = ["change", "make", "add", "remove", "modify", "replace", "switch", "alter", "transform"]
    for verb in change_verbs:
        for kw in attr_keywords:
            if re.search(rf"\b{verb}\b.*\b{re.escape(kw)}\b", caption_lower):
                return True
                
    return False


def _canon_attr(attribute) -> str:
    """Normalize an attribute name."""
    a = re.sub(r"\(.*?\)", "", str(attribute)).strip().lower()
    a = re.sub(r"\s+", " ", a)
    return a


def _canon_key(part, attribute) -> Tuple[str, str]:
    return (str(part).strip().lower(), _canon_attr(attribute))


ALL_MANDATORY_KEYS = {_canon_key(p, a) for p, a in
                      (ATTRIBUTE_MANDATORY_KEYS | SEMANTIC_MANDATORY_KEYS)}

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

UNIFIED_AUDIT_PROMPT = """TASK: Audit a fashion CIR triplet. RETURN ONLY VALID JSON.
DO NOT GENERATE COMMENTARY, MARKDOWN, OR EXTRA TEXT. JSON ONLY.
CRITICAL: If the instruction mentions MULTIPLE distinct garments (e.g., "jacket AND shoes", "outfit with shirt and pants"),
RETURN AN ARRAY OF SEPARATE AUDIT OBJECTS, one per garment type detected.

Each object in the array should focus on that garment's attributes.

DO NOT RETURN A SINGLE JSON - return JSON array if multiple garments detected.

You audit:
1. REFERENCE image (source garment)
2. TARGET image (modified/retrieved garment)
3. MODIFICATION INSTRUCTION (text request)
===========================================================
INSTRUCTION GROUNDING RULE (CRITICAL FIX)
===========================================================

For EVERY row in attribute_table:

1. **instruction_request** MUST contain ONLY text that EXPLICITLY requests a change to that attribute.
   - "change color to red" ✓ (explicit request)
   - "the color is red" ✗ (description, not request)
   - "make sleeves short" ✓ (explicit request)
   - "sleeves are short" ✗ (description, not request)

2. If the instruction does NOT explicitly request a change to this specific attribute:
   - Set `instruction_request`: "-"
   - Set `requested_change`: false
   - Set `performed`: null (NOT false)

3. Do NOT copy full descriptions into `instruction_request` if they are not change requests.

4. Check actual change EVIDENCE in images:
   - If reference and target differ visually AND the instruction did NOT request this change → unexpected_change=true
   - If reference and target match AND instruction requested change → performed=false

===========================================================
CORE PRINCIPLE
===========================================================
Only call something a preservation failure when the change is:
1. visually supported by the images,
2. not requested by the instruction,
3. and belongs to that specific preservation category.

CRITICAL INSTRUCTION GROUNDING RULE:
DO NOT infer changes from text alone.
DO NOT penalize a preservation category merely because something is less visible.
For every row in `attribute_table`:
- `instruction_request` MUST ONLY contain text explicitly mentioned in the MODIFICATION INSTRUCTION.
- If the MODIFICATION INSTRUCTION does NOT explicitly ask to change that specific part/attribute, set `instruction_request`: "-", `requested_change`: false, and `performed`: null.
- NEVER copy target image descriptions into `instruction_request` if they were not explicitly requested in text.

===========================================================
For GARMENT ATTRIBUTES (Section A):
===========================================================

Check ONLY attributes that are MANDATORY for this garment type:

- C1 (top/shirt): MUST check color, pattern, sleeve, neckline, fit, fabric
- C2 (jacket/coat): MUST check color, pattern, sleeve, fit, closure, fabric, collar/lapel
- C3 (dress): MUST check color, pattern, fit, length, fabric (neckline/sleeve optional)
- C4 (skirt): MUST check color, pattern, fit, length, fabric
- C5 (pants): MUST check color, pattern, fit, length, fabric, closure
- C6 (swimwear): MUST check color, pattern, neckline, fabric

DO NOT include non-mandatory attributes for this garment type as mandatory rows.


===========================================================
Task 1: Comprehensive Triplet Flaw Taxonomy
===========================================================
Category 1: Image Quality
- 1a.1_noisy / 1b.1_noisy: Blurry, low res, corrupted.
- 1a.2_heavy_occlusion / 1b.2_heavy_occlusion: Garment is mostly hidden or impossible to inspect.
- 1a.3_wrong category / 1b.3_wrong category: Image is unrelated domain.
in the above ,a refers to reference, b refers to target images respectively.
Category 2: Modification Text Issues (M)
- 2.1_contradictory_noisy: The instruction contradicts itself or contains internally inconsistent requests.
- 2.2_subjective_hedge: Uses subjective terms (e.g., "nicer", "better", "cooler", "more beautiful", etc.).
- 2.3_absolute_target_desc:
    CRITICAL FLAG.
    The instruction describes the target as if it were a standalone image caption
    rather than specifying a relative modification.

    Examples that SHOULD be flagged:
    - "the dress has short sleeves and a curved neckline"
    - "the top is simpler with a white base"
    - "the outfit features a straight silhouette"
    - "the dress is cropped and has a round neckline"

    These describe target state rather than explicitly requesting a transformation.

    Relative edit examples that should NOT be flagged:
    - "this dress has short sleeves compared to first dress"
    - "make the neckline round rather than curved as in first dress"


    If the sentence primarily describes what the target IS rather than what should CHANGE,
    set has_flaw=true.
- 2.4_underspecified:Vague/open-ended, applies to multiple valid targets without constraints that do NOT specify the exact new target value (e.g., "has a different neckline" without stating WHICH neckline, or "change the pattern" or "without black").
Category 3: Logical Constraint (R<->M)
- 3.1_noop: Text requests a change the reference ALREADY HAS. (If Ref and Target images are IDENTICAL and also if the text is asking for what already exists in reference).
- 3.2_logical_infeasibility: Physically or semantically impossible edit (e.g., "Add sleeves" to a pant).
- 3.3_spatial_ambiguity: Instruction lacks positional grounding when multiple locations are possible in refernce image (e.g., "move the logo side").
- 3.4_referential_ambiguity: Multiple valid targets in the reference (e.g., "make it yellow" when there are 3 items in reference image as jacket or shirt or pant or bag ).
- 3.5_text_Reference_grounding_Failure: Instruction requests changing an attribute that is not present or applicable to the referenced object.

Category 4: Modification Text Attribute Compliance (M<->T)
- 4.1_missing_attribute: requested attribute missing in target. (the text asked for a attribute instead of attribute value like adding a sleeve but target fails to have it then, flag this).
- 4.2_value_edit_failure: Edit performed but with a reversed/wrong value.
- 4.3_Global_Level_Edit_Incompleteness: A higher-level requested transformation is only partially implemented.

Use this only for genuinely broad edits involving multiple coordinated changes,
such as:
- requested viewpoint change but only framing changed,
- requested style change but only one component changed,
- requested complete background transformation but only part changed.
Do NOT use this for ordinary garment attribute failures that belong in 4.1 or 4.2.

Category 5: Semantic Preservation Failure (R<->M<->T)
Note:the below are applicable only when the instruction does NOT explicitly request that change and 2.3_absolute_target_desc is false.
- 5.1_identity_violation about the category of the primary object.flag only if the primary garment category changes (e.g., jacket -> shirt, dress -> top, pants -> skirt).
- 5.2_attribute_preservation_failure 
An unspecified visual attribute changes either in primary or secondary objects.
This is only for visual attributes that are NOT explicitly requested in the instruction.
Examples:
- bag color changes
- shoe type changes
- accessory changes
- garment attribute changes

If an accessory remains present but changes appearance,
prefer 5.2 rather than 5.8.

- 5.3_structural_distortion
The object's structure, geometry, or construction changes unintentionally but not the color or pattern changes as these covered under attribute_preservation_failure. 
This is a structural change that is not requested in the instruction.

Examples:
- neckline shape changes unintentionally
- dress becomes distorted
- sleeves structurally change when not requested
- garment length changes when not requested
- silhouette changes when not requested

IMPORTANT:
A legitimate requested garment change must NOT be called structural distortion.

- 5.4_inter_object_relationship
Objects remain present, but their spatial or semantic relationship changes.

Examples:
- handbag was held in right hand but becomes detached
- bag moves from beside person to ground
- shoes move to an unrelated location
- two objects that were adjacent become separated

IMPORTANT:
If the object disappears completely, use 5.8_object_count instead.

- 5.5_pose_action:
    The MODEL'S BODY POSE,ACTION , ARTICULATION, OR HAND POSITION changes unexpectedly.
    STRICT EVIDENCE RULE:
    Compare body orientation (side profile, front facing, 3/4 view), arm positions, and HAND PLACEMENT (e.g., hands clasped at waist vs. hanging at sides vs. hand resting on hip/thigh vs. grasping coat).
    If hand placement or body orientation changes without an explicit request in text, set `unexpected_change: true` in Section C row 1 and flag `5.5_pose_action`.
    Flag 5.5 ONLY when there is clear evidence that the person's body articulation
or action changed.

Examples that SHOULD trigger 5.5:
- both arms down -> one arm raised
- standing -> sitting
- left leg straight -> left leg bent
- hand on hip -> hand away from hip
- walking -> standing
- torso/body visibly rotated as part of a different body pose
- left/right limb configuration materially changes

- 5.6_viewpoint
The CAMERA VIEWPOINT, CAMERA ANGLE, OR FRAMING changes unexpectedly.

Examples:
- front view -> rear view
- rear view -> side view
- full-body -> close-up
- eye-level -> high-angle view
- camera moves substantially left/right
- framing changes substantially

IMPORTANT:
Viewpoint and pose are separate.

A camera/framing change is NOT automatically a pose change.

If the person has the same articulation but the camera moves,
flag 5.6, not 5.5.

If both body articulation and camera viewpoint clearly change,
both may be flagged.

- 5.7_global_environment -Background, illumination, weather, scene style, or other global environment
changes unexpectedly.
- 5.8_object_count - The number of distinct objects changes unexpectedly.like if a handbag disappears or added,additional hat or jackets also counted.
===========================================================
SPECIAL RULE FOR POSE
===========================================================
First determine whether the actual BODY ARTICULATION changed.

Compare:

- head orientation
- torso orientation
- left arm position
- right arm position
- left leg position
- right leg position
- hand position when visible
- sitting/standing/walking state

If these are substantially consistent,
pose is preserved.

If only garment visibility changed,
pose is preserved.
ONLY flag pose when there is positive evidence of changed articulation/action.

===========================================================
SPECIAL RULE FOR VIEWPOINT
===========================================================
Viewpoint is determined from CAMERA/IMAGE GEOMETRY,
not from garment appearance.

Compare:

- front / rear / side orientation
- camera elevation
- horizontal viewing angle
- image framing
- full-body vs close-up
- amount of surrounding scene visible

If framing changes but body articulation does not,
flag viewpoint only.

Do NOT convert framing differences into pose differences.

===========================================================
SPECIAL RULE FOR OBJECT COUNT
===========================================================

Count distinct visible objects in REFERENCE and TARGET.

If:

REFERENCE = 4 objects
TARGET = 3 objects

and the missing object was not requested to be removed:

5.8_object_count = true

If the object remains but its color/type/appearance changes:

5.2_attribute_preservation_failure = true

If the object remains but moves relative to another object:

5.4_inter_object_relationship = true

Do NOT flag object count merely because an object becomes partially occluded.
===========================================================
SPECIAL RULE FOR ACCESSORIES
===========================================================

Accessories such as:

- handbags
- shoes
- belts
- jewelry

are NOT automatically part of primary garment identity.

If the bag remains but its attributes change:
→ 5.2_attribute_preservation_failure

If the bag disappears:
→ 5.8_object_count

If the bag moves relative to the person:
→ 5.4_inter_object_relationship

If the primary garment category changes:
→ 5.1_identity_violation
IMPORTANT DIRECTIVES FOR SECTION C (SEMANTIC DRIFT):Complete Section C of the matrix (Task 2) BEFORE answering 5.4-5.8.
1. All semantic attributes are strictly preserved! 
For pose - If the camera angle, framing (e.g., close-up vs full-body), or model pose changes between Reference and Target, and the instruction did NOT ask for that change, you MUST set `unexpected_change: true` for that row in Section C. 
2. Base 5.1,5.4-5.8 on Section C directly -- if a Section C row has unexpected_change=true, the matching 5.x subcategory MUST have has_flaw=true.
Keep every state
description in Section C to 12 words or fewer.
Also, semantic drift should be checked against the modification text. It should only be flagged if the modification text is empty and drift is present, or if the modification text changes but does not completely describe the drift. 

IMPORTANT Note: if instruction intended for skirt or pants to be changed but the other is changed instead, it is a semantic drift in concerned category and should be flagged.
===========================================================
Task 2: Hybrid Boolean Attribute Matrix
===========================================================

If instruction mentions MULTIPLE garments, output ARRAY like:
[
  {{ audit_object_1: jacket details }},
  {{ audit_object_2: shoes details }},
  {{ audit_object_3: overall scene }}
]

Each object:
- "garment_focus": "jacket" (which garment this audit focuses on)
- "1_a_ref_image_quality": {...}
- ... (full audit structure)
- "attribute_table": [... mandatory rows for THIS garment only ...]

If single garment, output single JSON object (not array).

Output THREE sections of rows in attribute_table:
Include ONLY mandatory attributes for the detected garment class in section A, optional attributes in section B (if clearly present or changed), and mandatory semantic preservation rows in section C.
SECTION A: Mandatory Garment Attributes (exactly 10 rows, keep states to 1-4 words)
for dress/top populate ,below attributes in section A,similarly for other garment types based on taxonomy.
1. overall/color  2. overall/pattern  3. sleeve/design/length  4. neckline/cut/collar
5. overall/fit/silhouette  6. closure/type(e.g., button, zip)  7. overall/fabric/material
8. overall/garment length  9. overall/pocket  10. overall/logo/graphic

SECTION B: Optional Localized Attributes -- AT MOST 3 rows, only if clearly present or changed.
Include ONLY clearly visible or clearly changed localized attributes.

Examples:
- bag / color
- bag / type
- footwear / type
- hem / shape
- cuff / design
Do NOT use view-dependent parts (e.g. "front view").

SECTION C: Mandatory Semantic Preservation Rows (exactly 6 rows, <=12 words per state)
1. garment/primary category/identity -- The core class of the main item (e.g., jacket, dress, skirt, pants).
2. model/pose/action -- Specify EXACT body facing angle like left vs right AND arm/hand position (e.g. "front facing, hands clasped at waist" vs "side profile, hand at hip").
3. camera/viewpoint/angle -- camera viewpoint, viewing angle, framing(e.g., close-up vs full-body).
4. scene/background/lighting -- background context, illumination.
5. scene/object count -- count of distinct objects in the scene.
6. scene/inter-object relationship -- relative spatial arrangement between scene objects.


For EACH row: requested_change (bool), performed (bool|null, MUST be null if requested_change is false), unexpected_change (bool), confidence (float 0-1).
The attribute_table MUST contain:

10 mandatory garment rows
+
0-3 optional rows
+
6 mandatory semantic rows.

Never omit a mandatory row.

If unknown, output "unknown".

Do NOT skip the row.

Output STRICTLY this JSON shape, no markdown, no commentary, no trailing commas:

{{
  "garment_focus": "skirt",  // or omit if single garment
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
    {{"part": "overall", "attribute": "color", "reference_state": "black", "instruction_request": "<observed color in instruction>", "target_state": "observed color in target image", "requested_change": true, "performed": true, "unexpected_change": false, "confidence": 0.95}},
    {{"part": "closure", "attribute": "type (e.g., button, zip)", "reference_state": "zip", "instruction_request": "-", "target_state": "zip", "requested_change": false, "performed": null, "unexpected_change": false, "confidence": 0.9}},
    {{"part": "model", "attribute": "pose/action", "reference_state": "front facing, hands on hips", "instruction_request": "-", "target_state": "3/4 turn, one hand on hip", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.85}},
    {{"part": "camera", "attribute": "viewpoint/angle", "reference_state": "close-up", "instruction_request": "-", "target_state": "full-body", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.9}},
    {{"part": "scene", "attribute": "background/lighting", "reference_state": "plain white, even light", "instruction_request": "-", "target_state": "plain white, even light", "requested_change": false, "performed": null, "unexpected_change": false, "confidence": 0.9}},
    {{"part": "scene", "attribute": "object count", "reference_state": "1 person, 1 garment", "instruction_request": "-", "target_state": "1 person, 1 garment", "requested_change": false, "performed": null, "unexpected_change": false, "confidence": 0.9}},
    {{"part": "scene", "attribute": "inter-object relationship", "reference_state": "n/a, single subject", "instruction_request": "-", "target_state": "n/a, single subject", "requested_change": false, "performed": null, "unexpected_change": false, "confidence": 0.9}}
  ]
}}
MODIFICATION INSTRUCTION: "{caption}"
"""

BACKFILL_PROMPT_TEMPLATE = """You are re-checking a REFERENCE/TARGET fashion image pair. Your previous answer for this pair omitted some required rows. Do not repeat rows you already answered -- answer ONLY the rows listed below.

MODIFICATION INSTRUCTION: "{caption}"

ROWS TO ANSWER (answer every single one, in this order):
{missing_rows_list}

For each row, compare the REFERENCE and TARGET images directly and give your best concrete visual estimate. Only use "unknown" if that specific region is fully out of frame or not visible in BOTH images -- if you can see it at all, describe what you see, even with lower confidence.

If requested_change is false, `performed` MUST be null (not false).

Output STRICTLY a JSON array (no markdown, no commentary, no trailing commas), one object per row, in the same order as the list above, e.g.:

[
  {{"part": "model", "attribute": "pose/action", "reference_state": "front facing, hands on hips", "instruction_request": "-", "target_state": "3/4 turn, one hand on hip", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.85}}
]
"""

# ─────────────────────────────────────────────────────────────────────────────
# 2. HELPER & PARSING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────


def _repair_truncated_json(candidate: str) -> str:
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
    if preferred == "flash_attention_2":
        try:
            import flash_attn
            return "flash_attention_2"
        except ImportError:
            print("[warn] flash-attn not installed, falling back to attn_implementation='sdpa'")
            return "sdpa"
    return preferred


def _normalize_descriptor(text: str) -> str:
    text = text.lower().strip()
    replacements = {
        "multicolored": "multicolor",
        "multi-colored": "multicolor",
        "three-quarter": "three quarter",
        "three-quarter-length": "three quarter",
        "full-length": "full length",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def _target_described_in_caption(
    target_state: str,
    caption: str,
    attribute: str = ""
) -> bool:
    tgt = _normalize_descriptor(target_state)
    cap = _normalize_descriptor(caption)

    if not tgt or not cap:
        return False

    if tgt in ("unknown", "-", "none"):
        return False

    descriptor_groups = {
        "color": [
            "black", "white", "red", "blue", "green",
            "yellow", "pink", "purple", "orange",
            "brown", "beige", "navy", "grey", "gray",
            "cream", "tan", "gold", "silver",
            "multicolor"
        ],
        "pattern": [
            "solid", "striped", "stripe",
            "floral", "plaid", "checkered",
            "herringbone", "polka dot",
            "animal print", "paisley",
            "geometric"
        ],
        "fit": [
            "fitted", "slim", "loose",
            "relaxed", "oversized",
            "straight", "flowy"
        ],
        "sleeve": [
            "sleeveless", "short sleeve",
            "three quarter", "full length",
            "long sleeve"
        ],
    }

    attr_l = attribute.lower().strip()
    descriptors = []
    for group, values in descriptor_groups.items():
        if group in attr_l or attr_l in group:
            descriptors.extend(values)

    target_values = [d for d in descriptors if d in tgt]
    if target_values:
        return any(d in cap for d in target_values)

    tgt_words = {
        w for w in re.findall(r"[a-z]+", tgt)
        if w not in _STOPWORDS
        and w not in _GENERIC_HEAD_NOUNS
        and len(w) > 2
    }

    if not tgt_words:
        return False

    cap_words = set(re.findall(r"[a-z]+", cap))
    return len(tgt_words & cap_words) >= max(1, len(tgt_words) // 2)

# ─────────────────────────────────────────────────────────────────────────────
# 3. VLM VERIFIER & PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class VLMVerifier:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
                 device: str = "cuda:3", attn_implementation: str = "flash_attention_2",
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

        print(f"[Setup] Loading {model_id} on {device} (attn_implementation={attn_impl}) ...")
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
        from qwen_vl_utils import process_vision_info
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
        image_inputs, video_inputs = process_vision_info(messages_batch)

        inputs = self.processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(self.model.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                temperature=0.05, top_p=0.90, repetition_penalty=1.0,
                pad_token_id=self.processor.tokenizer.pad_token_id
            )

        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def run_unified_audit(self, captions: List[str], cand_paths: List[str], target_paths: List[str]) -> List[dict]:
        messages_batch, valid_indices = [], []
        for i, (cap, cand_p, tgt_p) in enumerate(zip(captions, cand_paths, target_paths)):
            if not cand_p or not tgt_p or not os.path.isfile(cand_p) or not os.path.isfile(tgt_p):
                continue
            prompt = UNIFIED_AUDIT_PROMPT.replace("{caption}", cap)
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
# 6. MULTI-OBJECT AUDIT PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def normalize_multi_object_result(result: object, detected_garments: Dict[str, List[str]]) -> List[dict]:
    """
    Convert VLM result (which may be single dict or array) into normalized array of audit objects.
    Handles both cases and ensures consistency.
    """
    if isinstance(result, list):
        # Already an array - validate each object
        return [r for r in result if isinstance(r, dict)]
    elif isinstance(result, dict) and "error" not in result:
        # Single object - wrap in array if multi-garment detected
        if len(detected_garments) > 1:
            return [result]  # Still return as array for consistency
        else:
            return [result]
    else:
        return []


def apply_instruction_grounding_overrides(audit_objects: List[dict], caption: str) -> List[dict]:
    """
    Apply system-level instruction grounding fixes to attribute tables.
    Fixes issues like:
    - Marking descriptions as explicit change requests
    - Properly parsing watercolor/pattern mentions
    - Grounding instruction_request to actual caption text
    """
    for audit_obj in audit_objects:
        if "error" in audit_obj or "attribute_table" not in audit_obj:
            continue
        
        attr_table = audit_obj.get("attribute_table", [])
        caption_lower = caption.lower()
        
        for row in attr_table:
            if row.get("system_generated", False):
                continue
            
            part = str(row.get("part", "")).lower()
            attribute = str(row.get("attribute", "")).lower()
            req_text = str(row.get("instruction_request", "")).lower().strip()
            
            if len(req_text) > 100 or (req_text == caption_lower):
                actual_request = "-"
                #sai need to change --th instrtn may nt fall in this regex and making instr to -
                if is_explicit_change_request(caption, attribute):
                    matches = re.search(rf"change\s+(?:the\s+)?{re.escape(attribute)}s?\s+to\s+(.+?)(?:\.|,|and)", caption_lower)
                    if matches:
                        actual_request = matches.group(1).strip()
                
                row["instruction_request"] = actual_request
                row["requested_change"] = (actual_request != "-")
                if not row["requested_change"]:
                    row["performed"] = None
            
            if attribute in ["pattern", "color"]:
                target_state = str(row.get("target_state", "")).lower()
                #sai change reguired for fixed patterns else making instr to -
                if "pattern" in attribute:
                    pattern_keywords = ["watercolor", "floral", "striped", "solid", "plaid", "checkered", 
                                      "polka", "geometric", "animal", "paisley", "printed", "embroidered"]
                    
                    for keyword in pattern_keywords:
                        if keyword in target_state and keyword in caption_lower:
                            if is_explicit_change_request(caption, "pattern"):
                                row["requested_change"] = True
                                row["instruction_request"] = keyword
                            else:
                                row["requested_change"] = False
                                row["instruction_request"] = "-"
                            break
    
    return audit_objects

# ─────────────────────────────────────────────────────────────────────────────
# 5. VLM SCORING & GROUNDED IN-PLACE OVERRIDE
# ─────────────────────────────────────────────────────────────────────────────

UNVERIFIABLE_STATE_TOKENS = {"unknown", "", "-"}
UNVERIFIABLE_CONF_FLOOR = 0.35


def _is_unverifiable_row(r: dict) -> bool:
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


def ensure_mandatory_rows(attr_table, mandatory_attr_keys: Optional[Set[Tuple[str, str]]] = None):
    if mandatory_attr_keys is None:
        mandatory_attr_keys = ATTRIBUTE_MANDATORY_KEYS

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
    for part, attr in mandatory_attr_keys:
        if _canon_key(part, attr) not in existing:
            attr_table.append(make_placeholder(part, attr))
    for part, attr in SEMANTIC_MANDATORY_KEYS:
        if _canon_key(part, attr) not in existing:
            attr_table.append(make_placeholder(part, attr))
    return attr_table


def run_vlm_scoring(df: pd.DataFrame, dataset_root: str, verifier: VLMVerifier,
                    batch_size: int = 16, review_threshold: float = 0.7,
                    enable_backfill: bool = True) -> pd.DataFrame:
    n = len(df)
    vlm_results: List[dict] = [{}] * n

    for start in tqdm(range(0, n, batch_size), desc="[VLM Unified Audit]"):
        batch_idx = list(range(start, min(start + batch_size, n)))
        batch = df.iloc[batch_idx]
        results = verifier.run_unified_audit(batch["caption"].tolist(), batch["candidate_path"].tolist(), batch["target_path"].tolist())
        for i, res in zip(batch_idx, results):
            vlm_results[i] = res

    if enable_backfill:
        missing_per_row: List[List[Tuple[str, str]]] = [[] for _ in range(n)]
        for i, res in enumerate(vlm_results):
            if res is None or "error" in res:
                continue
            caption = df.iloc[i]["caption"]
            detected = detect_garments_in_instruction(caption)
            garment_keys = get_mandatory_keys_for_garments(detected)
            required_keys = garment_keys | SEMANTIC_MANDATORY_KEYS
            
            table = res.get("attribute_table", [])
            present = {_canon_key(r.get("part"), r.get("attribute")) for r in table}
            missing = [(p, a) for (p, a) in required_keys if _canon_key(p, a) not in present]
            if missing:
                missing_per_row[i] = missing

        backfill_idxs = [i for i, m in enumerate(missing_per_row) if m]
        if backfill_idxs:
            print(f"  [Backfill] {len(backfill_idxs)} / {n} triplets missing mandatory rows -- re-querying.")
            for start in tqdm(range(0, len(backfill_idxs), batch_size), desc="[VLM Backfill]"):
                chunk = backfill_idxs[start:start + batch_size]
                extra = verifier.run_backfill_audit(
                    [df.iloc[i]["caption"] for i in chunk],
                    [df.iloc[i]["candidate_path"] for i in chunk],
                    [df.iloc[i]["target_path"] for i in chunk],
                    [missing_per_row[i] for i in chunk],
                )
                for i, extra_rows in zip(chunk, extra):
                    if not extra_rows:
                        continue
                    table = vlm_results[i].setdefault("attribute_table", [])
                    have = {_canon_key(r.get("part"), r.get("attribute")) for r in table}
                    for row in extra_rows:
                        if not isinstance(row, dict):
                            continue
                        k = _canon_key(row.get("part"), row.get("attribute"))
                        if k in have:
                            continue
                        row["system_generated"] = False
                        row["backfilled"] = True
                        table.append(row)
                        have.add(k)

    all_flag_cols = [f"flag_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    all_reason_cols = [f"reason_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    semantic_keys = {_canon_key(p, a) for p, a in SEMANTIC_MANDATORY_KEYS}
    row_records: List[Dict] = []
    n_parse_failed = 0
    failed_parse_samples = []

    for i, res in enumerate(vlm_results):
        caption = df.iloc[i]["caption"].lower()
        detected_garments = detect_garments_in_instruction(caption)
        garment_keys = get_mandatory_keys_for_garments(detected_garments)
        
        row: Dict = {c: 0 for c in all_flag_cols}
        row.update({c: "" for c in all_reason_cols})
        row.update({
            "cat1_a_flaw": 0, "cat1_a_sub": "error", "cat1_b_flaw": 0, "cat1_b_sub": "error", "cat2_flaw": 0, "cat2_sub": "error",
            "cat3_flaw": 0, "cat3_sub": "error", "cat4_flaw": 0, "cat4_sub": "error",
            "cat5_flaw": 0, "cat5_sub": "error",
            "flag_incomplete_matrix": 0, "attr_matrix_mismatch": 0, "attr_matrix_drift": 0,
            "semantic_matrix_drift": 0, "flag_matrix_override": 0, "override_details": "",
            "vlm_avg_confidence": 0.0, "vlm_min_confidence": 0.0, "flag_needs_review": 1,
            "flag_unverifiable": 0, "unverifiable_rows": "",
        })

        is_error = res is None or "error" in res
        if is_error:
            n_parse_failed += 1
            if len(failed_parse_samples) < 3 and isinstance(res, dict) and "raw" in res:
                failed_parse_samples.append({
                    "triplet_id": i,
                    "sample_output": res.get("raw", "")[:500]
                })
            row["vlm_audit_detail"] = json.dumps(res)
            row_records.append(row)
            continue

        normalized_res = normalize_multi_object_result(res, detected_garments)
        res = apply_instruction_grounding_overrides(normalized_res, caption)[0] if normalized_res else res

        original_table = res.get("attribute_table", [])
        original_keys = {_canon_key(r.get("part"), r.get("attribute")) for r in original_table}

        all_required = {_canon_key(p, a) for p, a in (garment_keys | SEMANTIC_MANDATORY_KEYS)}
        row["flag_incomplete_matrix"] = int(not all_required.issubset(original_keys))

        attr_table = ensure_mandatory_rows(original_table, garment_keys)
        res["attribute_table"] = attr_table

        attr_drift = semantic_drift = has_mismatch = False
        override_notes = []

        for r in attr_table:
            if r.get("system_generated", False):
                continue
            key = _canon_key(r.get("part"), r.get("attribute"))
            req_text = str(r.get("instruction_request", "-")).lower().strip()

            if req_text not in ["-", "none", "no change", ""] and req_text not in caption:
                r["instruction_request"] = "-"
                r["requested_change"] = False
                r["performed"] = None
                override_notes.append(f"Cleaned hallucinated request '{req_text}' for {key[0]}/{key[1]}")
            
            if key in semantic_keys:
                ref_s = str(r.get("reference_state", "")).lower()
                tgt_s = str(r.get("target_state", "")).lower()
                if ref_s != tgt_s and ref_s != "unknown" and tgt_s != "unknown" and not r.get("requested_change"):
                    r["unexpected_change"] = True

            target_s = str(r.get("target_state", "")).strip().lower()
            is_grounded_in_caption = _target_described_in_caption(target_s, caption, attribute=key[1])

            if not r.get("requested_change") and is_grounded_in_caption:
                cat_2, sub_2 = "2_modification_text_issues", "2_3_absolute_target_desc"
                res.setdefault(cat_2, {}).setdefault(sub_2, {})
                res[cat_2][sub_2]["has_flaw"] = True
                res[cat_2][sub_2]["reason"] = (
                    "Describes the desired target attributes as an absolute target description "
                    "rather than expressing them as relative modifications."
                )
                r["unexpected_change"] = False

            unexpected = bool(r.get("unexpected_change", False))
            mismatch = bool(r.get("requested_change") is True and r.get("performed") is False)
            is_semantic = key in semantic_keys

            if mismatch:
                has_mismatch = True
                cat, sub = "4_ModTxt_Trgt_attribute_compliance", "4_2_value_edit_failure"
                if not res.get(cat, {}).get(sub, {}).get("has_flaw"):
                    res.setdefault(cat, {}).setdefault(sub, {})
                    res[cat][sub]["has_flaw"] = True
                    res[cat][sub]["reason"] = f"[SYSTEM OVERRIDE] matrix: unperformed edit on {key[0]} ({key[1]})"
                    override_notes.append(f"{sub}: unperformed edit")

            if unexpected:
                if is_semantic:
                    semantic_drift = True
                    sub = SEMANTIC_ROW_TO_TAXONOMY.get(key)
                    if sub:
                        cat = "5_semantic_preservation_failure"
                        if not res.get(cat, {}).get(sub, {}).get("has_flaw"):
                            res.setdefault(cat, {}).setdefault(sub, {})
                            res[cat][sub]["has_flaw"] = True
                            res[cat][sub]["reason"] = (f"[SYSTEM OVERRIDE] matrix: "
                                f"'{r.get('reference_state', '-')}' -> '{r.get('target_state', '-')}'")
                            override_notes.append(f"{sub}: semantic drift")
                else:
                    attr_drift = True
                    cat = "5_semantic_preservation_failure"
                    attr_str = key[1].lower()
                    
                    if any(kw in attr_str for kw in ["fit", "silhouette", "length", "cut", "collar", "neckline"]):
                        sub = "5_3_structural_distortion"
                    else:
                        sub = "5_2_attribute_preservation_failure"

                    if not res.get(cat, {}).get(sub, {}).get("has_flaw"):
                        res.setdefault(cat, {}).setdefault(sub, {})
                        res[cat][sub]["has_flaw"] = True
                        res[cat][sub]["reason"] = f"[SYSTEM OVERRIDE] matrix: unexpected drift on {key[0]} ({key[1]})"
                        override_notes.append(f"{sub}: unexpected drift")
        row["attr_matrix_mismatch"] = int(has_mismatch)
        row["attr_matrix_drift"] = int(attr_drift)
        row["semantic_matrix_drift"] = int(semantic_drift)

        unverifiable_notes = []
        for r in attr_table:
            key = _canon_key(r.get("part"), r.get("attribute"))
            if key not in all_required:
                continue
            if _is_unverifiable_row(r):
                unverifiable_notes.append(f"{key[0]}/{key[1]}")
        row["flag_unverifiable"] = int(bool(unverifiable_notes))
        row["unverifiable_rows"] = ", ".join(unverifiable_notes)
        if unverifiable_notes:
            override_notes.append(f"unverifiable rows: {', '.join(unverifiable_notes)}")

        row["override_details"] = "; ".join(override_notes)
        row["flag_matrix_override"] = int(bool(override_notes))
        row["vlm_audit_detail"] = json.dumps(res)

        for section_key, sub_keys in TAXONOMY_SECTIONS.items():
            section = res.get(section_key, {})
            fired = []
            for sub_key in sub_keys:
                if bool(section.get(sub_key, {}).get("has_flaw", False)):
                    row[f"flag_{sub_key}"] = 1
                    row[f"reason_{sub_key}"] = section[sub_key].get("reason", "Flagged")
                    fired.append(sub_key)
            cat_num = section_key[0]
            row[f"cat{cat_num}_flaw"] = int(bool(fired))
            row[f"cat{cat_num}_sub"] = ",".join(fired) if fired else "none"

        conf_scores = [float(r.get("confidence", 1.0)) for r in attr_table if isinstance(r.get("confidence"), (int, float))]
        row["vlm_avg_confidence"] = sum(conf_scores) / len(conf_scores) if conf_scores else 0.0
        row["vlm_min_confidence"] = min(conf_scores) if conf_scores else 0.0
        row["flag_needs_review"] = int(
            row["vlm_min_confidence"] < review_threshold
            or row["flag_incomplete_matrix"]
            or row["flag_unverifiable"]
        )

        row_records.append(row)

    if n_parse_failed:
        print(f"  [Parse] {n_parse_failed} / {n} triplets could not be parsed.")
        if failed_parse_samples:
            print("\n  === PARSE FAILURE SAMPLES ===")
            for sample in failed_parse_samples:
                print(f"\n  Triplet {sample['triplet_id']} sample output:")
                print(f"  {sample['sample_output'][:300]}")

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

SUBCATEGORY_FLAG_RE = re.compile(r"^flag_(\d+)_\d+_")

CATEGORY_MATRIX_EXTRAS: Dict[str, List[str]] = {
    "2": ["attr_matrix_mismatch"],
    "3": ["attr_matrix_drift", "semantic_matrix_drift"],
}


def _write_triplet_jsons(subset: pd.DataFrame, out_dir: str) -> None:
    for _, r in subset.iterrows():
        detail = {
            "triplet_id": r["triplet_id"], "candidate_path": r["candidate_path"],
            "target_path": r["target_path"], "caption": r["caption"],
            "min_confidence": r.get("vlm_min_confidence"),
            "matrix_override_details": r.get("override_details", ""),
            "unverifiable_rows": r.get("unverifiable_rows", ""),
            "vlm_analysis": _parse_vlm_json(r.get("vlm_audit_detail", "{}")),
        }
        with open(os.path.join(out_dir, f"triplet_{r['triplet_id']}.json"), "w") as f:
            json.dump(detail, f, indent=2, default=str)


def _export_condition(df: pd.DataFrame, condition, out_dir: str) -> int:
    subset = df[condition]
    if len(subset) == 0:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    subset.to_csv(os.path.join(out_dir, "samples.csv"), index=False)
    _write_triplet_jsons(subset, out_dir)
    return len(subset)


def export_results(df: pd.DataFrame, output_dir: str) -> None:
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
        "total_triplets": n, "clean_triplets": correct, "flawed_triplets": flawed,
        "clean_percent": round(100 * correct / max(n, 1), 2),
        "flawed_percent": round(100 * flawed / max(n, 1), 2),
    }

    categories = sorted({SUBCATEGORY_FLAG_RE.match(c).group(1) for c in subcat_cols})
    CATEGORY_NAMES = {
        "1a": "ref_image_quality", "1b": "trgt_image_quality",
        "2": "modification_text_quality", "3": "logical_constraint",
        "4": "ModTxt_Tgt_attribute_compliance", "5": "semantic_preservation_failure"
    }

    for cat_num in categories:
        cat_cols = [c for c in subcat_cols if SUBCATEGORY_FLAG_RE.match(c).group(1) == cat_num]
        extra_cols = [c for c in CATEGORY_MATRIX_EXTRAS.get(cat_num, []) if c in df.columns]
        condition = df[cat_cols + extra_cols].any(axis=1)
        count = _export_condition(df, condition, os.path.join(output_dir, CATEGORY_NAMES[cat_num]))
        summary_rows.append({"level": "category", "name": CATEGORY_NAMES[cat_num], "count": count, "pct": round(100 * count / max(n, 1), 2)})
        summary["main_categories"][CATEGORY_NAMES[cat_num]] = count

    for col in subcat_cols:
        name = col.replace("flag_", "")
        count = _export_condition(df, df[col] == 1, os.path.join(output_dir, "Subcategories", name))
        summary_rows.append({"level": "subcategory", "name": name, "count": count, "pct": round(100 * count / max(n, 1), 2)})
        summary["subcategories"][name] = count

    for cols in CATEGORY_MATRIX_EXTRAS.values():
        for col in cols:
            if col not in df.columns:
                continue
            count = _export_condition(df, df[col] == 1, os.path.join(output_dir, "Subcategories", col))
            summary_rows.append({"level": "subcategory", "name": col, "count": count, "pct": round(100 * count / max(n, 1), 2)})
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
        summary_rows.append({"level": "meta", "name": name, "count": count, "pct": round(100 * count / max(n, 1), 2)})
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

        if len(cats) == 0: overlap["Correct"] += 1
        elif len(cats) == 1: overlap[f"Only {cats[0]}"] += 1
        elif len(cats) == 2: overlap[" + ".join(sorted(cats))] += 1
        else: overlap["Three or More"] += 1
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
        "requested_edits": requested, "performed_edits": performed,
        "failed_edits": requested - performed, "unexpected_changes": unexpected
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


def run_pipeline(args: argparse.Namespace) -> pd.DataFrame:
    print("\n" + "=" * 70 + "\n  FACap Flaw Audit Pipeline (Grounded, Robust Parsing, HF Transformers)\n" + "=" * 70)
    if args.dataset_name.lower() == "fashioniq":
        df = load_fashionIQ_triplets(args.dataset_root)
        print(f"  [Load] {len(df)} triplets loaded from {args.dataset_root}")
    else:
        df = load_facap_triplets(args.dataset_name, args.dataset_root)
        print(f"  [Load] {len(df)} triplets loaded from {args.dataset_root}")

    if args.subset_n and args.subset_n < len(df):
        df = df.sample(n=args.subset_n, random_state=args.seed).reset_index(drop=True)

    df["candidate_path"] = df["candidate_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )

    df["target_path"] = df["target_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )

    verifier = VLMVerifier(model_id=args.vlm_model, device=args.device,
                            attn_implementation=args.attn_implementation,
                            max_new_tokens=args.vlm_max_tokens,
                            min_pixels=args.min_pixels, max_pixels=args.max_pixels)

    df = run_vlm_scoring(df, args.dataset_root, verifier, batch_size=args.vlm_batch_size,
                          review_threshold=args.review_threshold,
                          enable_backfill=not args.disable_backfill)

    export_results(df, args.output_dir)
    print(f"\n  [Done] Output saved to {args.output_dir}")
    return df
def main():
    parser = argparse.ArgumentParser(
        description="Run FACap/FashionIQ Flaw Audit Pipeline with VLM verification."
    )
    
    # Dataset arguments
    parser.add_argument("--dataset_name", type=str, default="fashioniq",
                        help="Dataset name (e.g., 'fashioniq', 'facap')")
    parser.add_argument("--dataset_root", type=str, required=True,
                        help="Path to the dataset root directory")
    parser.add_argument("--output_dir", type=str, default="./audit_outputs",
                        help="Directory to save audit CSV and JSON outputs")
    
    # VLM Model arguments
    parser.add_argument("--vlm_model", type=str, default="Qwen/Qwen3-VL-8B-Instruct",
                        help="HuggingFace model ID for the VLM verifier")
    parser.add_argument("--device", type=str, default="cuda:3",
                        help="Device to load model on (e.g., 'cuda:0', 'cpu')")
    parser.add_argument("--attn_implementation", type=str, default="sdpa",
                        choices=["flash_attention_2", "sdpa", "eager"],
                        help="Attention implementation to use")
    parser.add_argument("--vlm_batch_size", type=int, default=16,
                        help="Batch size for VLM inference")
    parser.add_argument("--vlm_max_tokens", type=int, default=3072,
                        help="Maximum generation tokens for VLM response")
    parser.add_argument("--min_pixels", type=int, default=None,
                        help="Minimum pixel dimension for image processor")
    parser.add_argument("--max_pixels", type=int, default=None,
                        help="Maximum pixel dimension for image processor")
    
    # Audit pipeline options
    parser.add_argument("--review_threshold", type=float, default=0.7,
                        help="Confidence threshold below which sample flags for review")
    parser.add_argument("--disable_backfill", action="store_true",
                        help="Disable secondary backfill step for missing rows")
    parser.add_argument("--subset_n", type=int, default=None,
                        help="Subsample N triplets for fast debugging/testing")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for subsampling")

    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()