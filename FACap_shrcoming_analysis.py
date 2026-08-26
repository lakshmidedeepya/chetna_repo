"""
FACap Triplet Flaw Audit Pipeline (Grounded + Robust Parsing + Hierarchical Export)
====================================================================================
Audits FACap CIR triplets for instructional and semantic flaws.

What changed in this version, and why
--------------------------------------
1. PROMPT ENGINEERING FOR VLM BLINDSPOTS: 
   - Forces `unexpected_change: true` for unrequested Viewpoint/Pose shifts.
   - Explicitly flags "the top is...", "the outfit has..." as Absolute Target Descriptions (2.3).
   - Explicitly flags "different [attribute]" without naming the new value as Underspecified (2.4).
   - Forces No-Op (3.1) or Missing Attribute (4.1) evaluations when Ref and Target images are identical.
2. PARSING ERRORS FIXED (root cause: truncation).
3. HIERARCHICAL EXPORT (Category{N}/, Subcategories/<name>/, meta/).
4. FASHIONIQ SUPPORT FIXED.
"""

import argparse
import json
import os
import re
import warnings
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    from transformers import AutoProcessor
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[warn] transformers not found")

# ─────────────────────────────────────────────────────────────────────────────
# 1. MANDATORY KEYS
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
    ("model", "pose/action"),
    ("camera", "viewpoint/angle"),
    ("scene", "background/lighting"),
    ("scene", "object count"),
    ("scene", "inter-object relationship"),
}

SEMANTIC_ROW_TO_TAXONOMY: Dict[Tuple[str, str], str] = {
    ("model", "pose/action"): "5_5_pose_action",
    ("camera", "viewpoint/angle"): "5_6_viewpoint",
    ("scene", "background/lighting"): "5_7_global_environment",
    ("scene", "object count"): "5_8_object_count",
    ("scene", "inter-object relationship"): "5_4_inter_object_relationship",
}

ALL_MANDATORY_KEYS = {(p.lower(), a.lower()) for p, a in
                      (ATTRIBUTE_MANDATORY_KEYS | SEMANTIC_MANDATORY_KEYS)}
TAXONOMY_SECTIONS = {
    "1_a_ref_image_quality": ["1_a_1_noisy", "1_a_2_heavy_occlusion", "1_a_3_non_fashion"],
    "1_b_trgt_image_quality": ["1_b_1_noisy", "1_b_2_heavy_occlusion", "1_b_3_non_fashion"],
    "2_modification_text_issues": ["2_1_contradictory_noisy", "2_2_subjective_hedge",
                                     "2_3_absolute_target_desc", "2_4_underspecified"],
    "3_logical_constraint": ["3_1_noop", "3_2_logical_infeasibility", "3_3_spatial_ambiguity",
                                  "3_4_referential_ambiguity", "3_5_Modtext_Reference_grounding_Failure"],
    "4_ModTxt_Trgt_attribute_compliance": ["4_1_missing_attribute", "4_2_value_edit_failure","4_3_Global_Level_Edit_Incompleteness"],
    "5_semantic_preservation_failure": ["5_1_identity_violation", "5_2_attribute_preservation_failure",
                                         "5_3_structural_distortion", "5_4_inter_object_relationship",
                                         "5_5_pose_action", "5_6_viewpoint",
                                         "5_7_global_environment", "5_8_object_count"],
}

# The prompt has been heavily updated with strict directives for identical images, descriptive text, and viewpoint changes.
UNIFIED_AUDIT_PROMPT = """You are an expert fashion auditor evaluating Composed Image Retrieval (CIR) triplets.
You are given:
1. A REFERENCE image (the source garment / scene).
2. A TARGET image (the retrieved/modified garment / scene).
3. A MODIFICATION INSTRUCTION.

Task 1: Comprehensive Triplet Flaw Taxonomy
Evaluate the triplet against the following 5 main error categories and their specific subcategories.

Category 1: Image Quality
- 1a.1_noisy / 1b.1_noisy: Blurry, low res, corrupted.
- 1a.2_heavy_occlusion / 1b.2_heavy_occlusion: Garment is mostly hidden.
-1a.3_wrong category / 1b.3_wrong category: Image is unrelated domain.

Category 2: Modification Text Issues (M)
- 2.1_contradictory_noisy: Text contradicts itself.
- 2.2_subjective_hedge: Uses subjective terms (e.g., "Make it cooler", "nicer").
- 2.3_absolute_target_desc: CRITICAL FLAG. The text reads like a standalone caption describing the target image (e.g., "the top is simpler with a white base...", "the outfit has...", "it features...") instead of a relative edit command (e.g., "change the base to white"). 
- 2.4_underspecified:Vague/open-ended, applies to multiple valid targets without constraints that do NOT specify the exact new target value (e.g., "has a different neckline" without stating WHICH neckline, or "change the pattern" or "without black").

Category 4: Modification Text Attribute Compliance (M<->T)
- 4.1_missing_attribute: Requested edit was ignored / attribute missing in target. (If Ref and Target images are IDENTICAL, and the text asked for a change, flag this).
- 4.2_value_edit_failure: Edit performed but with a reversed/wrong value.
- 4.3_Global_Level_Edit_Incompleteness: Higher-level edits only partially executed (e.g. changing viewpoint, adding background, changing style leaving other requested edits unchanged).

Category 5: Semantic Preservation Failure (R<->M<->T)
- 5.1_identity_violation, 5.2_attribute_preservation_failure, 5.3_structural_distortion, 5.4_inter_object_relationship, 5.5_pose_action, 5.6_viewpoint, 5.7_global_environment, 5.8_object_count

IMPORTANT DIRECTIVES FOR SECTION C (SEMANTIC DRIFT):Complete Section C of the matrix (Task 2) BEFORE answering 5.4-5.8.
1. Viewpoint & Pose are strictly preserved! If the camera angle, framing (e.g., close-up vs full-body), or model pose changes between Reference and Target, and the instruction did NOT ask for that change, you MUST set `unexpected_change: true` for that row in Section C. 
2. Base 5.4-5.8 on Section C directly -- if a Section C row has unexpected_change=true, the matching 5.x subcategory MUST have has_flaw=true.
Keep every state
description in Section C to 12 words or fewer.
Also, semantic drift should be checked against the modification text. It should only be flagged if the modification text is empty and drift is present, or if the modification text changes but does not completely describe the drift. 

Category 3: Logical Constraint (R<->M)
- 3.1_noop: Text requests a change the reference ALREADY HAS. (If Ref and Target images are IDENTICAL, check if the text is asking for what already exists).
- 3.2_logical_infeasibility: Physically impossible edit (e.g., "Add sleeves" to a pant).
- 3.3_spatial_ambiguity: Missing positional grounding (e.g., "move the logo side").
- 3.4_referential_ambiguity: Multiple valid targets in the reference (e.g., "make it yellow" when there are 3 items).
- 3.5_text_Reference_grounding_Failure: Instructs to change an attribute not present in reference.

Task 2: Hybrid Boolean Attribute Matrix
Output THREE sections of rows in attribute_table:

SECTION A: Mandatory Garment Attributes (exactly 10 rows, keep states to 1-4 words)
1. overall/color  2. overall/pattern  3. sleeve/design/length  4. neckline/cut/collar
5. overall/fit/silhouette  6. closure/type(e.g., button, zip)  7. overall/fabric/material
8. overall/garment length  9. overall/pocket  10. overall/logo/graphic

SECTION B: Optional Localized Attributes -- AT MOST 3 rows, only if clearly present or changed.
Do NOT use view-dependent parts (e.g. "front view").

SECTION C: Mandatory Semantic Preservation Rows (exactly 5 rows, REQUIRED, <=12 words per state)
1. model/pose/action -- body orientation (specify left vs right), pose, limb position.
2. camera/viewpoint/angle -- camera viewpoint,viewing angle, framing (e.g., close-up vs full-body).
3. scene/background/lighting -- background, , scene context,illumination.
4. scene/object count -- count of distinct objects present in the scene.
5. scene/inter-object relationship -- relative spatial arrangement between scene objects.

For EACH row: requested_change (bool), performed (bool|null, MUST be null if requested_change is false), unexpected_change (bool), confidence (float 0-1).
The attribute_table MUST contain:

10 mandatory garment rows
+
0–3 optional rows
+
5 mandatory semantic rows.

Never omit a mandatory row.

If unknown, output "unknown".

Do NOT skip the row.

Output STRICTLY this JSON shape, no markdown, no commentary, no trailing commas:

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
    {{"part": "overall", "attribute": "color", "reference_state": "black", "instruction_request": "<observed color in instruction>", "target_state": "observed color in target image", "requested_change": true, "performed": true, "unexpected_change": false, "confidence": 0.95}},
    {{"part": "camera", "attribute": "viewpoint/angle", "reference_state": "close-up", "instruction_request": "-", "target_state": "full-body", "requested_change": false, "performed": null, "unexpected_change": true, "confidence": 0.9}}
  ]
}}
MODIFICATION INSTRUCTION: "{caption}"
"""


# ─────────────────────────────────────────────────────────────────────────────
# ROBUST JSON PARSING — direct parse -> trim-to-last-brace -> auto-repair
# ─────────────────────────────────────────────────────────────────────────────

def _repair_truncated_json(candidate: str) -> str:
    s = candidate.rstrip()
    s = re.sub(r",\s*$", "", s)

    stack: List[str] = []
    in_string = False
    escaped = False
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
        s = re.sub(r",\s*$", "", s)

    for opener in reversed(stack):
        s += "}" if opener == "{" else "]"
    return s


def _parse_vlm_json(raw: str) -> Optional[dict]:
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start = raw.find("{")
    if start == -1:
        return None
    candidate = raw[start:]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    end = candidate.rfind("}")
    if end != -1:
        try:
            return json.loads(candidate[:end + 1])
        except json.JSONDecodeError:
            pass

    try:
        return json.loads(_repair_truncated_json(candidate))
    except json.JSONDecodeError:
        return None


def _configure_vllm_env(tensor_parallel_size: int) -> None:
    env_defaults = {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "NCCL_P2P_DISABLE": "1",
        "NCCL_IB_DISABLE": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "VLLM_FLASH_ATTN_VERSION": "2",
    }
    if tensor_parallel_size > 1:
        env_defaults.update({"NCCL_TIMEOUT": "1800", "NCCL_BLOCKING_WAIT": "1",
                              "CUDA_LAUNCH_BLOCKING": "1"})
    for k, v in env_defaults.items():
        if k not in os.environ:
            os.environ[k] = v


class VLMVerifier:
    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
                 tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = 8192, max_tokens: int = 3072):
        self.tensor_parallel_size = tensor_parallel_size
        self.model_id = model_id
        _configure_vllm_env(tensor_parallel_size)
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError("vllm is required.")

        self.llm = LLM(
            model=model_id, trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len, dtype="bfloat16",
            limit_mm_per_prompt={"image": 2}, seed=42,
        )
        self.processor = AutoProcessor.from_pretrained(
            model_id, do_resize=False, trust_remote_code=True)
        self.sampling_params = SamplingParams(
            temperature=0.1, max_tokens=max_tokens, top_p=0.95, repetition_penalty=1.1)

    def _run(self, batch_inputs: List[dict]) -> List[str]:
        outputs = self.llm.generate(batch_inputs, self.sampling_params, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outputs]

    def _format_input_for_generate(self, messages: list) -> dict:
        from qwen_vl_utils import process_vision_info
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages, image_patch_size=14)
        mm_data = {"image": image_inputs} if image_inputs else {}
        return {"prompt": text, "multi_modal_data": mm_data}

    def run_unified_audit(self, captions: List[str], cand_paths: List[str],
                           target_paths: List[str]) -> List[dict]:
        batch_inputs, valid_indices = [], []
        for i, (cap, cand_p, tgt_p) in enumerate(zip(captions, cand_paths, target_paths)):
            if not cand_p or not tgt_p or not os.path.isfile(cand_p) or not os.path.isfile(tgt_p):
                continue
            prompt = UNIFIED_AUDIT_PROMPT.format(caption=cap)
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "REFERENCE IMAGE:"},
                    {"type": "image", "image": cand_p},
                    {"type": "text", "text": "TARGET IMAGE:"},
                    {"type": "image", "image": tgt_p},
                    {"type": "text", "text": prompt},
                ],
            }]
            try:
                batch_inputs.append(self._format_input_for_generate(messages))
                valid_indices.append(i)
            except Exception:
                pass

        results = [{"error": "image_not_found"}] * len(captions)
        if not batch_inputs:
            return results

        try:
            raw_outputs = self._run(batch_inputs)
            for idx, raw in zip(valid_indices, raw_outputs):
                parsed = _parse_vlm_json(raw)
                results[idx] = parsed if parsed else {"error": "json_parse_failed", "raw": raw[-300:]}
        except Exception as e:
            for idx in valid_indices:
                results[idx] = {"error": f"inference_failed: {str(e)[:100]}"}
        return results


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADER & UTILS
# ─────────────────────────────────────────────────────────────────────────────

def resolve_image_path(dataset_root: str, rel_path: str) -> str:
    """Safely resolves image paths checking common directory structures."""
    if not isinstance(rel_path, str): return ""
    
    # Handle direct/local fashionIQ styles + safety checks for PNG/JPG mismatch
    candidates = [
        os.path.join(dataset_root, rel_path),
        os.path.join(dataset_root, rel_path.replace(".jpg", ".png")),
        os.path.join(dataset_root, rel_path.replace(".png", ".jpg"))
    ]

    if rel_path.startswith("f200k_images"):
        candidates.extend([
            os.path.join(dataset_root, os.path.basename(rel_path))
        ])
    elif rel_path.startswith("dfmm_images"):
        filename = os.path.basename(rel_path)
        candidates.extend([
            os.path.join(dataset_root, "dfmm_images", "images", filename)
        ])
        
    for p in candidates:
        if os.path.isfile(p):
            return p
            
    return rel_path # fallback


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
# 3. VLM SCORING + GROUNDED IN-PLACE OVERRIDE
# ─────────────────────────────────────────────────────────────────────────────
def ensure_mandatory_rows(attr_table):
    existing = {
        (
            str(r.get("part", "")).lower(),
            str(r.get("attribute", "")).lower()
        )
        for r in attr_table
    }

    def make_placeholder(part, attr):
        return {
            "part": part,
            "attribute": attr,
            "reference_state": "unknown",
            "instruction_request": "-",
            "target_state": "unknown",
            "requested_change": False,
            "performed": None,
            "unexpected_change": False,
            "confidence": 0.0,
            "system_generated": True
        }

    for row in attr_table:
        row.setdefault("system_generated", False)

    for part, attr in ATTRIBUTE_MANDATORY_KEYS:
        if (part.lower(), attr.lower()) not in existing:
            attr_table.append(make_placeholder(part, attr))

    for part, attr in SEMANTIC_MANDATORY_KEYS:
        if (part.lower(), attr.lower()) not in existing:
            attr_table.append(make_placeholder(part, attr))

    return attr_table

def run_vlm_scoring(df: pd.DataFrame, dataset_root: str, verifier: VLMVerifier,
                     batch_size: int = 16, review_threshold: float = 0.7) -> pd.DataFrame:
    n = len(df)
    vlm_results: List[dict] = [{}] * n

    for start in tqdm(range(0, n, batch_size), desc="[VLM Unified Audit]"):
        batch_idx = list(range(start, min(start + batch_size, n)))
        batch = df.iloc[batch_idx]
        captions = batch["caption"].tolist()
        cand_paths = batch["candidate_path"].tolist()
        target_paths = batch["target_path"].tolist()
        results = verifier.run_unified_audit(captions, cand_paths, target_paths)
        for i, res in zip(batch_idx, results):
            vlm_results[i] = res

    all_flag_cols = [f"flag_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    all_reason_cols = [f"reason_{sub}" for subs in TAXONOMY_SECTIONS.values() for sub in subs]
    semantic_keys = {(p.lower(), a.lower()) for p, a in SEMANTIC_MANDATORY_KEYS}
    row_records: List[Dict] = []
    n_parse_failed = 0

    for i, res in enumerate(vlm_results):
        row: Dict = {c: 0 for c in all_flag_cols}
        row.update({c: "" for c in all_reason_cols})
        row.update({
            "cat1_a_flaw": 0, "cat1_a_sub": "error", "cat1_b_flaw": 0, "cat1_b_sub": "error","cat2_flaw": 0, "cat2_sub": "error",
            "cat3_flaw": 0, "cat3_sub": "error", "cat4_flaw": 0, "cat4_sub": "error",
            "cat5_flaw": 0, "cat5_sub": "error",
            "flag_incomplete_matrix": 0, "attr_matrix_mismatch": 0, "attr_matrix_drift": 0,
            "semantic_matrix_drift": 0, "flag_matrix_override": 0, "override_details": "",
            "vlm_avg_confidence": 0.0, "vlm_min_confidence": 0.0, "flag_needs_review": 1,
        })

        is_error = res is None or "error" in res
        if is_error:
            n_parse_failed += 1
            row["vlm_audit_detail"] = json.dumps(res)
            row_records.append(row)
            continue

        original_table = res.get("attribute_table", [])

        original_keys = {
            (str(r.get("part")).lower(),
            str(r.get("attribute")).lower())
            for r in original_table
        }

        row["flag_incomplete_matrix"] = int(
            not ALL_MANDATORY_KEYS.issubset(original_keys)
        )

        attr_table = ensure_mandatory_rows(original_table)
        res["attribute_table"] = attr_table

        attr_drift = semantic_drift = has_mismatch = False
        override_notes = []

        for r in attr_table:
            if r.get("system_generated", False):
                continue
            key = (str(r.get("part")).lower(), str(r.get("attribute")).lower())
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
                    cat, sub = "5_semantic_preservation_failure", "5_2_attribute_preservation_failure"
                    if not res.get(cat, {}).get(sub, {}).get("has_flaw"):
                        res.setdefault(cat, {}).setdefault(sub, {})
                        res[cat][sub]["has_flaw"] = True
                        res[cat][sub]["reason"] = f"[SYSTEM OVERRIDE] matrix: unexpected drift on {key[0]} ({key[1]})"
                        override_notes.append(f"{sub}: attribute drift")

        row["attr_matrix_mismatch"] = int(has_mismatch)
        row["attr_matrix_drift"] = int(attr_drift)
        row["semantic_matrix_drift"] = int(semantic_drift)
        row["override_details"] = "; ".join(override_notes)
        row["flag_matrix_override"] = int(bool(override_notes))
        row["vlm_audit_detail"] = json.dumps(res)

        for section_key, sub_keys in TAXONOMY_SECTIONS.items():
            section = res.get(section_key, {})
            fired = []
            for sub_key in sub_keys:
                data = section.get(sub_key, {})
                if bool(data.get("has_flaw", False)):
                    row[f"flag_{sub_key}"] = 1
                    row[f"reason_{sub_key}"] = data.get("reason", "No reason provided")
                    fired.append(sub_key)
            cat_num = section_key[0]
            row[f"cat{cat_num}_flaw"] = int(bool(fired))
            row[f"cat{cat_num}_sub"] = ",".join(fired) if fired else "none"

        conf_scores = [float(r.get("confidence", 1.0)) for r in attr_table
                       if isinstance(r.get("confidence"), (int, float))]
        avg_conf = sum(conf_scores) / len(conf_scores) if conf_scores else 0.0
        min_conf = min(conf_scores) if conf_scores else 0.0
        row["vlm_avg_confidence"] = avg_conf
        row["vlm_min_confidence"] = min_conf
        row["flag_needs_review"] = int(min_conf < review_threshold or row["flag_incomplete_matrix"])

        row_records.append(row)

    if n_parse_failed:
        print(f"  [Parse] {n_parse_failed} / {n} triplets could not be parsed.")

    result_df = pd.DataFrame(row_records)
    df = pd.concat([df.reset_index(drop=True), result_df], axis=1)

    df["any_flaw"] = (
        df["cat1_a_flaw"] |df["cat1_b_flaw"] | df["cat2_flaw"] | df["cat3_flaw"] | df["cat4_flaw"] | df["cat5_flaw"]
        | df["attr_matrix_mismatch"] | df["attr_matrix_drift"] | df["semantic_matrix_drift"]
    ).astype(int)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPORT — hierarchical, auto-discovered from flag_ columns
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


from collections import Counter
import json
import os
import pandas as pd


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
            if col not in df.columns: continue
            count = _export_condition(df, df[col] == 1, os.path.join(output_dir, "Subcategories", col))
            summary_rows.append({"level": "subcategory", "name": col, "count": count, "pct": round(100 * count / max(n, 1), 2)})
            summary["subcategories"][col] = count

    meta_conditions = [
        ("MatrixOverride", df["flag_matrix_override"] == 1),
        ("IncompleteMatrix", df["flag_incomplete_matrix"] == 1),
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
        if not parsed: continue
        for attr in parsed.get("attribute_table", []):
            if attr.get("requested_change"):
                requested += 1
                if attr.get("performed"): performed += 1
            if attr.get("unexpected_change"): unexpected += 1
    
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

# ─────────────────────────────────────────────────────────────────────────────
# 5. RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace) -> pd.DataFrame:
    print("\n" + "=" * 70 + "\n  FACap Flaw Audit Pipeline (Grounded, Robust Parsing)\n" + "=" * 70)
    if(args.dataset_name.lower() == "fashioniq"):
        df = load_fashionIQ_triplets(args.dataset_root)
        print(f"  [Load] {len(df)} triplets loaded from {args.dataset_root}")
    else:
        df = load_facap_triplets(args.dataset_name,args.dataset_root)
        print(f"  [Load] {len(df)} triplets loaded from {args.dataset_root}")
    if args.subset_n and args.subset_n < len(df):
        df = df.sample(n=args.subset_n, random_state=args.seed).reset_index(drop=True)

    df["candidate_path"] = df["candidate_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )

    df["target_path"] = df["target_path"].apply(
        lambda p: resolve_image_path(args.dataset_root, p)
    )
    verifier = VLMVerifier(model_id=args.vlm_model, tensor_parallel_size=args.tensor_parallel_size,
                            gpu_memory_utilization=args.gpu_memory_util,
                            max_model_len=args.vlm_max_model_len, max_tokens=args.vlm_max_tokens)
    df = run_vlm_scoring(df, args.dataset_root, verifier, batch_size=args.vlm_batch_size,
                          review_threshold=args.review_threshold)

    export_results(df, args.output_dir)
    print(f"\n  [Done] Output saved to {args.output_dir}")
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", required=True)
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--subset_n", type=int, default=5000)
    p.add_argument("--output_dir", default="./flaw_audit_outputs_v2")
    p.add_argument("--vlm_model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--tensor_parallel_size", type=int, default=2)
    p.add_argument("--gpu_memory_util", type=float, default=0.90)
    p.add_argument("--vlm_max_model_len", type=int, default=8192)
    p.add_argument("--vlm_max_tokens", type=int, default=3072)
    p.add_argument("--vlm_batch_size", type=int, default=16)
    p.add_argument("--review_threshold", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpus = "3" if args.tensor_parallel_size == 1 else \
               "1,3" if args.tensor_parallel_size == 2 else \
               ",".join(str(i) for i in range(args.tensor_parallel_size))
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
        print(f"[Setup] CUDA_VISIBLE_DEVICES set to: {gpus}")
    return args


if __name__ == "__main__":
    run_pipeline(parse_args())