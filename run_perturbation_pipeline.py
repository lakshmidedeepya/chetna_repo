"""
run_perturbation_pipeline.py
==============================
Generates a synthetic test set following the strict pipeline flow:
Clean Triplets -> Rule-Based Engine -> Qwen3-VL Reasoning -> Flux2KleinEditor -> Automatic Taxonomy Validation.
"""

import os

# IMPORTANT: set CUDA visibility BEFORE importing model_managers/torch/vLLM.
# Respect CUDA_VISIBLE_DEVICES supplied from the shell; otherwise default to GPU 1.
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("PERTURBATION_GPU", "2")

import json, random, pandas as pd
from perturbation_taxonomy import CATEGORY_BY_LEAF, Stage
from model_managers import TextRewriterVLM, Flux2KleinEditor, parse_gpu_ids
from perturbation_engine import DatasetPools, PerturbationJob, PerturbationResult, STAGE0_DISPATCH, load_rgb
from perturbation_stage1_text import STAGE1_DISPATCH, PRECHECK_DISPATCH
from perturbation_stage3_generative import STAGE3_DISPATCH
from pathlib import Path

def resolve_image_path(dataset_root: str, rel_path: str) -> str:
    """Safely resolves image paths checking common directory structures."""
    if not isinstance(rel_path, str): return ""
    candidates = []

    if rel_path.startswith("f200k_images"):
        candidates.extend([
            os.path.join(dataset_root, rel_path),
            os.path.join(dataset_root, os.path.basename(rel_path))
            ])
    elif rel_path.startswith("dfmm_images"):
        filename = os.path.basename(rel_path)

        candidates.extend([
            os.path.join(dataset_root, rel_path),
            os.path.join(dataset_root, "dfmm_images", "images", filename),
            os.path.join(dataset_root, "dfmm_images", filename),
        ])
    for p in candidates:
        if os.path.isfile(p):
            return p
    return rel_path # fallback

def load_facap_triplets(dataset_name: str, dataset_root: str) -> pd.DataFrame:
    """Parses FACap JSON triplet files from the cir_triplets directory."""
    records, global_id = [], 0
    triplet_dir = os.path.join(dataset_root, "cir_triplets") 
    
    if not os.path.exists(triplet_dir):
        raise FileNotFoundError(f"Could not find triplet directory: {triplet_dir}")
        
    json_files = [os.path.join(triplet_dir, f) for f in sorted(os.listdir(triplet_dir)) if f.endswith(".json")]
    
    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        items = json.loads(raw) if raw.startswith("[") else [
            json.loads(line) for line in raw.splitlines() if line.strip()]
            
        for item in items:
            cand, tgt = item.get("candidate", "").strip(), item.get("target", "").strip()
            caps = item.get("captions", [""])
            c_parts, t_parts = cand.split("/") if cand else [], tgt.split("/") if tgt else []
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

def get_job_generator(clean_df, leaf, rng, max_passes: int = 5):
    """
    Yields a shuffled stream of PerturbationJob objects for a specific leaf.

    The docstring used to promise an "infinite" stream that "ensures we
    don't run out of samples if jobs fail pre-checks", but the body only
    ever did ONE shuffled pass over clean_df. That's fine for leaves that
    accept almost everything, but 5_4_inter_object_relationship's Stage-1
    pre-check (precheck_5_4_inter_object_relationship) rejects any triplet
    whose reference image doesn't visibly contain a movable secondary
    object -- so with only ~115 clean triplets, a single pass can exhaust
    the whole pool after just a handful of passes ("Warning: Exhausted pool
    for 5_4_inter_object_relationship ... at 4/40 samples" in the logs).
    Reshuffling and re-offering the pool up to `max_passes` times gives
    pre-check-heavy leaves a real shot at n_per_category. If a leaf still
    can't be satisfied after max_passes, StopIteration still fires and the
    caller's existing "Exhausted pool" warning still triggers -- this bounds
    it instead of looping forever on a leaf with a near-zero pass rate.
    """
    for _ in range(max_passes):
        shuffled = clean_df.sample(frac=1, random_state=rng.randint(0, 99999)).reset_index(drop=True)
        for _, row in shuffled.iterrows():
            job = PerturbationJob(
                triplet_id=row["triplet_id"],
                leaf=leaf,
                candidate_path=row["candidate_path"],
                target_path=row["target_path"],
                caption=row.get("caption", ""),
                cand_main=row.get("cand_main", "")
            )
            job.metadata = {}  # Stage-1 pre-checks (e.g. 5_4) attach findings here
            yield job

def run_validation(results: list, gpu_ids: list) -> list:
    print("\n=== Stage 3: Automatic Taxonomy Validation ===")
    valid_results = []
    with TextRewriterVLM(gpu_ids) as vlm:
        for r in results:
            if not r.ok: continue
            prompt = (f"Analyze this image pair and instruction: '{r.new_caption}'. "
                      f"Does this triplet explicitly exhibit the flaw category '{r.expected_leaf}'? "
                      f"Answer strictly 'yes' or 'no'.")
            if not (r.new_candidate_path and r.new_target_path and
                    os.path.isfile(r.new_candidate_path) and os.path.isfile(r.new_target_path)):
                print(f"[Validation] Skipping triplet {r.job.triplet_id}: generated image path missing.")
                continue
            try:
                ans = vlm.rewrite(
                    prompt,
                    images=[load_rgb(r.new_candidate_path), load_rgb(r.new_target_path)],
                    max_new_tokens=5,
                )
            except Exception as e:
                print(f"[Validation] Skipping triplet {r.job.triplet_id}: {e}")
                continue
            if "yes" not in ans.lower():
                continue

            # A generic "yes it exhibits the flaw" pass doesn't catch FLUX
            # having duplicated an object instead of repositioning it (5_4)
            # or landed on the wrong resulting count (5_8's remove path) --
            # both were observed failures. Stage 3 doesn't have the VLM
            # loaded to check this itself, but it's available again here,
            # so do a direct count check for the specific tracked object on
            # categories where an exact expected count was set.
            metadata = getattr(r.job, "metadata", None) or {}
            expected_count = metadata.get("expected_object_count")
            obj = metadata.get("relationship_object")
            if expected_count is not None and obj:
                try:
                    count_ans = vlm.rewrite(
                        f"Look only at this image. How many {obj}(s) are visible? "
                        f"Answer with just a single number.",
                        images=[load_rgb(r.new_target_path)], max_new_tokens=5,
                    )
                    digits = "".join(ch for ch in count_ans if ch.isdigit())
                    seen_count = int(digits) if digits else None
                except Exception:
                    seen_count = None
                if seen_count is not None and seen_count != expected_count:
                    print(f"[Validation] Rejecting triplet {r.job.triplet_id} ({r.expected_leaf}): "
                          f"expected {expected_count} {obj}(s), VLM counted {seen_count}.")
                    continue

            valid_results.append(r)
    print(f"Validation retained {len(valid_results)} / {len([r for r in results if r.ok])} samples.")
    return valid_results

def save_stage_audit(results, stage_name, output_dir):
    """Helper to save clean audit logs after each perturbation stage."""
    rows = []
    for r in results:
        rows.append({
            "triplet_id": r.job.triplet_id,
            "taxonomy": r.expected_leaf,
            "original_candidate": r.job.candidate_path,
            "original_target": r.job.target_path,
            "original_instruction": r.job.caption,
            "new_candidate": r.new_candidate_path,
            "new_target": r.new_target_path,
            "new_instruction": r.new_caption,
            "candidate_changed": r.job.candidate_path != r.new_candidate_path,
            "target_changed": r.job.target_path != r.new_target_path,
            "instruction_changed": r.job.caption != r.new_caption,
            "success": r.ok
        })

    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, f"{stage_name}_audit.csv"),
        index=False
    )

def main(dataset_name="facap", dataset_root="/archive/lakshmi.anaparthi/Datasets/facap", clean_csv="../facap_outputs/Correct/samples.csv", output_dir="./perturbation_outputs", gpu_ids_str=None, n_per_category=40):

    # CUDA_VISIBLE_DEVICES must not be changed after torch/vLLM has been imported.
    # If the caller explicitly supplies gpu_ids_str, use it; otherwise keep the
    # visibility established at process startup. With one visible physical GPU,
    # CUDA renumbers it as logical cuda:0, hence gpu_ids=[0].
    if gpu_ids_str is not None:
        requested = str(gpu_ids_str)
        if requested != os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError(
                f"GPU mismatch: CUDA_VISIBLE_DEVICES was already set to "
                f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r} before imports, "
                f"but main() requested {requested!r}. Start a new process with "
                f"CUDA_VISIBLE_DEVICES={requested}."
            )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [x.strip() for x in visible.split(",") if x.strip()]
    if len(visible_ids) != 1:
        raise RuntimeError(
            f"This pipeline is configured for one GPU, but "
            f"CUDA_VISIBLE_DEVICES={visible!r}. Use exactly one GPU, e.g. "
            f"CUDA_VISIBLE_DEVICES=1 python run_perturbation_pipeline.py"
        )

    gpu_ids = [0]
    os.makedirs(output_dir, exist_ok=True)
    print(f"CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    
    # 1. Load the dataset
    print(f"Loading {dataset_name} dataset from {dataset_root}...")
    if dataset_name.lower() == "fashioniq":
        #raw_df = load_fashionIQ_triplets(dataset_root) -- Ensure you implement load_fashionIQ_triplets if you intend to use it-- 
        raw_df = pd.DataFrame() 
    else:
        raw_df = load_facap_triplets(dataset_name, dataset_root)
        
    # 2. Filter to clean triplets if a CSV was provided
    if clean_csv and os.path.exists(clean_csv):
        clean_df_filter = pd.read_csv(clean_csv)
        if "any_flaw" in clean_df_filter.columns:
            clean_ids = set(clean_df_filter.loc[clean_df_filter["any_flaw"] == 0, "triplet_id"])
            raw_df = raw_df[raw_df["triplet_id"].isin(clean_ids)].reset_index(drop=True)
            print(f"Filtered down to {len(raw_df)} verified clean triplets.")
            
    # 3. Resolve the absolute paths so downstream CV2/PIL loaders don't crash
    raw_df["candidate_path"] = raw_df["candidate_path"].apply(lambda p: resolve_image_path(dataset_root, p))
    raw_df["target_path"] = raw_df["target_path"].apply(lambda p: resolve_image_path(dataset_root, p))

    # Remove broken/missing FACap image pairs BEFORE creating job generators.
    # os.path.isfile() only checks the path exists -- it says nothing about
    # whether the bytes are a decodable image. A present-but-corrupted/
    # truncated file still passed that check and only failed later, inside
    # the VLM pre-check ("cannot identify image file .../89901738_1.jpeg"),
    # burning one of a scarce leaf's (e.g. 5_4_inter_object_relationship)
    # limited draws for nothing. Actually opening the file here catches that
    # case up front, same as every downstream stage will need to anyway.
    def _is_readable_image(path: str) -> bool:
        if not isinstance(path, str) or not os.path.isfile(path):
            return False
        try:
            load_rgb(path)
            return True
        except Exception:
            return False

    before = len(raw_df)
    valid_mask = raw_df["candidate_path"].map(_is_readable_image) & raw_df["target_path"].map(_is_readable_image)
    bad_df = raw_df.loc[~valid_mask, ["triplet_id", "candidate_path", "target_path"]].copy()
    raw_df = raw_df.loc[valid_mask].reset_index(drop=True)

    if len(bad_df):
        print(f"Removed {len(bad_df)} triplets with missing candidate/target images "
              f"({before} -> {len(raw_df)} valid triplets).")
        bad_df.to_csv(os.path.join(output_dir, "missing_source_images.csv"), index=False)
        print(f"Missing-image list saved to: {os.path.join(output_dir, 'missing_source_images.csv')}")

    if raw_df.empty:
        raise RuntimeError("No valid FACap triplets remain after image-path validation.")

    pools = DatasetPools(raw_df, output_dir)

    # Populate the non-fashion image pool from EDIR
    edir_root = Path("/scratch/lakshmi.anaparthi/EDIR/EDIR/imgs_mc/imgs_mc")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pools.non_fashion_pool = [
        str(f) for f in edir_root.rglob("*") if f.is_file() and f.suffix.lower() in exts
    ]
    print(f"Loaded {len(pools.non_fashion_pool)} non-fashion images from EDIR.")
    print("category by leaf mapping:", json.dumps({k: v.stage.name for k, v in CATEGORY_BY_LEAF.items()}, indent=2))
    
    # Create iterators for each taxonomy leaf to allow dynamic oversampling
    job_gens = {leaf: get_job_generator(raw_df, leaf, pools.rng) for leaf in CATEGORY_BY_LEAF.keys()}
        
    all_results = []
    skipped_jobs = []

    # ─── Stage 0: Rule-Based ────────────────────────────────────────────────
    rule_based_leaves = [l for l in CATEGORY_BY_LEAF if CATEGORY_BY_LEAF[l].stage == Stage.RULE_BASED]
    print(f"\n=== Stage 0: Rule-Based ({len(rule_based_leaves)} categories, target {n_per_category} per leaf) ===")
    stage0_results = []
    
    for leaf in rule_based_leaves:
        count = 0
        while count < n_per_category:
            try:
                j = next(job_gens[leaf])
                if leaf in STAGE0_DISPATCH: 
                    try:
                        res = STAGE0_DISPATCH[leaf](j, pools)
                        if res.ok:
                            stage0_results.append(res)
                            count += 1
                        else:
                            skipped_jobs.append({"stage": "Stage 0", "triplet_id": j.triplet_id, "category": j.leaf, "error": getattr(res, 'notes', 'Unknown Rule Error'), "candidate_path": j.candidate_path, "target_path": j.target_path})
                    except Exception as e:
                        skipped_jobs.append({"stage": "Stage 0", "triplet_id": j.triplet_id, "category": j.leaf, "error": str(e), "candidate_path": j.candidate_path, "target_path": j.target_path})
                else:
                    break # Not implemented
            except StopIteration:
                print(f"Warning: Exhausted pool for {leaf} at {count}/{n_per_category} samples.")
                break
            
    save_stage_audit(stage0_results, "stage0_rulebased", output_dir)
    all_results.extend(stage0_results)

    # ─── Stage 1: Text VLM & Pre-Checks ──────────────────────────────────────
    text_vlm_leaves = [l for l in CATEGORY_BY_LEAF if CATEGORY_BY_LEAF[l].stage == Stage.TEXT_VLM]
    generative_leaves = [l for l in CATEGORY_BY_LEAF if CATEGORY_BY_LEAF[l].stage == Stage.GENERATIVE]
    print(f"\n=== Stage 1: Text VLM & Generative Pre-Checks ===")
    
    stage1_results = []
    valid_generative_jobs = []

    with TextRewriterVLM(gpu_ids) as vlm:
        print(f"Processing Text VLM Categories ({len(text_vlm_leaves)} categories)...")
        for leaf in text_vlm_leaves:
            count = 0
            while count < n_per_category:
                try:
                    j = next(job_gens[leaf])
                    if leaf in STAGE1_DISPATCH: 
                        try:
                            res = STAGE1_DISPATCH[leaf](j, pools, vlm)
                            if res.ok:
                                stage1_results.append(res)
                                count += 1
                            else:
                                skipped_jobs.append({"stage": "Stage 1", "triplet_id": j.triplet_id, "category": j.leaf, "error": getattr(res, 'notes', 'Unknown Rewrite Error'), "candidate_path": j.candidate_path, "target_path": j.target_path})
                        except Exception as e:
                            skipped_jobs.append({"stage": "Stage 1", "triplet_id": j.triplet_id, "category": j.leaf, "error": str(e), "candidate_path": j.candidate_path, "target_path": j.target_path})
                    else:
                        break
                except StopIteration:
                    print(f"Warning: Exhausted pool for {leaf} at {count}/{n_per_category} samples.")
                    break

        print(f"Running VLM Pre-Checks for Generative Constraints ({len(generative_leaves)} categories)...")
        for leaf in generative_leaves:
            count = 0
            while count < n_per_category:
                try:
                    j = next(job_gens[leaf])
                    if leaf in PRECHECK_DISPATCH:
                        try:
                            passes = PRECHECK_DISPATCH[leaf](j, vlm)
                            if passes:
                                valid_generative_jobs.append(j)
                                count += 1
                            else:
                                skipped_jobs.append({"stage": "Pre-Check", "triplet_id": j.triplet_id, "category": j.leaf, "error": "Pre-check condition not met", "candidate_path": j.candidate_path, "target_path": j.target_path})
                        except Exception as e:
                            skipped_jobs.append({"stage": "Pre-Check", "triplet_id": j.triplet_id, "category": j.leaf, "error": str(e), "candidate_path": j.candidate_path, "target_path": j.target_path})
                    else:
                        # No pre-check needed, safely passthrough to Stage 2
                        valid_generative_jobs.append(j)
                        count += 1
                except StopIteration:
                    print(f"Warning: Exhausted pool for {leaf} during pre-checks at {count}/{n_per_category} samples.")
                    break

    save_stage_audit(stage1_results, "stage1_text", output_dir)
    all_results.extend(stage1_results)
    
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    free, total = torch.cuda.mem_get_info()
    print(f"After VLM memory release: {free/1024**3:.2f} GB free")
    
    # ─── Stage 2: Generative ────────────────────────────────────────────────
    print(f"\n=== Stage 2: Generative Flux2KleinEditor ({len(valid_generative_jobs)} pre-checked valid jobs) ===")
    stage2_results = []
    with Flux2KleinEditor(gpu_ids) as flux2klein:
        for j in valid_generative_jobs:
            if j.leaf in STAGE3_DISPATCH: 
                try:
                    res = STAGE3_DISPATCH[j.leaf](j, pools, flux2klein)
                    if res.ok:
                        stage2_results.append(res)
                    else:
                        skipped_jobs.append({"stage": "Stage 2", "triplet_id": j.triplet_id, "category": j.leaf, "error": getattr(res, 'notes', 'Generation Failed'), "candidate_path": j.candidate_path, "target_path": j.target_path})
                except Exception as e:
                    print(f"[Stage 2] Skipping triplet {j.triplet_id} due to error: {e}")
                    skipped_jobs.append({"stage": "Stage 2", "triplet_id": j.triplet_id, "category": j.leaf, "error": str(e), "candidate_path": j.candidate_path, "target_path": j.target_path})
                
    save_stage_audit(stage2_results, "stage2_generation", output_dir)
    all_results.extend(stage2_results)

    # ─── Validation Pass ────────────────────────────────────────────────────
    validated_results = run_validation(all_results, gpu_ids)
    save_stage_audit(validated_results, "stage3_validated", output_dir)

    # Export Final Manifest
    manifest = pd.DataFrame([{
        "source_triplet_id": r.job.triplet_id, "expected_leaf": r.expected_leaf,
        "candidate_path": r.new_candidate_path, "target_path": r.new_target_path, "caption": r.new_caption
    } for r in validated_results])
    
    manifest_path = os.path.join(output_dir, "benchmark_manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    print(f"Benchmark generation complete. Manifest saved to: {manifest_path}")

    # Export Skipped Jobs
    if skipped_jobs:
        skipped_df = pd.DataFrame(skipped_jobs)
        skipped_path = os.path.join(output_dir, "skipped_corrupted_images.csv")
        skipped_df.to_csv(skipped_path, index=False)
        print(f"\nWARNING: {len(skipped_jobs)} jobs were skipped due to unidentifiable/corrupt images or failed pre-checks.")
        print(f"Details saved to: {skipped_path}")

if __name__ == "__main__":
    main(clean_csv="../facap_outputs/Correct/samples.csv", output_dir="./perturbation_outputs")