"""
run_perturbation_pipeline.py
==============================
Generative Comparison Pipeline: FLUX vs. Qwen

Flow:
Clean Triplets -> Minimal VLM Pre-Checks -> 
   ├── Generation Loop 1: Flux2KleinEditor -> Output (/flux)
   └── Generation Loop 2: QwenEditor       -> Output (/qwen)
-> Side-by-Side Image Panel Creation & HTML Comparison Dashboard.
"""

import gc
import json
import os
import random
from pathlib import Path
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

# IMPORTANT: Set CUDA visibility BEFORE importing torch/vLLM/model_managers
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("PERTURBATION_GPU", "2")

# Adjust QwenEditor import to match your specific model manager class
from model_managers_enhcd import (
    Flux2KleinEditor, 
    QwenEditor, 
    TextRewriterVLM, 
    parse_gpu_ids
)
from perturbation_engine import (
    DatasetPools,
    PerturbationJob,
    PerturbationResult,
    load_rgb,
)
from perturbation_stage1_text import PRECHECK_DISPATCH
from perturbation_stage3_generative import STAGE3_DISPATCH
from perturbation_taxonomy import CATEGORY_BY_LEAF, Stage


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset Resolution & Image Pre-checks
# ─────────────────────────────────────────────────────────────────────────────

def resolve_image_path(dataset_root: str, rel_path: str) -> str:
    """Safely resolves image paths checking common directory structures."""
    if not isinstance(rel_path, str):
        return ""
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
    else:
        candidates.append(os.path.join(dataset_root, rel_path))

    for p in candidates:
        if os.path.isfile(p):
            return p
    return rel_path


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
            json.loads(line) for line in raw.splitlines() if line.strip()
        ]
            
        for item in items:
            cand = item.get("candidate", "").strip()
            tgt = item.get("target", "").strip()
            caps = item.get("captions", [""])
            c_parts = cand.split("/") if cand else []
            t_parts = tgt.split("/") if tgt else []

            records.append({
                "triplet_id": global_id,
                "candidate_path": cand,
                "target_path": tgt,
                "cand_main": c_parts[1] if len(c_parts) > 1 else "unknown",
                "cand_sub": c_parts[2] if len(c_parts) > 2 else "unknown",
                "tgt_main": t_parts[1] if len(t_parts) > 1 else "unknown",
                "tgt_sub": t_parts[2] if len(t_parts) > 2 else "unknown",
                "caption": caps[0].lower().strip() if caps else "",
            })
            global_id += 1
            
    return pd.DataFrame(records)


def _is_readable_image(path: str) -> bool:
    """Validates if image file exists AND is an uncorrupted, decodable RGB image."""
    if not isinstance(path, str) or not os.path.isfile(path):
        return False
    try:
        load_rgb(path)
        return True
    except Exception:
        return False


def get_job_generator(clean_df: pd.DataFrame, leaf: str, rng: random.Random, max_passes: int = 5):
    """Yields a shuffled stream of PerturbationJob objects for generative leaves."""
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
            job.metadata = {}
            yield job


def flush_vram():
    """Utility to force release GPU memory between model switches."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    free_mem, _ = torch.cuda.mem_get_info()
    print(f"[VRAM Cleared] Free GPU VRAM: {free_mem / 1024**3:.2f} GB")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Visualization & Panel Generator
# ─────────────────────────────────────────────────────────────────────────────

def make_placeholder_image(width=384, height=384, text="N/A"):
    """Creates a blank placeholder image if a model run failed."""
    img = Image.new("RGB", (width, height), color=(230, 230, 230))
    draw = ImageDraw.Draw(img)
    draw.text((width // 4, height // 2), text, fill=(100, 100, 100))
    return img


def create_side_by_side_panels(manifest_rows: list, output_dir: str):
    """
    Creates composite PNG panels stitching 4 images side-by-side:
    [ Candidate ] | [ Original Target ] | [ Flux Target ] | [ Qwen Target ]
    """
    panel_dir = os.path.join(output_dir, "panels")
    os.makedirs(panel_dir, exist_ok=True)
    print(f"\nGenerating side-by-side composite PNG panels in: {panel_dir}...")

    target_size = (384, 384)
    header_height = 40
    footer_height = 60

    for row in manifest_rows:
        tid = row["source_triplet_id"]
        
        # Load and resize images safely
        imgs = []
        paths = [
            ("Candidate", row["candidate_path"]),
            ("Orig Target", row["original_target_path"]),
            ("Flux Target", row["flux_target_path"]),
            ("Qwen Target", row["qwen_target_path"]),
        ]

        for label, path in paths:
            if path != "FAILED" and os.path.isfile(path):
                try:
                    img = Image.open(path).convert("RGB").resize(target_size)
                except Exception:
                    img = make_placeholder_image(*target_size, text=f"{label}\n(Corrupt)")
            else:
                img = make_placeholder_image(*target_size, text=f"{label}\n(Failed)")
            imgs.append((label, img))

        # Canvas Dimensions: 4 images wide + text areas
        total_width = target_size[0] * 4
        total_height = target_size[1] + header_height + footer_height
        panel = Image.new("RGB", (total_width, total_height), color=(255, 255, 255))
        draw = ImageDraw.Draw(panel)

        # Draw Headers and Paste Images
        for idx, (label, img) in enumerate(imgs):
            x_offset = idx * target_size[0]
            # Label header
            draw.rectangle([x_offset, 0, x_offset + target_size[0], header_height], fill=(240, 240, 240))
            draw.text((x_offset + 10, 12), f"{label}", fill=(0, 0, 0))
            # Image
            panel.paste(img, (x_offset, header_height))

        # Footer Text (Caption & Taxonomy)
        footer_text = f"Triplet ID: {tid} | Leaf: {row['expected_leaf']}\nCaption: {row['caption']}"
        draw.rectangle([0, header_height + target_size[1], total_width, total_height], fill=(245, 245, 245))
        draw.text((15, header_height + target_size[1] + 10), footer_text, fill=(30, 30, 30))

        # Save Panel
        panel.save(os.path.join(panel_dir, f"panel_{tid}_{row['expected_leaf']}.png"))


def create_html_dashboard(manifest_rows: list, output_dir: str):
    """
    Generates a web-based side-by-side dashboard for easy visual comparison.
    """
    html_path = os.path.join(output_dir, "comparison_dashboard.html")
    print(f"Generating HTML Comparison Dashboard: {html_path}...")

    html_content = """<!DOCTYPE html>
<html>
<head>
    <title>Generative Model Comparison: Flux vs Qwen</title>
    <style>
        body { font-family: Arial, sans-serif; background-color: #f4f6f9; margin: 20px; }
        h1 { text-align: center; color: #333; }
        .card { background: white; border-radius: 8px; padding: 15px; margin-bottom: 25px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
        .card-header { font-weight: bold; font-size: 1.1em; margin-bottom: 10px; color: #2c3e50; }
        .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; }
        .img-container { text-align: center; }
        .img-container img { width: 100%; height: auto; max-height: 350px; object-fit: contain; border-radius: 5px; border: 1px solid #ddd; }
        .img-label { font-weight: bold; margin-top: 5px; font-size: 0.9em; }
        .status-ok { color: green; }
        .status-fail { color: red; }
        .caption-box { background: #eef2f7; padding: 10px; border-radius: 5px; margin-top: 10px; font-style: italic; }
    </style>
</head>
<body>
    <h1>Generative Comparison Dashboard (Flux vs. Qwen)</h1>
"""

    for row in manifest_rows:
        tid = row["source_triplet_id"]
        leaf = row["expected_leaf"]
        caption = row["caption"]

        html_content += f"""
    <div class="card">
        <div class="card-header">Triplet ID: {tid} | Taxonomy: <i>{leaf}</i></div>
        <div class="grid">
            <div class="img-container">
                <img src="{os.path.relpath(row['candidate_path'], output_dir)}" alt="Candidate" />
                <div class="img-label">Candidate (Ref)</div>
            </div>
            <div class="img-container">
                <img src="{os.path.relpath(row['original_target_path'], output_dir)}" alt="Original Target" />
                <div class="img-label">Original Target</div>
            </div>
            <div class="img-container">
                <img src="{os.path.relpath(row['flux_target_path'], output_dir)}" alt="Flux Result" />
                <div class="img-label">Flux Output <span class="{'status-ok' if row['flux_success'] else 'status-fail'}">({'OK' if row['flux_success'] else 'FAILED'})</span></div>
            </div>
            <div class="img-container">
                <img src="{os.path.relpath(row['qwen_target_path'], output_dir)}" alt="Qwen Result" />
                <div class="img-label">Qwen Output <span class="{'status-ok' if row['qwen_success'] else 'status-fail'}">({'OK' if row['qwen_success'] else 'FAILED'})</span></div>
            </div>
        </div>
        <div class="caption-box"><b>Instruction/Caption:</b> "{caption}"</div>
    </div>
"""

    html_content += """
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Main Execution Pipeline (Flux vs Qwen + Visual Panel)
# ─────────────────────────────────────────────────────────────────────────────

def main(
    dataset_name="facap",
    dataset_root="/archive/lakshmi.anaparthi/Datasets/facap",
    clean_csv="../facap_outputs/Correct/samples.csv",
    output_dir="./generative_comparison_outputs",
    gpu_ids_str=None,
    n_per_category=40
):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [x.strip() for x in visible.split(",") if x.strip()]
    if len(visible_ids) != 1:
        raise RuntimeError(f"Pipeline requires exactly 1 visible GPU, got: CUDA_VISIBLE_DEVICES={visible!r}")

    gpu_ids = [0]
    os.makedirs(output_dir, exist_ok=True)
    flux_dir = os.path.join(output_dir, "flux")
    qwen_dir = os.path.join(output_dir, "qwen")
    os.makedirs(flux_dir, exist_ok=True)
    os.makedirs(qwen_dir, exist_ok=True)

    print(f"CUDA_VISIBLE_DEVICES : {os.environ.get('CUDA_VISIBLE_DEVICES')}")

    # 1. Load Triplets
    print(f"Loading {dataset_name} dataset from {dataset_root}...")
    raw_df = load_facap_triplets(dataset_name, dataset_root)

    # 2. Filter Clean Samples
    if clean_csv and os.path.exists(clean_csv):
        clean_df_filter = pd.read_csv(clean_csv)
        if "any_flaw" in clean_df_filter.columns:
            clean_ids = set(clean_df_filter.loc[clean_df_filter["any_flaw"] == 0, "triplet_id"])
            raw_df = raw_df[raw_df["triplet_id"].isin(clean_ids)].reset_index(drop=True)
            print(f"Filtered down to {len(raw_df)} verified clean triplets.")

    # 3. Resolve & Verify Image Decodability
    raw_df["candidate_path"] = raw_df["candidate_path"].apply(lambda p: resolve_image_path(dataset_root, p))
    raw_df["target_path"] = raw_df["target_path"].apply(lambda p: resolve_image_path(dataset_root, p))

    valid_mask = raw_df["candidate_path"].map(_is_readable_image) & raw_df["target_path"].map(_is_readable_image)
    raw_df = raw_df.loc[valid_mask].reset_index(drop=True)

    if raw_df.empty:
        raise RuntimeError("No valid triplets remaining after image verification.")

    generative_leaves = [l for l in CATEGORY_BY_LEAF if CATEGORY_BY_LEAF[l].stage == Stage.GENERATIVE]
    print(f"Targeting {len(generative_leaves)} GENERATIVE categories for comparison.")

    pools_flux = DatasetPools(raw_df, flux_dir)
    pools_qwen = DatasetPools(raw_df, qwen_dir)

    job_gens = {leaf: get_job_generator(raw_df, leaf, pools_flux.rng) for leaf in generative_leaves}
    valid_generative_jobs = []

    # ─── Step 1: VLM Pre-Checks (Only if dependent) ─────────────────────────
    vlm_dependent_leaves = [l for l in generative_leaves if l in PRECHECK_DISPATCH]
    
    if vlm_dependent_leaves:
        print(f"\n=== Step 1: VLM Pre-Checks ({len(vlm_dependent_leaves)} Dependent Categories) ===")
        with TextRewriterVLM(gpu_ids) as vlm:
            for leaf in generative_leaves:
                count = 0
                while count < n_per_category:
                    try:
                        j = next(job_gens[leaf])
                        if leaf in PRECHECK_DISPATCH:
                            if PRECHECK_DISPATCH[leaf](j, vlm):
                                valid_generative_jobs.append(j)
                                count += 1
                        else:
                            valid_generative_jobs.append(j)
                            count += 1
                    except StopIteration:
                        break
        flush_vram()
    else:
        for leaf in generative_leaves:
            count = 0
            while count < n_per_category:
                try:
                    valid_generative_jobs.append(next(job_gens[leaf]))
                    count += 1
                except StopIteration:
                    break

    # ─── Step 2A: Flux Generative Execution ─────────────────────────────────
    print(f"\n=== Step 2A: Generating with Flux2KleinEditor ({len(valid_generative_jobs)} Jobs) ===")
    flux_results = {}

    with Flux2KleinEditor(gpu_ids) as flux_editor:
        for j in valid_generative_jobs:
            if j.leaf in STAGE3_DISPATCH:
                try:
                    res = STAGE3_DISPATCH[j.leaf](j, pools_flux, flux_editor)
                    if res.ok:
                        flux_results[j.triplet_id] = res
                except Exception as e:
                    print(f"[Flux Error] Triplet {j.triplet_id}: {e}")

    flush_vram()

    # ─── Step 2B: Qwen Generative Execution ─────────────────────────────────
    print(f"\n=== Step 2B: Generating with QwenEditor ({len(valid_generative_jobs)} Jobs) ===")
    qwen_results = {}

    with QwenEditor(gpu_ids) as qwen_editor:
        for j in valid_generative_jobs:
            if j.leaf in STAGE3_DISPATCH:
                try:
                    res = STAGE3_DISPATCH[j.leaf](j, pools_qwen, qwen_editor)
                    if res.ok:
                        qwen_results[j.triplet_id] = res
                except Exception as e:
                    print(f"[Qwen Error] Triplet {j.triplet_id}: {e}")

    flush_vram()

    # ─── Step 3: Comparative Manifest & Visual Panels ───────────────────────
    print("\n=== Step 3: Compiling Side-by-Side Manifest & Visualization Panels ===")
    comparison_rows = []

    for j in valid_generative_jobs:
        tid = j.triplet_id
        f_res = flux_results.get(tid)
        q_res = qwen_results.get(tid)

        if f_res or q_res:
            comparison_rows.append({
                "source_triplet_id": tid,
                "expected_leaf": j.leaf,
                "candidate_path": j.candidate_path,
                "original_target_path": j.target_path,
                "caption": f_res.new_caption if f_res else (q_res.new_caption if q_res else j.caption),
                "flux_target_path": f_res.new_target_path if f_res else "FAILED",
                "flux_success": f_res.ok if f_res else False,
                "qwen_target_path": q_res.new_target_path if q_res else "FAILED",
                "qwen_success": q_res.ok if q_res else False,
            })

    manifest_df = pd.DataFrame(comparison_rows)
    manifest_path = os.path.join(output_dir, "generative_comparison_manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)

    # Render Visual Image Panels & HTML Report
    create_side_by_side_panels(comparison_rows, output_dir)
    create_html_dashboard(comparison_rows, output_dir)

    print(f"\nComparison completed successfully!")
    print(f"- Manifest: {manifest_path}")
    print(f"- PNG Grid Panels: {os.path.join(output_dir, 'panels')}")
    print(f"- HTML Dashboard: {os.path.join(output_dir, 'comparison_dashboard.html')}")


if __name__ == "__main__":
    main(
        clean_csv="../facap_outputs/Correct/samples.csv",
        output_dir="./generative_comparison_outputs"
    )