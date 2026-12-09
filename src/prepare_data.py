"""Download and prepare a clean, balanced subset of website screenshots.

Source dataset:
    https://huggingface.co/datasets/shresthsamyak/phishing-website-screenshots
Labels:
    0 -> legitimate
    1 -> phishing
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path
from typing import Tuple

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

REPO_ID = "shresthsamyak/phishing-website-screenshots"


def download_and_resize_one(
    row: dict,
    raw_dir: Path,
    processed_dir: Path,
    target_size: int,
) -> Tuple[dict | None, str | None]:
    """Download a single screenshot from Hugging Face and save a resized RGB copy."""
    rel_path = row["file_name"]
    label_name = "phishing" if int(row["label"]) == 1 else "legitimate"
    safe_name = rel_path.replace("/", "__").replace("\\", "__")
    if not safe_name.lower().endswith((".png", ".jpg", ".jpeg")):
        safe_name += ".png"

    processed_path = processed_dir / label_name / safe_name
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    if processed_path.exists():
        return {
            **row,
            "local_path": str(processed_path),
        }, None

    try:
        cached_file = hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_path,
            repo_type="dataset",
            local_dir=str(raw_dir),
        )
        with Image.open(cached_file) as img:
            rgb = img.convert("RGB")
            rgb = rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
            rgb.save(processed_path, format="PNG", optimize=True)
        return {
            **row,
            "local_path": str(processed_path),
        }, None
    except Exception as exc:  # noqa: BLE001
        return None, f"{rel_path}: {exc}"


def select_balanced_subset(
    df: pd.DataFrame,
    max_legitimate: int,
    seed: int,
) -> pd.DataFrame:
    """Keep all valid phishing samples and sample diverse legitimate screenshots."""
    df = df.copy()
    df["label"] = df["label"].astype(int)

    # Filter out known blank/error/captcha pages if flagged
    for flag_col in ("is_blank", "is_error_page", "is_captcha"):
        if flag_col in df.columns:
            mask_bad = df[flag_col].astype(str).str.lower().isin(["true", "1"])
            df = df[~mask_bad]

    # Deduplicate by image_hash when available so identical screenshots don't leak across splits
    if "image_hash" in df.columns:
        has_hash = df["image_hash"].notna() & (df["image_hash"].astype(str).str.len() > 0)
        df_hashed = df[has_hash].drop_duplicates(subset=["image_hash"], keep="first")
        df_unhashed = df[~has_hash]
        df = pd.concat([df_hashed, df_unhashed], ignore_index=True)

    phishing_df = df[df["label"] == 1].reset_index(drop=True)
    legit_df = df[df["label"] == 0].reset_index(drop=True)

    if max_legitimate > 0 and len(legit_df) > max_legitimate:
        # Stratified-like sampling across brands when available for visual diversity
        if "brand_normalized" in legit_df.columns:
            legit_df["brand_group"] = legit_df["brand_normalized"].fillna("unknown")
            groups = legit_df.groupby("brand_group", group_keys=False)
            sampled_parts = []
            # Proportional allocation with at least 1 sample from as many brands as possible
            per_brand_frac = max_legitimate / len(legit_df)
            for _, grp in groups:
                k = max(1, int(round(len(grp) * per_brand_frac)))
                sampled_parts.append(grp.sample(n=min(k, len(grp)), random_state=seed))
            legit_sampled = pd.concat(sampled_parts, ignore_index=True)
            if len(legit_sampled) > max_legitimate:
                legit_sampled = legit_sampled.sample(n=max_legitimate, random_state=seed)
            elif len(legit_sampled) < max_legitimate:
                remaining = legit_df.drop(legit_sampled.index, errors="ignore")
                need = min(max_legitimate - len(legit_sampled), len(remaining))
                if need > 0:
                    legit_sampled = pd.concat(
                        [legit_sampled, remaining.sample(n=need, random_state=seed)],
                        ignore_index=True,
                    )
            legit_df = legit_sampled.drop(columns=["brand_group"], errors="ignore")
        else:
            legit_df = legit_df.sample(n=max_legitimate, random_state=seed)

    combined = pd.concat([phishing_df, legit_df], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def assign_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic stratified train / val / test splits."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["label"],
        random_state=seed,
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare phishing website screenshot dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Output data directory")
    parser.add_argument(
        "--max-legitimate",
        type=int,
        default=450,
        help="Number of legitimate screenshots to pair with all phishing screenshots (0 = all)",
    )
    parser.add_argument("--image-size", type=int, default=256, help="Cached RGB image size (px)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep full-resolution 1920x1080 downloads after resizing",
    )
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    raw_dir = data_dir / "raw_hf"
    processed_dir = data_dir / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Fetching metadata.csv from {REPO_ID}...")
    csv_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="metadata.csv",
        repo_type="dataset",
        local_dir=str(data_dir),
    )
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"      Total rows in metadata: {len(df)} (legitimate={(df['label']==0).sum()}, phishing={(df['label']==1).sum()})")

    print(f"[2/4] Selecting balanced, deduplicated subset (max_legitimate={args.max_legitimate})...")
    subset_df = select_balanced_subset(df, max_legitimate=args.max_legitimate, seed=args.seed)
    print(
        f"      Selected {len(subset_df)} images "
        f"(legitimate={(subset_df['label']==0).sum()}, phishing={(subset_df['label']==1).sum()})"
    )

    print(f"[3/4] Downloading & resizing screenshots to {args.image_size}x{args.image_size}...")
    records = subset_df.to_dict(orient="records")
    valid_records = []
    errors = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(download_and_resize_one, rec, raw_dir, processed_dir, args.image_size)
            for rec in records
        ]
        for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Downloading"):
            res, err = fut.result()
            if res is not None:
                valid_records.append(res)
            elif err is not None:
                errors.append(err)

    if errors:
        print(f"      Skipped {len(errors)} failed/corrupt downloads (first 3: {errors[:3]})")

    clean_df = pd.DataFrame(valid_records)
    if clean_df.empty:
        raise RuntimeError("No images were successfully downloaded.")

    print("[4/4] Creating stratified train/val/test splits (70/15/15)...")
    manifest_df = assign_splits(clean_df, seed=args.seed)
    manifest_path = data_dir / "dataset_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    if not args.keep_raw and raw_dir.exists():
        # Clean up large 1920x1080 raw cache to save disk space while keeping resized PNGs
        import shutil
        shutil.rmtree(raw_dir, ignore_errors=True)

    summary = manifest_df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print("\nDataset preparation complete!")
    print(f"Manifest saved to: {manifest_path.resolve()}")
    print("Split breakdown (0=legitimate, 1=phishing):")
    print(summary)


if __name__ == "__main__":
    main()
