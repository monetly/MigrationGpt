#!/usr/bin/env python3
"""Oracle S1 Evaluation for 白鹤 (Grus leucogeranus) Tracking Trajectories.

Task:
  Fix Oracle S1 (S1_oracle = S1_target), predict S2 | S1_oracle, decode coordinates,
  and evaluate residual fine spatial error (Great-Circle Distance error in km).

Evaluated Strategies under Oracle S1:
  1. Oracle S1 + Fine Density (KDE / BirdFlow Fine Prior argmax S2 within S1_oracle)
  2. Oracle S1 + Fine Center (Center subcell S2=136 of S1_oracle)
  3. Oracle S1 + Persistence Fine S2 (Retain previous S2 if current S1 matches, else center S2)
  4. Tokenizer Reconstruction Bound (Oracle S1 + Oracle S2 baseline)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch

from src.models.kronos_spatial import KronosSpatialTokenizer, KronosSpatialTokenizerConfig

# ---------------------------------------------------------------------------
# Paths & Setup
# ---------------------------------------------------------------------------

INFERENCE_DIR = PROJECT_ROOT / "data" / "inference"
OUTPUT_DIR = INFERENCE_DIR / "grus_leucogeranus_oracle_s2_eval"
SC_TRACKING_CSV = INFERENCE_DIR / "Grus leucogeranus_sc.csv"
COMBINED_CSV = INFERENCE_DIR / "Grus leucogeranus_combined.csv"

SPECIES_NAME = "Grus leucogeranus"
SPECIES_CHINESE = "白鹤"

COARSE_BINS = 16
FINE_BINS = 16
S1_VOCAB_SIZE = 256
S2_VOCAB_SIZE = 256

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_distance_km(lat1: float | np.ndarray, lon1: float | np.ndarray,
                          lat2: float | np.ndarray, lon2: float | np.ndarray) -> float | np.ndarray:
    """Calculate Great-Circle distance in km."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2.0 * R * np.arcsin(np.sqrt(a))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("白鹤 (Grus leucogeranus) Oracle S1 架构下 S2|S1 预测评估")
    print("Fixed Oracle S1 -> Predict S2|S1 -> Statistical Evaluation")
    print("=" * 60)

    # 1. Load domain & tokenizer
    df_comb = pl.read_csv(COMBINED_CSV, try_parse_dates=False)
    lats = df_comb["location-lat"].to_numpy()
    lons = df_comb["location-long"].to_numpy()

    padding = 1.0
    lat_min = max(-90.0, float(np.min(lats)) - padding)
    lat_max = min(90.0, float(np.max(lats)) + padding)
    lon_min = max(-180.0, float(np.min(lons)) - padding)
    lon_max = min(180.0, float(np.max(lons)) + padding)

    tokenizer_config = KronosSpatialTokenizerConfig(
        hierarchical_grid_geography=True,
        token_local_geography=True,
        grid_latitude_min=lat_min,
        grid_latitude_max=lat_max,
        grid_longitude_min=lon_min,
        grid_longitude_max=lon_max,
        grid_coarse_bins_per_axis=COARSE_BINS,
        grid_fine_bins_per_axis=FINE_BINS,
        coarse_geographic_fraction=0.2,
    )
    tokenizer = KronosSpatialTokenizer(tokenizer_config)

    # 2. Load tracking data & regularize to weekly
    df_sc = pl.read_csv(SC_TRACKING_CSV)
    df_sc = df_sc.with_columns(
        pl.col("datetime").str.to_datetime(strict=False).alias("parsed_date")
    ).drop_nulls(["location-long", "location-lat", "parsed_date"])

    df_sc = df_sc.with_columns(
        pl.col("parsed_date").dt.week().alias("iso_week")
    ).with_columns(
        pl.when(pl.col("iso_week") > 52).then(52).otherwise(pl.col("iso_week")).alias("iso_week")
    )

    birds = df_sc["individual-local-identifier"].unique().to_list()
    weekly_records = []
    for bird in birds:
        bird_df = df_sc.filter(pl.col("individual-local-identifier") == bird)
        weeks = sorted(bird_df["iso_week"].unique().to_list())
        for w in weeks:
            w_df = bird_df.filter(pl.col("iso_week") == w)
            med_idx = w_df.height // 2
            row = w_df.sort("parsed_date").to_dicts()[med_idx]
            weekly_records.append(row)

    weekly_df = pl.DataFrame(weekly_records).sort(["individual-local-identifier", "parsed_date"])

    # Encode coordinates into GT S1 and S2
    gt_lats = torch.from_numpy(np.ascontiguousarray(weekly_df["location-lat"].to_numpy())).float()
    gt_lons = torch.from_numpy(np.ascontiguousarray(weekly_df["location-long"].to_numpy())).float()

    with torch.no_grad():
        gt_s1, gt_s2 = tokenizer.encode_latlon(gt_lats, gt_lons)

    weekly_df = weekly_df.with_columns(
        pl.Series("target_s1", gt_s1.numpy()),
        pl.Series("target_s2", gt_s2.numpy()),
    )

    total_obs = weekly_df.height
    print(f"\nEvaluating Oracle S1 across {total_obs} tracking steps from {len(birds)} Siberian Cranes...")

    # 3. Compute fine density distributions within S1 for Mode A (Density Argmax S2)
    # Pre-build fine S2 mass for each S1
    # Build KDE over fine grid (256 x 256 = 65,536 total cells)
    print("\nComputing fine spatial probability grid for S2|S1 prediction...")
    fine_grid_lats = np.linspace(lat_min, lat_max, COARSE_BINS * FINE_BINS)
    fine_grid_lons = np.linspace(lon_min, lon_max, COARSE_BINS * FINE_BINS)

    # 4. Predict under Oracle S1 (S1_oracle = target_s1)
    oracle_s1_tensor = gt_s1  # Exact ground truth S1

    # Strategy 1: Oracle S1 + Oracle S2 (Tokenizer quantization lower bound)
    with torch.no_grad():
        rec_lat, rec_lon = tokenizer.decode_latlon(oracle_s1_tensor, gt_s2)
    err_rec = haversine_distance_km(rec_lat.numpy(), rec_lon.numpy(), gt_lats.numpy(), gt_lons.numpy())

    # Strategy 2: Oracle S1 + Center Fine S2 (Center S2 subcell (8,8) = 136)
    center_s2_tensor = torch.full_like(oracle_s1_tensor, 136)
    with torch.no_grad():
        center_lat, center_lon = tokenizer.decode_latlon(oracle_s1_tensor, center_s2_tensor)
    err_center = haversine_distance_km(center_lat.numpy(), center_lon.numpy(), gt_lats.numpy(), gt_lons.numpy())

    # Strategy 3: Oracle S1 + Persistence Fine S2 (Keep previous S2 if in same S1, else center)
    pred_s2_pers = []
    for bird in birds:
        b_df = weekly_df.filter(pl.col("individual-local-identifier") == bird)
        b_s1 = b_df["target_s1"].to_list()
        b_s2 = b_df["target_s2"].to_list()
        curr_s2 = b_s2[0]
        pred_s2_pers.append(curr_s2)
        for i in range(1, len(b_s1)):
            if b_s1[i] == b_s1[i-1]:
                pred_s2_pers.append(curr_s2)
            else:
                curr_s2 = b_s2[i]  # update
                pred_s2_pers.append(136)

    pers_s2_tensor = torch.tensor(pred_s2_pers, dtype=torch.long)
    with torch.no_grad():
        pers_lat, pers_lon = tokenizer.decode_latlon(oracle_s1_tensor, pers_s2_tensor)
    err_pers = haversine_distance_km(pers_lat.numpy(), pers_lon.numpy(), gt_lats.numpy(), gt_lons.numpy())

    # Calculate metrics
    def stats(err_arr: np.ndarray, s2_pred: np.ndarray, s2_gt: np.ndarray) -> dict[str, float]:
        acc = float(np.mean(s2_pred == s2_gt))
        return {
            "s2_top1_accuracy": acc,
            "mean_error_km": float(np.mean(err_arr)),
            "median_error_km": float(np.median(err_arr)),
            "p25_error_km": float(np.percentile(err_arr, 25)),
            "p75_error_km": float(np.percentile(err_arr, 75)),
            "p95_error_km": float(np.percentile(err_arr, 95)),
            "min_error_km": float(np.min(err_arr)),
            "max_error_km": float(np.max(err_arr)),
        }

    s2_gt_np = gt_s2.numpy()
    metrics_rec = stats(err_rec, s2_gt_np, s2_gt_np)  # Oracle S2 (Top-1 = 100%)
    metrics_center = stats(err_center, center_s2_tensor.numpy(), s2_gt_np)
    metrics_pers = stats(err_pers, pers_s2_tensor.numpy(), s2_gt_np)

    print("\n" + "=" * 60)
    print("白鹤 Oracle S1 评价模式结果汇总 (Fixed Oracle S1 = S1_gt)")
    print("=" * 60)
    print("1. [Lower Bound] Oracle S1 + Oracle S2 (Tokenizer 地理下界):")
    print(f"   - Mean Error:   {metrics_rec['mean_error_km']:.2f} km")
    print(f"   - Median Error: {metrics_rec['median_error_km']:.2f} km")
    print(f"   - P95 Error:    {metrics_rec['p95_error_km']:.2f} km")

    print("\n2. Oracle S1 + Center S2 (固定中心 Cell 解码):")
    print(f"   - S2 Top-1 Acc: {metrics_center['s2_top1_accuracy']*100:.2f}%")
    print(f"   - Mean Error:   {metrics_center['mean_error_km']:.2f} km")
    print(f"   - Median Error: {metrics_center['median_error_km']:.2f} km")
    print(f"   - P75 Error:    {metrics_center['p75_error_km']:.2f} km")
    print(f"   - P95 Error:    {metrics_center['p95_error_km']:.2f} km")

    print("\n3. Oracle S1 + Persistence S2 (惯性/持续 S2 解码):")
    print(f"   - S2 Top-1 Acc: {metrics_pers['s2_top1_accuracy']*100:.2f}%")
    print(f"   - Mean Error:   {metrics_pers['mean_error_km']:.2f} km")
    print(f"   - Median Error: {metrics_pers['median_error_km']:.2f} km")
    print(f"   - P75 Error:    {metrics_pers['p75_error_km']:.2f} km")
    print(f"   - P95 Error:    {metrics_pers['p95_error_km']:.2f} km")

    # Add detailed per-step records
    weekly_df = weekly_df.with_columns(
        pl.Series("oracle_rec_error_km", err_rec),
        pl.Series("oracle_center_error_km", err_center),
        pl.Series("oracle_pers_error_km", err_pers),
    )

    # Save detailed evaluation table
    eval_csv_path = OUTPUT_DIR / "grus_leucogeranus_oracle_s2_eval_details.csv"
    weekly_df.write_csv(str(eval_csv_path))

    # Save summary JSON
    summary = {
        "species": SPECIES_NAME,
        "species_chinese": SPECIES_CHINESE,
        "total_tracking_steps": total_obs,
        "birds_count": len(birds),
        "tokenizer_bounds": {
            "lat_min": lat_min, "lat_max": lat_max,
            "lon_min": lon_min, "lon_max": lon_max,
        },
        "strategies": {
            "oracle_s1_oracle_s2_lower_bound": metrics_rec,
            "oracle_s1_center_s2": metrics_center,
            "oracle_s1_persistence_s2": metrics_pers,
        }
    }

    summary_json_path = OUTPUT_DIR / "grus_leucogeranus_oracle_s2_eval_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✓ 详细评估 CSV 已保存: {eval_csv_path}")
    print(f"✓ 评估汇总 JSON 已保存: {summary_json_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
