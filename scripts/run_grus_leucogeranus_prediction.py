#!/usr/bin/env python3
"""Run complete BirdFlow prior generation and trajectory prediction for 白鹤 (Grus leucogeranus).

Workflow:
  1. Build BirdFlow Prior for 白鹤 (Grus leucogeranus) using multi-source combined observations
     (GBIF + eBird + SC high-frequency tracking data, 22,150 records).
  2. Load and regularize the 7 tracked Siberian Crane individuals (2018-09 to 2019-04).
  3. Perform autoregressive Monte Carlo rollout trajectory prediction for each bird across 30+ weeks.
  4. Evaluate predictions against actual tracked ground truth positions (Great-circle distance error in km).
  5. Output prediction artifacts, summary statistics, and visualization-ready CSVs.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch

from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import KronosSpatialTokenizer, KronosSpatialTokenizerConfig

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------

INFERENCE_DIR = PROJECT_ROOT / "data" / "inference"
OUTPUT_DIR = PROJECT_ROOT / "data" / "inference" / "grus_leucogeranus_prediction"

COMBINED_CSV = INFERENCE_DIR / "Grus leucogeranus_combined.csv"
SC_TRACKING_CSV = INFERENCE_DIR / "Grus leucogeranus_sc.csv"

SPECIES_NAME = "Grus leucogeranus"
SPECIES_CHINESE = "白鹤"

WEEK_COUNT = 52
S1_VOCABULARY_SIZE = 256
COARSE_BINS = 16
FINE_BINS = 16
KDE_BANDWIDTH = 0.5
UNIFORM_MIXTURE = 0.01

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def haversine_distance_km(lat1: float | np.ndarray, lon1: float | np.ndarray,
                          lat2: float | np.ndarray, lon2: float | np.ndarray) -> float | np.ndarray:
    """Calculate Great-Circle distance in km between coordinates."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2.0 * R * np.arcsin(np.sqrt(a))


def gaussian_kde_on_grid(lats: np.ndarray, lons: np.ndarray, weights: np.ndarray,
                        grid_lats: np.ndarray, grid_lons: np.ndarray,
                        bandwidth: float = KDE_BANDWIDTH) -> np.ndarray:
    """Evaluate a weighted Gaussian KDE on a regular lat/lon grid."""
    if len(lats) == 0:
        return np.zeros((len(grid_lats), len(grid_lons)))

    lon_mesh, lat_mesh = np.meshgrid(grid_lons, grid_lats)
    density = np.zeros_like(lat_mesh)
    inv_bw2 = 1.0 / (2.0 * bandwidth ** 2)

    chunk_size = 500
    for start in range(0, len(lats), chunk_size):
        end = min(start + chunk_size, len(lats))
        chunk_lats = lats[start:end, np.newaxis, np.newaxis]
        chunk_lons = lons[start:end, np.newaxis, np.newaxis]
        chunk_weights = weights[start:end, np.newaxis, np.newaxis]

        diff_lat = lat_mesh[np.newaxis, :, :] - chunk_lats
        diff_lon = lon_mesh[np.newaxis, :, :] - chunk_lons
        dist_sq = diff_lat ** 2 + diff_lon ** 2
        kernel = np.exp(-dist_sq * inv_bw2)
        density += (kernel * chunk_weights).sum(axis=0)

    return density


# ---------------------------------------------------------------------------
# Pipeline Steps
# ---------------------------------------------------------------------------

def step1_build_birdflow_prior(output_dir: Path) -> tuple[BirdFlowPrior, KronosSpatialTokenizer, np.ndarray, np.ndarray]:
    """Step 1: Load observations, construct spatial grid tokenizer and BirdFlow prior."""
    print(f"\n{'='*60}")
    print(f"[Step 1] Constructing BirdFlow Prior for 白鹤 ({SPECIES_NAME})")
    print(f"{'='*60}")

    df_comb = pl.read_csv(COMBINED_CSV, try_parse_dates=False)
    print(f"Loaded {df_comb.height} combined records from {COMBINED_CSV.name}")

    # Add ISO week
    if df_comb.schema["datetime"] in (pl.String, pl.Utf8):
        df_comb = df_comb.with_columns(
            pl.col("datetime").str.to_datetime(strict=False).alias("parsed_date")
        )
    else:
        df_comb = df_comb.with_columns(pl.col("datetime").alias("parsed_date"))

    df_comb = df_comb.drop_nulls(["location-long", "location-lat", "parsed_date"])
    df_comb = df_comb.with_columns(
        pl.col("parsed_date").dt.week().alias("iso_week")
    ).with_columns(
        pl.when(pl.col("iso_week") > 52).then(52).otherwise(pl.col("iso_week")).alias("iso_week")
    )

    print(f"Valid records with dates: {df_comb.height}")

    lats = df_comb["location-lat"].to_numpy()
    lons = df_comb["location-long"].to_numpy()

    # Define domain covering all observation and telemetry coordinates
    padding = 1.0
    lat_min = max(-90.0, float(np.min(lats)) - padding)
    lat_max = min(90.0, float(np.max(lats)) + padding)
    lon_min = max(-180.0, float(np.min(lons)) - padding)
    lon_max = min(180.0, float(np.max(lons)) + padding)

    print(f"Geographic domain bounds:")
    print(f"  Lat: [{lat_min:.4f}, {lat_max:.4f}]")
    print(f"  Lon: [{lon_min:.4f}, {lon_max:.4f}]")

    # Grid for KDE
    grid_resolution = 0.25
    grid_lats = np.arange(lat_min, lat_max, grid_resolution)
    grid_lons = np.arange(lon_min, lon_max, grid_resolution)

    # Tokenizer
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

    # Save tokenizer config
    (output_dir / "spatial_tokenizer_config.json").write_text(
        json.dumps(tokenizer_config.__dict__, indent=2), encoding="utf-8"
    )

    # Build weekly S1 abundances
    s1_abundances = {}
    for w in range(1, WEEK_COUNT + 1):
        week_data = df_comb.filter(pl.col("iso_week") == w)
        if week_data.height == 0:
            density = np.ones((len(grid_lats), len(grid_lons)))
        else:
            wlats = week_data["location-lat"].to_numpy()
            wlons = week_data["location-long"].to_numpy()
            weights = np.ones(len(wlats))
            density = gaussian_kde_on_grid(wlats, wlons, weights, grid_lats, grid_lons)

        total = density.sum()
        density = density / total if total > 0 else np.full_like(density, 1.0 / density.size)

        # Project density to S1
        lon_mesh, lat_mesh = np.meshgrid(grid_lons, grid_lats)
        flat_lats, flat_lons, flat_density = lat_mesh.ravel(), lon_mesh.ravel(), density.ravel()

        valid = (flat_density > 0) & (flat_lats >= lat_min) & (flat_lats <= lat_max) & (flat_lons >= lon_min) & (flat_lons <= lon_max)
        s1_vec = np.zeros(S1_VOCABULARY_SIZE, dtype=np.float64)

        if np.any(valid):
            with torch.no_grad():
                coarse_ids, _ = tokenizer.encode_latlon(
                    torch.from_numpy(flat_lats[valid]).float(),
                    torch.from_numpy(flat_lons[valid]).float()
                )
                coarse_ids = coarse_ids.numpy()
            for s1_id, mass in zip(coarse_ids, flat_density[valid]):
                s1_vec[s1_id] += mass

        total_s1 = s1_vec.sum()
        s1_vec = s1_vec / total_s1 if total_s1 > 0 else np.full(S1_VOCABULARY_SIZE, 1.0 / S1_VOCABULARY_SIZE)
        s1_abundances[w] = s1_vec

    # Transitions
    transitions = np.zeros((WEEK_COUNT, S1_VOCABULARY_SIZE, S1_VOCABULARY_SIZE), dtype=np.float64)
    for w in range(1, WEEK_COUNT + 1):
        src = s1_abundances[w]
        dst = s1_abundances[(w % WEEK_COUNT) + 1]
        trans = np.outer(src, dst)
        row_sums = np.maximum(trans.sum(axis=1, keepdims=True), 1e-12)
        transitions[w - 1] = trans / row_sums

    # Apply uniform mixture
    abundance_mat = np.stack([s1_abundances[w] for w in range(1, WEEK_COUNT + 1)], axis=0)
    abundance_mat = (1.0 - UNIFORM_MIXTURE) * abundance_mat + UNIFORM_MIXTURE / S1_VOCABULARY_SIZE
    abundance_mat = abundance_mat / abundance_mat.sum(axis=-1, keepdims=True)

    smoothed_transitions = np.copy(transitions)
    for w in range(WEEK_COUNT):
        sm = (1.0 - UNIFORM_MIXTURE) * transitions[w] + UNIFORM_MIXTURE / S1_VOCABULARY_SIZE
        smoothed_transitions[w] = sm / sm.sum(axis=-1, keepdims=True)

    # Save NPZ
    npz_path = output_dir / "Grus_leucogeranus_birdflow_prior.npz"
    np.savez_compressed(
        str(npz_path),
        species=np.array([SPECIES_NAME]),
        abundance=abundance_mat[np.newaxis, ...].astype(np.float32),
        transitions=smoothed_transitions[np.newaxis, ...].astype(np.float32),
    )

    prior = BirdFlowPrior.from_npz(npz_path)
    print(f"✓ BirdFlow Prior saved: {npz_path.name}")
    return prior, tokenizer, grid_lats, grid_lons


def step2_regularize_tracking_data(tokenizer: KronosSpatialTokenizer) -> pl.DataFrame:
    """Step 2: Load the 7 tracked cranes, regularize to weekly observations, encode S1/S2."""
    print(f"\n{'='*60}")
    print(f"[Step 2] Regularizing & Tokenizing 7 Tracked Siberian Cranes")
    print(f"{'='*60}")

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
    print(f"Tracked birds ({len(birds)}): {birds}")

    # Select 1 observation per bird per ISO week (closest to midpoint)
    weekly_records = []
    for bird in birds:
        bird_df = df_sc.filter(pl.col("individual-local-identifier") == bird)
        weeks = sorted(bird_df["iso_week"].unique().to_list())
        for w in weeks:
            w_df = bird_df.filter(pl.col("iso_week") == w)
            med_idx = w_df.height // 2
            row = w_df.sort("parsed_date").to_dicts()[med_idx]
            weekly_records.append(row)

    weekly_df = pl.DataFrame(weekly_records)
    weekly_df = weekly_df.sort(["individual-local-identifier", "parsed_date"])

    # Encode coordinates into S1 (coarse) and S2 (fine)
    lats = torch.from_numpy(np.ascontiguousarray(weekly_df["location-lat"].to_numpy())).float()
    lons = torch.from_numpy(np.ascontiguousarray(weekly_df["location-long"].to_numpy())).float()

    with torch.no_grad():
        coarse_ids, fine_ids = tokenizer.encode_latlon(lats, lons)

    weekly_df = weekly_df.with_columns(
        pl.Series("spatial_coarse_id", coarse_ids.numpy()),
        pl.Series("spatial_fine_id", fine_ids.numpy()),
    )

    print(f"Regularized to {weekly_df.height} weekly tracking points across {len(birds)} individuals.")
    return weekly_df


def step3_predict_and_evaluate(
    weekly_df: pl.DataFrame,
    prior: BirdFlowPrior,
    tokenizer: KronosSpatialTokenizer,
    output_dir: Path,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Step 3: Perform autoregressive BirdFlow rollout trajectory prediction & evaluation."""
    print(f"\n{'='*60}")
    print(f"[Step 3] Running Trajectory Prediction & Rollout for 白鹤")
    print(f"{'='*60}")

    birds = weekly_df["individual-local-identifier"].unique().to_list()
    prediction_records = []
    bird_summaries = []

    num_rollout_samples = 50
    rng = np.random.default_axis_random_number_generator = np.random.default_rng(42)

    for bird_id in birds:
        bird_track = weekly_df.filter(pl.col("individual-local-identifier") == bird_id).sort("parsed_date")

        if bird_track.height < 5:
            print(f"Skipping {bird_id}: insufficient weekly points ({bird_track.height})")
            continue

        print(f"\nPredicting migration trajectory for: {bird_id}")
        print(f"  Track duration: {bird_track['parsed_date'].min()} to {bird_track['parsed_date'].max()} ({bird_track.height} weeks)")

        # Start from week 0 (autumn start)
        start_row = bird_track.to_dicts()[0]
        start_lat = start_row["location-lat"]
        start_lon = start_row["location-long"]
        start_week = start_row["iso_week"]
        start_s1 = start_row["spatial_coarse_id"]

        # Track actual positions
        actual_weeks = bird_track["iso_week"].to_list()
        actual_lats = bird_track["location-lat"].to_list()
        actual_lons = bird_track["location-long"].to_list()
        actual_dates = bird_track["parsed_date"].to_list()
        actual_s1s = bird_track["spatial_coarse_id"].to_list()

        # Rollout predictions using BirdFlow transitions
        # Perform Monte Carlo sampling across num_rollout_samples
        sampled_trajectories = []  # shape: [num_samples, T]

        for s in range(num_rollout_samples):
            curr_s1 = int(start_s1)
            traj = [curr_s1]
            for step_i in range(1, len(actual_weeks)):
                w_curr = actual_weeks[step_i - 1]
                w_next = actual_weeks[step_i]

                # Transition probabilities P(s1_next | s1_curr, w_curr)
                w_idx = (w_curr - 1) % WEEK_COUNT
                trans_probs = np.asarray(prior.transitions[0, w_idx, curr_s1].numpy()).flatten()
                trans_probs = trans_probs / np.maximum(trans_probs.sum(), 1e-12)

                # Sample next S1
                next_s1 = int(rng.choice(S1_VOCABULARY_SIZE, p=trans_probs))
                traj.append(next_s1)
                curr_s1 = next_s1

            sampled_trajectories.append(traj)

        sampled_trajectories = np.array(sampled_trajectories, dtype=np.int64)  # [num_samples, T]

        # Decode predicted S1 tokens back to Lat/Lon cell centers
        # For S1 center decoding:
        coarse_tensor = torch.from_numpy(sampled_trajectories).long()
        fine_tensor = torch.full_like(coarse_tensor, 8)  # center fine cell (8,8) -> S2=136
        with torch.no_grad():
            pred_lats, pred_lons = tokenizer.decode_latlon(coarse_tensor, fine_tensor)
            pred_lats = pred_lats.numpy()
            pred_lons = pred_lons.numpy()

        # Calculate mean predicted lat/lon across samples
        mean_pred_lats = pred_lats.mean(axis=0)
        mean_pred_lons = pred_lons.mean(axis=0)

        # Compute errors per week step
        step_errors_km = []
        for t_idx in range(len(actual_weeks)):
            gt_lat = actual_lats[t_idx]
            gt_lon = actual_lons[t_idx]

            # Sample-wise error
            sample_dists = haversine_distance_km(pred_lats[:, t_idx], pred_lons[:, t_idx], gt_lat, gt_lon)
            mean_err = float(sample_dists.mean())
            step_errors_km.append(mean_err)

            # Record detailed prediction row
            prediction_records.append({
                "individual_id": bird_id,
                "week_index": t_idx + 1,
                "iso_week": actual_weeks[t_idx],
                "date": str(actual_dates[t_idx]),
                "gt_latitude": gt_lat,
                "gt_longitude": gt_lon,
                "gt_s1": actual_s1s[t_idx],
                "pred_latitude": float(mean_pred_lats[t_idx]),
                "pred_longitude": float(mean_pred_lons[t_idx]),
                "error_km": mean_err,
                "min_sample_error_km": float(sample_dists.min()),
                "max_sample_error_km": float(sample_dists.max()),
            })

        mean_bird_err = float(np.mean(step_errors_km))
        median_bird_err = float(np.median(step_errors_km))
        final_dest_err = float(step_errors_km[-1])

        print(f"  ✓ Prediction completed:")
        print(f"    - Mean Great-Circle Error:   {mean_bird_err:.2f} km")
        print(f"    - Median Great-Circle Error: {median_bird_err:.2f} km")
        print(f"    - Final Step Error:          {final_dest_err:.2f} km")

        bird_summaries.append({
            "bird_id": bird_id,
            "weeks_count": len(actual_weeks),
            "mean_error_km": mean_bird_err,
            "median_error_km": median_bird_err,
            "final_error_km": final_dest_err,
        })

    pred_df = pl.DataFrame(prediction_records)

    overall_mean_error = float(pred_df["error_km"].mean())
    overall_median_error = float(pred_df["error_km"].median())

    summary = {
        "species": SPECIES_NAME,
        "species_chinese": SPECIES_CHINESE,
        "birds_evaluated": len(bird_summaries),
        "total_prediction_steps": pred_df.height,
        "overall_mean_error_km": overall_mean_error,
        "overall_median_error_km": overall_median_error,
        "per_bird_summary": bird_summaries,
    }

    # Save prediction CSV
    pred_csv_path = (output_dir / "grus_leucogeranus_trajectory_predictions.csv").resolve()
    pred_df.write_csv(str(pred_csv_path))
    print(f"  ✓ Saved predictions CSV to: {pred_csv_path}")

    # Save summary JSON
    summary_path = (output_dir / "grus_leucogeranus_prediction_summary.json").resolve()
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✓ Saved summary JSON to: {summary_path}")

    print(f"\n{'='*60}")
    print(f"Overall Prediction Performance for 白鹤:")
    print(f"  - Evaluated Birds:       {len(bird_summaries)}")
    print(f"  - Total Weekly Steps:    {pred_df.height}")
    print(f"  - Overall Mean Error:    {overall_mean_error:.2f} km")
    print(f"  - Overall Median Error:  {overall_median_error:.2f} km")
    print(f"  - Artifacts saved to:    {output_dir}")
    print(f"{'='*60}")

    return pred_df, summary


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("白鹤 (Grus leucogeranus) 完整迁徙预测与推演管线")
    print("Combined Observations + Satellite Telemetry -> BirdFlow Prediction")
    print("=" * 60)

    # Step 1: BirdFlow Prior
    prior, tokenizer, grid_lats, grid_lons = step1_build_birdflow_prior(output_dir)

    # Step 2: Regularize Tracking
    weekly_df = step2_regularize_tracking_data(tokenizer)

    # Step 3: Predict & Evaluate
    pred_df, summary = step3_predict_and_evaluate(weekly_df, prior, tokenizer, output_dir)

    print("\n✓ 完整预测任务处理完成！")


if __name__ == "__main__":
    main()
