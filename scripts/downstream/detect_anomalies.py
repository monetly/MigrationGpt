#!/usr/bin/env python3
"""Anomaly detection using perplexity scores.

Evaluates model's ability to distinguish abnormal trajectories
(e.g., affected by weather events) from normal migration patterns.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import seaborn as sns
from scipy import stats


def load_perplexity_data(data_path: str | Path) -> pd.DataFrame:
    """Load perplexity evaluation results."""
    data_path = Path(data_path)

    if data_path.suffix == ".csv":
        return pd.read_csv(data_path)
    elif data_path.suffix == ".parquet":
        return pl.read_parquet(data_path).to_pandas()
    else:
        raise ValueError(f"Unsupported file format: {data_path.suffix}")


def load_anomaly_labels(label_path: str | Path) -> pd.DataFrame:
    """Load anomaly labels for trajectories.

    Expected format:
        bird_id, is_anomaly, anomaly_type (optional)
    """
    label_path = Path(label_path)

    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    labels = pd.read_csv(label_path)

    required_cols = ["bird_id", "is_anomaly"]
    if not all(col in labels.columns for col in required_cols):
        raise ValueError(f"Label file must contain columns: {required_cols}")

    return labels


def detect_anomalies(
    model_dir: str | Path,
    data_path: str | Path,
    label_path: str | Path | None,
    output_dir: str | Path,
):
    """Detect anomalies using perplexity scores.

    Args:
        model_dir: Path to trained model
        data_path: Path to trajectory data
        label_path: Optional path to ground truth anomaly labels
        output_dir: Output directory for results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Anomaly Detection Evaluation ===")

    # Step 1: Compute perplexity if not already done
    ppl_results_path = output_dir / "perplexity_results.csv"

    if not ppl_results_path.exists():
        print("\nComputing perplexity scores...")
        cmd = [
            "python",
            "scripts/evaluate_memory.py",
            "--model-dir",
            str(model_dir),
            "--data-path",
            str(data_path),
            "--output",
            str(ppl_results_path),
            "--no-resample",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print("Error running perplexity evaluation:")
            print(result.stderr)
            return

        print(f"Perplexity results saved to {ppl_results_path}")
    else:
        print(f"Loading existing perplexity results from {ppl_results_path}")

    # Step 2: Load results
    ppl_df = load_perplexity_data(ppl_results_path)

    if "ppl_long" not in ppl_df.columns:
        print("Warning: 'ppl_long' column not found, using first numeric column")
        numeric_cols = ppl_df.select_dtypes(include="number").columns
        ppl_col = numeric_cols[0] if len(numeric_cols) > 0 else None
        if ppl_col is None:
            raise ValueError("No numeric columns found in perplexity results")
    else:
        ppl_col = "ppl_long"

    print(f"\nLoaded perplexity data: {len(ppl_df)} samples")
    print(f"Using perplexity column: {ppl_col}")

    # Step 3: Load labels if provided
    if label_path is not None:
        labels_df = load_anomaly_labels(label_path)
        print(f"Loaded labels: {len(labels_df)} birds")

        # Merge with perplexity data
        merged_df = ppl_df.merge(labels_df, on="bird_id", how="inner")

        if len(merged_df) == 0:
            print("Error: No matching bird_ids between perplexity data and labels")
            return

        print(f"Matched {len(merged_df)} birds with labels")

        # Compute statistics
        normal_ppl = merged_df[~merged_df["is_anomaly"]][ppl_col]
        anomaly_ppl = merged_df[merged_df["is_anomaly"]][ppl_col]

        print("\n=== Statistics ===")
        print(f"Normal trajectories (n={len(normal_ppl)}):")
        print(f"  Mean PPL: {normal_ppl.mean():.2f}")
        print(f"  Median PPL: {normal_ppl.median():.2f}")
        print(f"  Std PPL: {normal_ppl.std():.2f}")

        print(f"\nAnomaly trajectories (n={len(anomaly_ppl)}):")
        print(f"  Mean PPL: {anomaly_ppl.mean():.2f}")
        print(f"  Median PPL: {anomaly_ppl.median():.2f}")
        print(f"  Std PPL: {anomaly_ppl.std():.2f}")

        # Statistical test
        if len(normal_ppl) > 0 and len(anomaly_ppl) > 0:
            t_stat, p_value = stats.ttest_ind(anomaly_ppl, normal_ppl)
            print("\n=== Statistical Test (t-test) ===")
            print(f"t-statistic: {t_stat:.4f}")
            print(f"p-value: {p_value:.4e}")

            if p_value < 0.001:
                print("Result: Highly significant difference (p < 0.001)")
            elif p_value < 0.05:
                print("Result: Significant difference (p < 0.05)")
            else:
                print("Result: No significant difference")

        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Box plot
        ax = axes[0]
        data_to_plot = [normal_ppl.values, anomaly_ppl.values]
        ax.boxplot(data_to_plot, labels=["Normal", "Anomaly"])
        ax.set_ylabel("Perplexity")
        ax.set_title("Perplexity Distribution: Normal vs Anomaly")
        ax.grid(True, alpha=0.3)

        # Violin plot
        ax = axes[1]
        merged_df["category"] = merged_df["is_anomaly"].map(
            {False: "Normal", True: "Anomaly"}
        )
        sns.violinplot(data=merged_df, x="category", y=ppl_col, ax=ax)
        ax.set_ylabel("Perplexity")
        ax.set_title("Perplexity Distribution (Violin Plot)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = output_dir / "anomaly_detection_comparison.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to {plot_path}")

        # Save detailed results
        results_summary = {
            "n_normal": len(normal_ppl),
            "n_anomaly": len(anomaly_ppl),
            "normal_mean_ppl": normal_ppl.mean(),
            "normal_median_ppl": normal_ppl.median(),
            "anomaly_mean_ppl": anomaly_ppl.mean(),
            "anomaly_median_ppl": anomaly_ppl.median(),
            "t_statistic": t_stat
            if len(normal_ppl) > 0 and len(anomaly_ppl) > 0
            else None,
            "p_value": p_value
            if len(normal_ppl) > 0 and len(anomaly_ppl) > 0
            else None,
        }

        summary_df = pd.DataFrame([results_summary])
        summary_path = output_dir / "anomaly_detection_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary saved to {summary_path}")

    else:
        # No labels provided, just show distribution
        print("\n=== Overall Perplexity Distribution ===")
        print(f"Mean PPL: {ppl_df[ppl_col].mean():.2f}")
        print(f"Median PPL: {ppl_df[ppl_col].median():.2f}")
        print(f"Std PPL: {ppl_df[ppl_col].std():.2f}")

        # Identify potential outliers (>2 std from mean)
        mean_ppl = ppl_df[ppl_col].mean()
        std_ppl = ppl_df[ppl_col].std()
        threshold = mean_ppl + 2 * std_ppl

        outliers = ppl_df[ppl_df[ppl_col] > threshold]
        print(f"\nPotential outliers (PPL > {threshold:.2f}): {len(outliers)}")

        if len(outliers) > 0:
            outlier_path = output_dir / "potential_anomalies.csv"
            outliers.to_csv(outlier_path, index=False)
            print(f"Potential anomalies saved to {outlier_path}")

        # Distribution plot
        plt.figure(figsize=(10, 6))
        plt.hist(ppl_df[ppl_col], bins=50, alpha=0.7, edgecolor="black")
        plt.axvline(
            mean_ppl, color="red", linestyle="--", label=f"Mean: {mean_ppl:.2f}"
        )
        plt.axvline(
            threshold,
            color="orange",
            linestyle="--",
            label=f"Outlier threshold: {threshold:.2f}",
        )
        plt.xlabel("Perplexity")
        plt.ylabel("Frequency")
        plt.title("Perplexity Distribution")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plot_path = output_dir / "perplexity_distribution.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved to {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Anomaly detection using perplexity")

    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Path to trained MigrationGPT model",
    )
    parser.add_argument(
        "--data-path", type=str, required=True, help="Path to trajectory data"
    )
    parser.add_argument(
        "--label-path",
        type=str,
        default=None,
        help="Optional path to CSV with anomaly labels (bird_id, is_anomaly)",
    )
    parser.add_argument(
        "--output-dir", type=str, required=True, help="Output directory for results"
    )

    args = parser.parse_args()

    detect_anomalies(
        model_dir=args.model_dir,
        data_path=args.data_path,
        label_path=args.label_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
