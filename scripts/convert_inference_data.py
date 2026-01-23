#!/usr/bin/env python3
"""Convert inference xlsx files to csv format compatible with MigrationGPT v2."""

import pandas as pd
from pathlib import Path


def convert_xlsx_to_csv(xlsx_path: Path, output_dir: Path) -> Path:
    """Convert xlsx file to csv with correct column names.
    
    The xlsx files have the first row as data (no headers).
    Columns appear to be:
    - Col 1: Common name (English)
    - Col 2: Scientific name
    - Col 3: Longitude
    - Col 4: Latitude
    - Col 5: Datetime
    - Col 6: Individual ID
    """
    df = pd.read_excel(xlsx_path, header=None)
    
    # Assign proper column names
    df.columns = [
        "common_name",
        "individual-taxon-canonical-name",
        "location-long",
        "location-lat",
        "datetime",
        "individual-local-identifier",
    ]
    
    # Extract species name from the file
    species_name = xlsx_path.stem
    
    # Create unique bird IDs by combining species and ID
    df["individual-local-identifier"] = (
        species_name + "_" + df["individual-local-identifier"].astype(str)
    )
    
    # Convert datetime to standard format if needed
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    
    # Sort by individual and time
    df = df.sort_values(["individual-local-identifier", "datetime"])
    
    # Output path
    output_path = output_dir / f"{species_name}.csv"
    
    # Save as CSV
    df.to_csv(output_path, index=False)
    
    print(f"Converted: {xlsx_path.name}")
    print(f"  Rows: {len(df):,}")
    print(f"  Individuals: {df['individual-local-identifier'].nunique()}")
    try:
        print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    except Exception:
        print(f"  Date range: (mixed types)")
    print(f"  Saved to: {output_path}")
    print()
    
    return output_path


def main():
    inference_dir = Path("data/inference")
    xlsx_files = list(inference_dir.glob("*.xlsx"))
    
    if not xlsx_files:
        print("No xlsx files found in data/inference/")
        return
    
    print("=" * 60)
    print("Converting Inference Data")
    print("=" * 60)
    print()
    
    for xlsx_file in xlsx_files:
        convert_xlsx_to_csv(xlsx_file, inference_dir)
    
    print("=" * 60)
    print("Conversion Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  Run evaluation:")
    print("    python scripts/evaluate_memory.py \\")
    print("      --model-dir results/v2/final_model \\")
    print("      --data-path data/inference/Ciconia\\ boyciana.csv \\")
    print("      --compute-all")


if __name__ == "__main__":
    main()
