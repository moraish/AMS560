"""
Data processing script to filter parquet files from data/raw to data/filtered.
Limits each file to 200 rows.
"""

import os
from pathlib import Path
import pandas as pd


def process_parquet_files():
    """
    Read parquet files from data/raw, limit to 200 rows, and write to data/filtered.
    """
    # Define directories
    raw_dir = Path("data/raw")
    filtered_dir = Path("data/filtered")
    
    # Create filtered directory if it doesn't exist
    filtered_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all parquet files from raw directory
    parquet_files = list(raw_dir.glob("*.parquet")) + list(raw_dir.glob("*.parqeut"))  # Handle typo in filename
    
    if not parquet_files:
        print("No parquet files found in data/raw directory.")
        return
    
    print(f"Found {len(parquet_files)} parquet file(s) to process.")
    
    # Process each file
    for file_path in parquet_files:
        try:
            print(f"\nProcessing: {file_path.name}")
            
            # Read the parquet file
            df = pd.read_parquet(file_path)
            
            print(f"  Original rows: {len(df)}")
            
            # Limit to 200 rows
            df_filtered = df.head(200)
            
            print(f"  Filtered rows: {len(df_filtered)}")
            
            # Create output filename (preserve original name)
            output_path = filtered_dir / file_path.name
            
            # Write to filtered directory
            df_filtered.to_parquet(output_path, index=False)
            
            print(f"  Saved to: {output_path}")
            
        except Exception as e:
            print(f"  Error processing {file_path.name}: {str(e)}")
            continue
    
    print("\nProcessing complete!")


if __name__ == "__main__":
    process_parquet_files()
