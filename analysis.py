"""
Analysis script to read parquet files from data/filtered and display column names.
"""

from pathlib import Path
import pandas as pd


def analyze_filtered_files():
    """
    Read each parquet file from data/filtered and display column names.
    """
    # Define filtered directory
    filtered_dir = Path("data/filtered")
    
    # Check if directory exists
    if not filtered_dir.exists():
        print(f"Directory {filtered_dir} does not exist.")
        print("Please run 01_dataprocessing.py first to create filtered files.")
        return
    
    # Get all parquet files from filtered directory
    parquet_files = list(filtered_dir.glob("*.parquet")) + list(filtered_dir.glob("*.parqeut"))  # Handle typo in filename
    
    if not parquet_files:
        print(f"No parquet files found in {filtered_dir} directory.")
        return
    
    print(f"Found {len(parquet_files)} parquet file(s) to analyze.\n")
    print("=" * 80)
    
    # Process each file
    for file_path in sorted(parquet_files):
        try:
            print(f"\nFile: {file_path.name}")
            print("-" * 80)
            
            # Read the parquet file
            df = pd.read_parquet(file_path)
            
            # Display basic info
            print(f"Number of rows: {len(df)}")
            print(f"Number of columns: {len(df.columns)}")
            print(f"\nColumn names:")
            
            # Display column names
            for i, col_name in enumerate(df.columns, 1):
                print(f"  {i}. {col_name}")
            
            # Display column data types
            print(f"\nColumn data types:")
            for col_name, dtype in df.dtypes.items():
                print(f"  {col_name}: {dtype}")
            
            print("=" * 80)
            
        except Exception as e:
            print(f"Error processing {file_path.name}: {str(e)}")
            print("=" * 80)
            continue
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    analyze_filtered_files()
