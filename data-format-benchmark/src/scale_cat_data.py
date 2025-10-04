"""
Scale catastrophe model data to large sizes for benchmarking.
Takes an existing CSV file and duplicates it until reaching target size (~5GB).
"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import time
import argparse
import csv
from pathlib import Path
from typing import Dict, Any


def print_header(title: str, width: int = 60, char: str = "=") -> None:
    """Print a formatted header."""
    print(f"\n{char * width}")
    print(f"{title:^{width}}")
    print(f"{char * width}")


def get_file_size_mb(filepath: str) -> float:
    """Get file size in MB."""
    return Path(filepath).stat().st_size / (1024**2)


def duplicate_csv_to_target_size(
    input_csv: str,
    output_csv: str,
    target_size_gb: float = 5.0,
    chunk_size: int = 100000,
) -> Dict[str, Any]:
    """
    Duplicate CSV data until reaching target size.

    Args:
        input_csv: Source CSV file
        output_csv: Output CSV file
        target_size_gb: Target file size in GB
        chunk_size: Rows to process at once

    Returns:
        Statistics about the scaling process
    """
    print_header("SCALING CSV DATA")

    # Check input file
    if not Path(input_csv).exists():
        raise FileNotFoundError(f"Input file not found: {input_csv}")

    input_size_mb = get_file_size_mb(input_csv)
    target_size_mb = target_size_gb * 1024  # Convert GB to MB

    print("Configuration:")
    print(f"  Input file: {input_csv}")
    print(f"  Output file: {output_csv}")
    print(f"  Input size: {input_size_mb:.1f} MB")
    print(f"  Target size: {target_size_mb:.1f} MB ({target_size_gb:.1f} GB)")
    print(f"  Chunk size: {chunk_size:,} rows")

    # Calculate how many times to duplicate
    duplication_factor = int(target_size_mb / input_size_mb) + 1
    print(f"  Estimated duplications needed: {duplication_factor}")

    # Read the original data to get structure and count
    original_df = pd.read_csv(input_csv)
    original_rows = len(original_df)
    original_cols = len(original_df.columns)

    print(f"  Original records: {original_rows:,}")
    print(f"  Columns: {original_cols}")
    print("  Sample data:")
    print(f"    {original_df.head(3).to_string(index=False)}")

    # Start scaling process
    print(f"\nScaling data (streaming to {output_csv})...")
    start_time = time.time()

    total_records_written = 0
    current_size_mb = 0.0
    duplication_count = 0

    # Open output file for writing
    with open(output_csv, "w", newline="") as outfile:
        writer = csv.writer(outfile)

        # Write header
        writer.writerow(original_df.columns.tolist())

        # Keep duplicating until we reach target size
        while current_size_mb < target_size_mb:
            duplication_count += 1
            chunk_records = 0

            print(f"  Duplication {duplication_count}: ", end="", flush=True)

            # Process original data in chunks to manage memory
            for chunk_df in pd.read_csv(input_csv, chunksize=chunk_size):
                if "simulation" in chunk_df.columns:
                    max_sim = chunk_df["simulation"].max()
                    sim_offset = (duplication_count - 1) * max_sim
                    chunk_df["simulation"] = chunk_df["simulation"] + sim_offset

                # Write chunk to output
                for _, row in chunk_df.iterrows():
                    writer.writerow(row.tolist())
                    chunk_records += 1
                    total_records_written += 1

            current_size_mb = get_file_size_mb(output_csv)
            print(
                f"{chunk_records:,} records added, file size: {current_size_mb:.1f} MB"
            )

    scaling_time = time.time() - start_time
    final_size_mb = get_file_size_mb(output_csv)
    final_size_gb = final_size_mb / 1024

    print("\nScaling complete!")
    print(f"  Final size: {final_size_mb:.1f} MB ({final_size_gb:.2f} GB)")
    print(f"  Total records: {total_records_written:,}")
    print(f"  Duplications: {duplication_count}")
    print(f"  Scaling time: {scaling_time:.1f}s")
    print(f"  Write rate: {total_records_written / scaling_time:,.0f} records/second")

    return {
        "input_size_mb": input_size_mb,
        "output_size_mb": final_size_mb,
        "output_size_gb": final_size_gb,
        "total_records": total_records_written,
        "duplications": duplication_count,
        "scaling_time": scaling_time,
        "size_multiplier": final_size_mb / input_size_mb,
    }


def convert_to_parquet_formats(
    csv_file: str, output_base: str, chunk_size: int = 200000
) -> None:
    """
    Convert large CSV to Parquet formats using efficient PyArrow streaming.

    Args:
        csv_file: Source CSV file
        output_base: Base name for output files
        chunk_size: Rows per chunk for processing
    """
    print_header("CONVERTING TO PARQUET FORMATS")

    print(f"Converting {csv_file} to Parquet formats...")
    csv_size_mb = get_file_size_mb(csv_file)
    print(f"Source CSV size: {csv_size_mb:.1f} MB")
    print(f"Using chunk size: {chunk_size:,} rows")

    parquet_files = {
        "snappy": f"{output_base}_snappy.parquet",
        "gzip": f"{output_base}_gzip.parquet",
    }

    file_info = []

    # Add CSV info
    file_info.append(
        {
            "format": "CSV",
            "filename": csv_file,
            "size_mb": csv_size_mb,
            "conversion_time": 0,
        }
    )

    # Convert to each Parquet format using PyArrow for efficiency
    for compression, parquet_file in parquet_files.items():
        print(f"\nConverting to Parquet ({compression.upper()})...")
        start_time = time.time()

        # Remove existing file if it exists
        if Path(parquet_file).exists():
            Path(parquet_file).unlink()
            print(f"  Removed existing {parquet_file}")

        total_rows = 0
        chunk_count = 0
        writer = None

        try:
            # Process in chunks using PyArrow for efficient streaming
            for chunk_df in pd.read_csv(csv_file, chunksize=chunk_size):
                chunk_count += 1
                chunk_rows = len(chunk_df)
                total_rows += chunk_rows

                # Convert to PyArrow table
                table = pa.Table.from_pandas(chunk_df)

                if writer is None:
                    # Create writer with first chunk
                    writer = pq.ParquetWriter(parquet_file, table.schema, compression=compression)
                    print(f"  Chunk {chunk_count}: Created file with {chunk_rows:,} rows")
                else:
                    print(f"  Chunk {chunk_count}: Added {chunk_rows:,} rows, total: {total_rows:,}")

                # Write chunk
                writer.write_table(table)

        except Exception as e:
            print(f"  Error during conversion: {e}")
        finally:
            if writer:
                writer.close()

        conversion_time = time.time() - start_time

        if Path(parquet_file).exists():
            parquet_size_mb = get_file_size_mb(parquet_file)
            compression_ratio = csv_size_mb / parquet_size_mb

            file_info.append(
                {
                    "format": f"Parquet ({compression.upper()})",
                    "filename": parquet_file,
                    "size_mb": parquet_size_mb,
                    "conversion_time": conversion_time,
                }
            )

            print(f"  Completed: {parquet_size_mb:.1f} MB in {conversion_time:.1f}s")
            print(f"  Compression ratio: {compression_ratio:.1f}x smaller than CSV")
            print(f"  Total rows processed: {total_rows:,}")
        else:
            print(f"  Failed to create {parquet_file}")

    # Print summary table
    print("\nConversion Summary:")
    print(f"{'Format':<20} {'Size (MB)':<12} {'Time (s)':<12} {'Compression':<12}")
    print("-" * 60)

    csv_size = file_info[0]["size_mb"]
    for info in file_info:
        if info["format"] == "CSV":
            compression_str = "1.0x"
        else:
            compression_str = f"{csv_size / info['size_mb']:.1f}x"

        print(
            f"{info['format']:<20} {info['size_mb']:<12.1f} {info['conversion_time']:<12.1f} {compression_str:<12}"
        )


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Scale catastrophe model data to large sizes"
    )

    parser.add_argument("input_csv", help="Input CSV file to scale up")
    parser.add_argument(
        "--output",
        type=str,
        default="cat_results_max",
        help="Output filename base (default: cat_results_max)",
    )

    parser.add_argument(
        "--target-size",
        type=float,
        default=5.0,
        help="Target file size in GB (default: 5.0)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
        help="Rows per processing chunk (default: 100000)",
    )

    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Generate CSV only, skip Parquet conversion",
    )
    parser.add_argument(
        "--parquet-chunk-size",
        type=int,
        default=200000,
        help="Chunk size for Parquet conversion (default: 200000)",
    )

    args = parser.parse_args()

    # Scale the CSV data
    output_csv = f"{args.output}.csv"

    print("CATASTROPHE DATA SCALER")
    print(f"Input: {args.input_csv}")
    print(f"Output base: {args.output}")
    print(f"Target size: {args.target_size} GB")

    try:
        stats = duplicate_csv_to_target_size(
            input_csv=args.input_csv,
            output_csv=output_csv,
            target_size_gb=args.target_size,
            chunk_size=args.chunk_size,
        )

        # Convert to Parquet formats unless --csv-only is specified
        if not args.csv_only:
            convert_to_parquet_formats(
                csv_file=output_csv,
                output_base=args.output,
                chunk_size=args.parquet_chunk_size,
            )

        print_header("SCALING COMPLETE")
        print(f"Original size: {stats['input_size_mb']:.1f} MB")
        print(
            f"Scaled size: {stats['output_size_mb']:.1f} MB ({stats['output_size_gb']:.2f} GB)"
        )
        print(f"Size multiplier: {stats['size_multiplier']:.1f}x")
        print(f"Total records: {stats['total_records']:,}")
        print("Files created:")
        print(f"  {output_csv}")
        if not args.csv_only:
            print(f"  {args.output}_snappy.parquet")
            print(f"  {args.output}_gzip.parquet")

    except Exception as e:
        print(f"\nError: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
