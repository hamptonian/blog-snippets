"""
Comprehensive performance benchmarking for catastrophe model data.
Tests DuckDB, Polars, and Pandas with different loading strategies.
"""

import pandas as pd
import polars as pl
import duckdb
import time
import os
import gc
import psutil
import argparse
from pathlib import Path
from typing import Dict, List, Any, Callable
import warnings

warnings.filterwarnings("ignore")


def print_header(title: str, width: int = 80, char: str = "=") -> None:
    """Print a formatted header."""
    print(f"\n{char * width}")
    print(f"{title:^{width}}")
    print(f"{char * width}")


def print_section(title: str, width: int = 60, char: str = "-") -> None:
    """Print a formatted section header."""
    print(f"\n{title}")
    print(char * width)


def get_memory_usage() -> float:
    """Get current memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def time_and_memory(func: Callable) -> tuple:
    """Time a function and measure memory usage."""
    gc.collect()  # Clean up before measurement
    start_memory = get_memory_usage()
    start_time = time.time()

    result = func()

    end_time = time.time()
    end_memory = get_memory_usage()

    return result, end_time - start_time, end_memory - start_memory


class DataLoader:
    """Abstract base class for data loading strategies
        Used to plug and play different systems and tests """

    def __init__(self, filename: str):
        self.filename = filename
        self.name = "Base"

    def load_and_query(self) -> tuple:
        """Load data and run standard query. Returns (result, load_time, query_time, memory_used)."""
        raise NotImplementedError

    def get_file_info(self) -> dict:
        """Get file information."""
        if not Path(self.filename).exists():
            return {"exists": False}

        file_size = Path(self.filename).stat().st_size / (1024**2)  # MB
        return {
            "exists": True,
            "size_mb": file_size,
            "format": Path(self.filename).suffix[1:],  # Remove dot
        }


class DuckDBStreamingLoader(DataLoader):
    """DuckDB with streaming (default behavior)."""

    def __init__(self, filename: str):
        super().__init__(filename)
        self.name = "DuckDB Streaming"

    def load_and_query(self) -> tuple:
        def load_func():
            return duckdb.connect()  # No actual loading, just connection

        def query_func(conn):
            return conn.execute(
                f"""
                SELECT simulation, SUM(loss) as total_loss, COUNT(*) as claim_count
                FROM '{self.filename}'
                GROUP BY simulation
                ORDER BY simulation
            """
            ).df()

        # DuckDB doesn't really "load" - it's always streaming
        conn, load_time, load_memory = time_and_memory(load_func)
        result, query_time, query_memory = time_and_memory(
            lambda: query_func(conn))

        return result, load_time, query_time, load_memory + query_memory


class PolarsLazyLoader(DataLoader):
    """Polars with lazy evaluation using scan_csv and scan_parquet."""

    def __init__(self, filename: str):
        super().__init__(filename)
        self.name = "Polars Lazy"

    def load_and_query(self) -> tuple:
        def load_func():
            if self.filename.endswith(".csv"):
                return pl.scan_csv(self.filename)
            else:
                return pl.scan_parquet(self.filename)

        def query_func(lf):
            return (
                lf.group_by("simulation")
                .agg(
                    [
                        pl.col("loss").sum().alias("total_loss"),
                        pl.col("loss").count().alias("claim_count"),
                    ]
                )
                .sort("simulation")
                .collect()
            )

        lazy_frame, load_time, load_memory = time_and_memory(load_func)
        result, query_time, query_memory = time_and_memory(
            lambda: query_func(lazy_frame)
        )

        return result.to_pandas(), load_time, query_time, load_memory + query_memory


class PolarsEagerLoader(DataLoader):
    """Polars with eager evaluation (full load into memory)."""

    def __init__(self, filename: str):
        super().__init__(filename)
        self.name = "Polars Eager"

    def load_and_query(self) -> tuple:
        def load_func():
            if self.filename.endswith(".csv"):
                return pl.read_csv(self.filename)
            else:
                return pl.read_parquet(self.filename)

        def query_func(df):
            return (
                df.group_by("simulation")
                .agg(
                    [
                        pl.col("loss").sum().alias("total_loss"),
                        pl.col("loss").count().alias("claim_count"),
                    ]
                )
                .sort("simulation")
            )

        df, load_time, load_memory = time_and_memory(load_func)
        result, query_time, query_memory = time_and_memory(
            lambda: query_func(df))

        return result.to_pandas(), load_time, query_time, load_memory + query_memory


class PandasLoader(DataLoader):
    """Standard Pandas loading."""

    def __init__(self, filename: str):
        super().__init__(filename)
        self.name = "Pandas"

    def load_and_query(self) -> tuple:
        def load_func():
            if self.filename.endswith(".csv"):
                return pd.read_csv(self.filename)
            else:
                return pd.read_parquet(self.filename)

        def query_func(df):
            result = (
                df.groupby("simulation").agg(
                    {"loss": ["sum", "count"]}).reset_index()
            )
            # Flatten multi-level columns
            result.columns = ["simulation", "total_loss", "claim_count"]
            return result

        df, load_time, load_memory = time_and_memory(load_func)
        result, query_time, query_memory = time_and_memory(
            lambda: query_func(df))

        return result, load_time, query_time, load_memory + query_memory


def verify_results(results: List[pd.DataFrame]) -> bool:
    """Verify that all results are equivalent."""
    if not results:
        return True

    reference = results[0].sort_values(
        by=results[0].columns[0]).reset_index(drop=True)

    for i, result in enumerate(results[1:], 1):
        # Normalize column names and structure
        test_result = result.copy()

        # Ensure consistent column names
        if len(test_result.columns) == 3:
            test_result.columns = ["simulation", "total_loss", "claim_count"]

        test_result = test_result.sort_values(
            "simulation").reset_index(drop=True)

        # Compare shapes first
        if test_result.shape != reference.shape:
            print(
                f"  Result {i}: Shape mismatch {
                    test_result.shape} vs {reference.shape}"
            )
            return False

        # Compare values with tolerance for floating point
        try:
            if not test_result["simulation"].equals(reference["simulation"]):
                print(f"  Result {i}: Simulation values don't match")
                return False

            # Use numpy for better numeric comparison
            import numpy as np

            if not np.allclose(
                test_result["total_loss"], reference["total_loss"], rtol=1e-10
            ):
                print(f"  Result {i}: Total loss values don't match")
                return False

            # For claim count, ensure both are integers for comparison
            ref_counts = reference["claim_count"].astype(int)
            test_counts = test_result["claim_count"].astype(int)
            if not ref_counts.equals(test_counts):
                print(f"  Result {i}: Claim count values don't match")
                return False

        except Exception as e:
            print(f"  Result {i}: Comparison error - {e}")
            return False

    return True


def run_comprehensive_benchmark(files: List[str]) -> Dict[str, Any]:
    """Run comprehensive benchmarks on all files."""
    print_header("COMPREHENSIVE PERFORMANCE BENCHMARK")

    all_results = {}

    for filename in files:
        if not Path(filename).exists():
            print(f"File not found: {filename}")
            continue

        print_section(f"Testing: {filename}")

        # Get file info
        file_size = Path(filename).stat().st_size / (1024**2)
        print(f"File size: {file_size:.1f} MB")

        # Define all loaders to test
        loaders = [
            DuckDBStreamingLoader(filename),
            PolarsLazyLoader(filename),
            PolarsEagerLoader(filename),
        ]

        # Only test Pandas on smaller files to avoid memory issues
        if file_size < 10000:  # Less than 10GB
            loaders.append(PandasLoader(filename))
        else:
            print("Skipping Pandas test - file too large (>10000MB)")

        benchmark_results = []
        query_results = []

        for loader in loaders:
            print(f"\nTesting {loader.name}...")

            try:
                result, load_time, query_time, memory_used = loader.load_and_query()

                benchmark_results.append(
                    {
                        "tool": loader.name,
                        "load_time": load_time,
                        "query_time": query_time,
                        "total_time": load_time + query_time,
                        "memory_used": memory_used,
                        "records": len(result),
                    }
                )

                query_results.append(result)

                print(
                    f"  Load: {load_time:.3f}s, Query: {
                        query_time:.3f}s, Memory: {memory_used:.1f}MB"
                )

            except Exception as e:
                print(f"  Error: {e}")
                benchmark_results.append(
                    {
                        "tool": loader.name,
                        "load_time": 999,
                        "query_time": 999,
                        "total_time": 999,
                        "memory_used": 999,
                        "records": 0,
                    }
                )

        # Verify results
        print("\nVerifying results...")
        valid_results = [r for r in query_results if len(r) > 0]
        results_match = verify_results(
            valid_results) if valid_results else False
        print(
            f"Results verification: {
                'PASSED' if results_match else 'FAILED'}"
        )

        all_results[filename] = {
            "file_size_mb": file_size,
            "benchmark_results": benchmark_results,
            "results_verified": results_match,
        }

    return all_results


def print_summary_report(results: Dict[str, Any]) -> None:
    """Print a comprehensive summary report."""
    print_header("BENCHMARK SUMMARY REPORT")

    for filename, file_results in results.items():
        print_section(
            f"File: {filename} ({file_results['file_size_mb']:.1f} MB)")

        # Sort by total time
        benchmark_results = sorted(
            file_results["benchmark_results"], key=lambda x: x["total_time"]
        )

        print(
            f"{'Tool':<20} {'Load (s)':<10} {'Query (s)':<10} {
                'Total (s)':<10} {'Memory (MB)':<12} {'Records':<10}"
        )
        print("-" * 85)

        for result in benchmark_results:
            if result["total_time"] < 999:  # Valid result
                print(
                    f"{result['tool']:<20} {result['load_time']:<10.3f} {
                        result['query_time']:<10.3f} "
                    f"{result['total_time']:<10.3f} {
                        result['memory_used']:<12.1f} {result['records']:<10,}"
                )
            else:
                print(
                    f"{result['tool']:<20} {'ERROR':<10} {'ERROR':<10} {
                        'ERROR':<10} {'ERROR':<12} {'ERROR':<10}"
                )

        print(
            f"\nResults verified: {
                'PASSED' if file_results['results_verified'] else 'FAILED'}"
        )


def find_data_files() -> List[str]:
    """Find available data files for testing."""
    patterns = [
        # Regular size files
        "cat_results.csv",
        "cat_results_snappy.parquet",
        "cat_results_gzip.parquet",
        "cat_results.parquet",
        # Max size files (5GB scaled versions)
        "cat_results_max.csv",
        "cat_results_max_snappy.parquet",
        "cat_results_max_gzip.parquet",
        "cat_results_max.parquet",
    ]

    found_files = []
    for pattern in patterns:
        if Path(pattern).exists():
            found_files.append(pattern)

    return found_files


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Comprehensive data loading and querying benchmark"
    )

    parser.add_argument(
        "--files", nargs="+", help="Specific files to test (default: auto-discover)"
    )
    parser.add_argument(
        "--format",
        choices=["csv", "parquet", "all"],
        default="all",
        help="File formats to test (default: all)",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        choices=[
            "duckdb-stream",
            "polars-lazy",
            "polars-eager",
            "pandas",
        ],
        help="Specific tools to test (default: all available)",
    )

    args = parser.parse_args()

    # Find files to test
    if args.files:
        test_files = args.files
    else:
        test_files = find_data_files()

    if not test_files:
        print("No data files found. Please run generate_cat_data.py first:")
        print("   python generate_cat_data.py --preset small")
        return

    # Filter by format if specified
    if args.format != "all":
        if args.format == "csv":
            test_files = [f for f in test_files if f.endswith(".csv")]
        elif args.format == "parquet":
            test_files = [f for f in test_files if f.endswith(".parquet")]

    print(f"Found {len(test_files)} data files to test:")
    for f in test_files:
        size = Path(f).stat().st_size / (1024**2) if Path(f).exists() else 0
        print(f"   {f} ({size:.1f} MB)")

    # Run benchmarks
    results = run_comprehensive_benchmark(test_files)

    # Print summary
    print_summary_report(results)

if __name__ == "__main__":
    main()
