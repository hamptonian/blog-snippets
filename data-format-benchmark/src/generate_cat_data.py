"""
Catastrophe model data generator for benchmarking.
Generates realistic hurricane model output data with configurable scale.

Two-stage approach:
1. Generate event catalog with policy exposures
2. Sample events for each simulation and stream results
"""

import numpy as np
import pandas as pd
import time
import argparse
import csv
from typing import Tuple, Dict, Any, List
from pathlib import Path


def print_header(title: str, width: int = 60, char: str = "=") -> None:
    print(f"\n{char * width}")
    print(f"{title:^{width}}")
    print(f"{char * width}")


def generate_event_catalog(
    n_events: int = 10000, n_policies: int = 20000, seed: int = 42
) -> Dict[int, List[Tuple[int, float]]]:
    print_header("STAGE 1: GENERATING EVENT CATALOG")

    print("Configuration:")
    print(f"  Events: {n_events:,}")
    print(f"  Policies: {n_policies:,}")
    print(f"  Random seed: {seed}")

    np.random.seed(seed)

    print("\nCreating policy-to-event exposures...")

    event_catalog = {}
    total_exposures = 0

    # Generate geographic clustering - policies exposed to nearby events
    for policy_id in range(1, n_policies + 1):
        if policy_id % 5000 == 0:
            print(f"  Processing policy {policy_id:,}/{n_policies:,}")

        # Each policy is exposed to 1-5 events (geographic clustering)
        n_exposed_events = np.random.randint(1, 6)

        # Pick a random "center" event for this policy
        center_event = np.random.randint(1, n_events + 1)

        # Pick nearby events (within some radius)
        event_radius = min(n_events // 10, 500)  # Max 500 event radius

        exposed_events = []
        for _ in range(n_exposed_events):
            # Pick event near the center (normal distribution around center)
            event_offset = np.clip(
                np.random.normal(0, event_radius / 3), -
                event_radius, event_radius
            ).astype(int)
            event_id = np.clip(center_event + event_offset, 1, n_events)
            exposed_events.append(event_id)

        # Remove duplicates
        exposed_events = list(set(exposed_events))

        # For each exposed event, calculate maximum possible loss
        for event_id in exposed_events:
            # Log-normal distribution for maximum loss potential
            max_loss = np.random.lognormal(mean=9, sigma=1.5)
            max_loss = np.clip(max_loss, 10000, 50_000_000)  # $10K to $50M

            # Add to event catalog
            if event_id not in event_catalog:
                event_catalog[event_id] = []

            event_catalog[event_id].append((policy_id, max_loss))
            total_exposures += 1

    print("\nEvent Catalog Summary:")
    print(f"  Total exposures: {total_exposures:,}")
    print(f"  Events with exposures: {len(event_catalog):,}")
    print(f"  Average policies per event: {
          total_exposures / len(event_catalog):.1f}")

    # Show sample of largest events
    event_sizes = [(eid, len(exposures))
                   for eid, exposures in event_catalog.items()]
    event_sizes.sort(key=lambda x: x[1], reverse=True)

    print("  Largest events by exposure count:")
    for i, (event_id, count) in enumerate(event_sizes[:5]):
        total_exposure = sum(loss for _, loss in event_catalog[event_id])
        print(
            f"    Event {event_id}: {count:,} policies, ${
                total_exposure:,.0f} total exposure"
        )

    return event_catalog


def generate_simulation_losses(
    event_catalog: Dict[int, List[Tuple[int, float]]],
    n_simulations: int,
    output_base: str,
    chunk_size: int = 50000,
    events_per_sim_range: Tuple[int, int] = (1, 10),
) -> Dict[str, Any]:
    print_header("STAGE 2: GENERATING SIMULATION LOSSES")

    print("Configuration:")
    print(f"  Simulations: {n_simulations:,}")
    print(
        f"  Events per simulation: {
            events_per_sim_range[0]}-{events_per_sim_range[1]}"
    )
    print(f"  Chunk size: {chunk_size:,}")
    print(f"  Available events: {len(event_catalog):,}")

    # Statistics tracking
    total_records = 0
    total_loss = 0.0
    max_loss = 0.0
    unique_policies = set()
    unique_events_hit = set()

    csv_file = f"{output_base}.csv"
    available_events = list(event_catalog.keys())

    print(f"\nGenerating simulation losses (streaming to {csv_file})...")
    start_time = time.time()

    with open(csv_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["event_id", "simulation", "policy_id", "loss"])

        # Process simulations in chunks
        for chunk_start in range(1, n_simulations + 1, chunk_size):
            chunk_end = min(chunk_start + chunk_size - 1, n_simulations)
            chunk_records = 0

            for sim in range(chunk_start, chunk_end + 1):
                if sim % 10000 == 0:
                    progress = (sim / n_simulations) * 100
                    print(
                        f"  Progress: {
                            sim:,}/{n_simulations:,} ({progress:.1f}%) - {total_records:,} records"
                    )

                # Randomly select 1-10 events for this simulation
                n_events = np.random.randint(
                    events_per_sim_range[0], events_per_sim_range[1] + 1
                )
                sim_events = np.random.choice(
                    available_events, n_events, replace=False)

                # For each event in this simulation
                for event_id in sim_events:
                    exposures = event_catalog[event_id]

                    # Not all exposed policies will have losses (50-90% hit rate)
                    hit_rate = np.random.uniform(0.5, 0.9)
                    n_losses = max(1, int(len(exposures) * hit_rate))

                    # Randomly select which policies have losses
                    loss_exposures = np.random.choice(
                        len(exposures), n_losses, replace=False
                    )

                    # Generate actual losses (percentage of maximum exposure)
                    for idx in loss_exposures:
                        policy_id, max_loss = exposures[idx]

                        # Actual loss is 10-100% of maximum exposure
                        loss_factor = np.random.uniform(0.1, 1.0)
                        actual_loss = max_loss * loss_factor

                        # Add some randomness to make it more realistic
                        # +/- variability
                        actual_loss *= np.random.lognormal(0, 0.2)
                        actual_loss = max(1000, actual_loss)

                        # Write record
                        writer.writerow(
                            [event_id, sim, policy_id, actual_loss])

                        # Update statistics
                        total_records += 1
                        chunk_records += 1
                        total_loss += actual_loss
                        max_loss = max(max_loss, actual_loss)
                        unique_policies.add(policy_id)
                        unique_events_hit.add(event_id)

            # Print chunk completion
            if chunk_end != n_simulations:
                print(
                    f"    Chunk {
                        chunk_start:,}-{chunk_end:,}: {chunk_records:,} records written"
                )

    generation_time = time.time() - start_time

    print(f"\nGenerated {total_records:,} loss records in {
          generation_time:.1f}s")
    print(
        f"Average generation rate: {
            total_records/generation_time:,.0f} records/second"
    )

    # Calculate statistics
    avg_loss = total_loss / total_records if total_records > 0 else 0

    stats = {
        "total_records": total_records,
        "unique_simulations": n_simulations,
        "unique_policies": len(unique_policies),
        "unique_events": len(unique_events_hit),
        "total_loss": total_loss,
        "avg_loss": avg_loss,
        "max_loss": max_loss,
        "generation_time": generation_time,
    }

    # Print summary statistics
    print("\nDataset Summary:")
    print(f"  Total records: {stats['total_records']:,}")
    print(f"  Unique simulations: {stats['unique_simulations']:,}")
    print(f"  Unique policies with losses: {stats['unique_policies']:,}")
    print(f"  Unique events with losses: {stats['unique_events']:,}")
    print(f"  Total loss amount: ${stats['total_loss']:,.0f}")
    print(f"  Average loss per record: ${stats['avg_loss']:,.0f}")
    print(f"  Max single loss: ${stats['max_loss']:,.0f}")
    print(
        f"  Average records per simulation: {
            stats['total_records'] / n_simulations:.1f}"
    )

    return stats


def convert_csv_to_parquet(
    csv_file: str, output_base: str, chunk_size: int = 100000
) -> None:
    """Convert CSV to Parquet formats using chunked processing."""
    print_header("CONVERTING TO PARQUET FORMATS")

    print(f"Converting {csv_file} to Parquet formats...")
    print(f"Using chunk size: {chunk_size:,} rows")

    parquet_files = {
        "snappy": f"{output_base}_snappy.parquet",
        "gzip": f"{output_base}_gzip.parquet",
    }

    file_info = []

    # Get CSV file size for reference
    csv_size = Path(csv_file).stat().st_size / (1024**2)
    file_info.append(
        {
            "format": "CSV",
            "filename": csv_file,
            "size_mb": csv_size,
            "save_time": 0,  # Already saved
        }
    )

    for compression, parquet_file in parquet_files.items():
        print(f"\nConverting to Parquet ({compression.upper()})...")

        start_time = time.time()
        first_chunk = True

        # Process CSV in chunks and write to Parquet
        for chunk_df in pd.read_csv(csv_file, chunksize=chunk_size):
            if first_chunk:
                # Create new file with first chunk
                chunk_df.to_parquet(parquet_file, index=False,
                                    compression=compression)
                first_chunk = False
                print(
                    f"  Created {parquet_file} with first chunk ({
                        len(chunk_df):,} rows)"
                )
            else:
                # Append subsequent chunks
                existing_df = pd.read_parquet(parquet_file)
                combined_df = pd.concat(
                    [existing_df, chunk_df], ignore_index=True)
                combined_df.to_parquet(
                    parquet_file, index=False, compression=compression
                )
                print(
                    f"  Appended chunk ({len(
                        chunk_df):,} rows) - total: {len(combined_df):,}"
                )

        save_time = time.time() - start_time
        file_size = Path(parquet_file).stat().st_size / (1024**2)

        file_info.append(
            {
                "format": f"Parquet ({compression.upper()})",
                "filename": parquet_file,
                "size_mb": file_size,
                "save_time": save_time,
            }
        )

        print(f"  Completed: {file_size:.1f} MB in {save_time:.2f}s")

    # Print summary table
    print("\nFile Summary:")
    print(f"{'Format':<20} {'Size (MB)':<12} {'Save Time (s)':<15}")
    print("-" * 50)
    for info in file_info:
        print(
            f"{info['format']:<20} {info['size_mb']:<12.1f} {
                info['save_time']:<15.2f}"
        )


def get_scale_presets() -> dict:
    """Get predefined scale presets for different use cases."""
    return {
        "tiny": {
            "n_simulations": 100,
            "n_policies": 1000,
            "n_events": 5000,
            "events_per_sim": (1, 3),
        },
        "small": {
            "n_simulations": 1000,
            "n_policies": 5000,
            "n_events": 10000,
            "events_per_sim": (1, 5),
        },
        "medium": {
            "n_simulations": 10000,
            "n_policies": 10000,
            "n_events": 15000,
            "events_per_sim": (1, 8),
        },
        "large": {
            "n_simulations": 100000,
            "n_policies": 20000,
            "n_events": 25000,
            "events_per_sim": (1, 10),
        },
        "xlarge": {
            "n_simulations": 1000000,
            "n_policies": 30000,
            "n_events": 50000,
            "events_per_sim": (1, 10),
        },
    }


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Generate catastrophe model data for benchmarking"
    )

    # Scale presets
    presets = get_scale_presets()
    parser.add_argument(
        "--preset", choices=presets.keys(), help="Use predefined scale preset"
    )

    # Custom parameters
    parser.add_argument(
        "--simulations",
        type=int,
        default=1000,
        help="Number of simulations (default: 1000)",
    )
    parser.add_argument(
        "--policies", type=int, default=5000, help="Number of policies (default: 5000)"
    )
    parser.add_argument(
        "--events", type=int, default=10000, help="Number of events (default: 10000)"
    )
    parser.add_argument(
        "--events-per-sim",
        type=int,
        nargs=2,
        default=[1, 5],
        help="Min and max events per simulation (default: 1 5)",
    )

    # Performance options
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50000,
        help="Number of simulations per chunk (default: 50000)",
    )
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Generate CSV only, skip Parquet conversion",
    )

    # Other options
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cat_results",
        help="Output filename base (default: cat_results)",
    )

    args = parser.parse_args()

    # Use preset if specified, otherwise use individual parameters
    if args.preset:
        params = presets[args.preset]
        n_simulations = params["n_simulations"]
        n_policies = params["n_policies"]
        n_events = params["n_events"]
        events_per_sim = params["events_per_sim"]
        print(f"Using preset: {args.preset}")
    else:
        n_simulations = args.simulations
        n_policies = args.policies
        n_events = args.events
        events_per_sim = tuple(args.events_per_sim)

    # Stage 1: Generate event catalog
    event_catalog = generate_event_catalog(
        n_events=n_events, n_policies=n_policies, seed=args.seed
    )

    # Stage 2: Generate simulation losses
    stats = generate_simulation_losses(
        event_catalog=event_catalog,
        n_simulations=n_simulations,
        output_base=args.output,
        chunk_size=args.chunk_size,
        events_per_sim_range=events_per_sim,
    )

    # Convert to Parquet formats unless --csv-only is specified
    if not args.csv_only:
        convert_csv_to_parquet(f"{args.output}.csv", args.output)

    print("\nData generation complete!")

    # Show available presets for next time
    print("\nAvailable presets:")
    for preset, params in presets.items():
        estimated_records = (
            params["n_simulations"]
            * ((params["events_per_sim"][0] + params["events_per_sim"][1]) / 2)
            * (params["n_policies"] / params["n_events"])
            * 0.7
        )  # rough estimate
        print(
            f"  --preset {preset:<8} : {params['n_simulations']:>7,} sims × {params['n_policies']:>5,} policies × {
                params['n_events']:>5,} events (~{estimated_records:,.0f} records)"
        )


if __name__ == "__main__":
    main()
