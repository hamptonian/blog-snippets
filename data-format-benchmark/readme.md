# Code snippets for parquet, polars, duckdb benchmark

5.0GB csv file with pseudo-monte carlo simulation output
tested in aggregation query against:

- Parquet format
- Polars (Python wrapper), Duckdb and Pandas

# Catastrophe Model Data Performance Benchmark Analysis

## Executive Summary

This analysis compares the performance of 5 different data processing tools (DuckDB Streaming, DuckDB Memory, Polars Lazy, Polars Eager, and Pandas) across 6 different file formats and sizes, ranging from 90MB to 5.3GB.

## Hardware

The hardware used was a 2021 M1 Mac Pro with 16gb memory.

## Important Implementation Notes

### Benchmark Terminology Clarification

After analyzing the benchmark implementation, it's important to clarify what "lazy" vs "eager" actually means in this context:

**Polars Implementation (Correct):**

- **Polars Lazy**: Uses `pl.scan_csv()` - creates a lazy frame that defers execution until `.collect()` is called
- **Polars Eager**: Uses `pl.read_csv()` - immediately loads data into memory

**DuckDB Implementation (Misleading Names):**

- **"DuckDB Streaming"**: This is DuckDB's normal behavior - it always streams data from files without loading everything into memory
- **"DuckDB Memory"**: Forces data into an in-memory table using `CREATE TABLE cat_data AS SELECT * FROM 'file'`

**Key Point**: DuckDB doesn't have true "lazy" vs "eager" evaluation like Polars. DuckDB always uses streaming execution by default. The benchmark is really comparing:

- **Direct file scanning** vs **Pre-loading into memory table**

This explains why DuckDB shows consistent performance regardless of the approach - both methods are optimized for DuckDB's streaming architecture.


## Performance by File Size and Format

### Small Dataset (1M records, ~100MB)

| Tool                 | Format         | File Size | Load Time | Query Time | Total Time | Memory Usage | Records/sec |
| -------------------- | -------------- | --------- | --------- | ---------- | ---------- | ------------ | ----------- |
| **Polars Lazy**      | Snappy Parquet | 100.0 MB  | 0.001s    | 0.078s     | **0.079s** | 30.6 MB      | 12.7M       |
| **DuckDB Streaming** | Snappy Parquet | 100.0 MB  | 0.005s    | 0.080s     | **0.085s** | **10.6 MB**  | 11.8M       |
| **Polars Eager**     | Snappy Parquet | 100.0 MB  | 0.017s    | 0.083s     | **0.100s** | 234.3 MB     | 10.0M       |
| **DuckDB Memory**    | Snappy Parquet | 100.0 MB  | 0.056s    | 0.048s     | **0.104s** | 105.1 MB     | 9.6M        |
| **Polars Lazy**      | Gzip Parquet   | 90.4 MB   | 0.000s    | 0.114s     | **0.114s** | **11.2 MB**  | 8.8M        |
| **Pandas**           | Snappy Parquet | 100.0 MB  | 0.083s    | 0.178s     | **0.261s** | 514.8 MB     | 3.8M        |

### Large Dataset (8.2M records, ~1.5-5GB)

| Tool                 | Format         | File Size | Load Time | Query Time | Total Time | Memory Usage | Records/sec |
| -------------------- | -------------- | --------- | --------- | ---------- | ---------- | ------------ | ----------- |
| **DuckDB Streaming** | Snappy Parquet | 1702.3 MB | 0.006s    | 0.880s     | **0.887s** | 409.9 MB     | 9.3M        |
| **DuckDB Streaming** | Gzip Parquet   | 1534.8 MB | 0.036s    | 1.376s     | **1.411s** | 488.7 MB     | 5.8M        |
| **Polars Lazy**      | Snappy Parquet | 1702.3 MB | 0.005s    | 1.865s     | **1.871s** | 478.1 MB     | 4.4M        |
| **Polars Lazy**      | Gzip Parquet   | 1534.8 MB | 0.000s    | 2.518s     | **2.519s** | 235.4 MB     | 3.3M        |
| **DuckDB Streaming** | CSV            | 5295.8 MB | 0.005s    | 2.840s     | **2.845s** | **186.3 MB** | 2.9M        |
| **DuckDB Memory**    | Snappy Parquet | 1702.3 MB | 1.432s    | 1.373s     | **2.805s** | 442.1 MB     | 2.9M        |

## Tool Performance Comparison

### Overall Performance Ranking (by total time)

| Rank | Tool                 | Best Total Time | Worst Total Time | Memory Range      | Best Use Case                   |
| ---- | -------------------- | --------------- | ---------------- | ----------------- | ------------------------------- |
| 1    | **Polars Lazy**      | 0.079s          | 6.839s           | 11.2 - 808.3 MB   | True lazy evaluation            |
| 2    | **DuckDB Streaming** | 0.085s          | 2.845s           | 3.4 - 488.7 MB    | **Large files, minimal memory** |
| 3    | **Polars Eager**     | 0.100s          | 7.914s           | 159.5 - 1940.3 MB | Immediate data loading          |
| 4    | **DuckDB Memory**    | 0.104s          | 4.777s           | 26.8 - 2376.2 MB  | Pre-loaded tables               |
| 5    | **Pandas**           | 0.261s          | 33.961s          | 285.2 - 4890.3 MB | ❌ Poor scalability             |

### Memory Efficiency Ranking

| Rank | Tool                 | Min Memory | Max Memory
| ---- | -------------------- | ---------- | ----------
| 1    | **DuckDB Streaming** | 3.4 MB     | 488.7 MB
| 2    | **Polars Lazy**      | 11.2 MB    | 808.3 MB
| 3    | **DuckDB Memory**    | 26.8 MB    | 2376.2 MB
| 4    | **Polars Eager**     | 159.5 MB   | 1940.3 MB
| 5    | **Pandas**           | 285.2 MB   | 4890.3 MB

## File Format Analysis

### Compression Effectiveness

| Format             | Size Range        | Compression Ratio
| ------------------ | ----------------- | -----------------
| **Snappy Parquet** | 100.0 - 1702.3 MB | ~3.1x vs CSV
| **Gzip Parquet**   | 90.4 - 1534.8 MB  | ~3.5x vs CSV
| **CSV**            | 262.7 - 5295.8 MB | 1.0x (baseline)

## Scalability Analysis

### Performance Scaling (1M vs 8.2M records)

| Tool                 | Small Dataset | Large Dataset | Scaling Factor
| -------------------- | ------------- | ------------- | --------------
| **DuckDB Streaming** | 0.085s        | 0.887s        | 10.4x
| **Polars Lazy**      | 0.079s        | 1.871s        | 23.7x
| **DuckDB Memory**    | 0.104s        | 2.805s        | 27.0x
| **Polars Eager**     | 0.100s        | 4.035s        | 40.4x
| **Pandas**           | 0.261s        | 8.693s        | 33.3x

### Memory Scaling

| Tool                 | Memory Growth        | Scaling Behavior   |
| -------------------- | -------------------- | ------------------ |
| **DuckDB Streaming** | 10.6 MB → 409.9 MB   | Linear, controlled |
| **Polars Lazy**      | 30.6 MB → 478.1 MB   | Linear, efficient  |
| **DuckDB Memory**    | 105.1 MB → 442.1 MB  | Sub-linear, good   |
| **Polars Eager**     | 234.3 MB → 159.5 MB  | Inconsistent       |
| **Pandas**           | 514.8 MB → 1753.1 MB | Linear, high       |

## Conclusion

**DuckDB Streaming** emerges as the clear winner for large-scale data processing, offering exceptional memory efficiency and consistent performance scaling. **Polars Lazy** provides an excellent balance for most use cases, while **Pandas** should be avoided for datasets larger than a few hundred megabytes due to poor memory scaling and performance degradation.
