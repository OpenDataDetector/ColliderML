# Library Overview

The `colliderml` Python package provides a CLI, local Parquet loading, physics utilities, simulation runners, and benchmark tasks. For a quick download without the library, HuggingFace `datasets` also works.

## Recommended workflow

1. Load Parquet shards with `colliderml.load(...)` (downloads on first call, then caches).
2. Explode event-as-row tables into flat (object-as-row) tables.
3. Apply utilities (pileup subsampling, decay traversal labels, calibration).
4. Optionally simulate new events for more data or another channel.
5. Optionally score a model against a built-in benchmark task.

```python
import colliderml
from colliderml.polars import explode_particles

# Download-and-load in one call; frames is dict[str, pl.DataFrame]
frames = colliderml.load("ttbar_pu0", tables=["particles"], max_events=200)
particles_flat = explode_particles(frames["particles"])   # particle-as-row
```

The low-level config-driven loader is also available directly:

```python
from colliderml.core import load_tables, collect_tables

tables = load_tables(
    {
        "channels": "ttbar",
        "pileup": "pu0",
        "objects": ["particles"],
        "split": "train",
        "lazy": True,
        "max_events": 200,
    }
)
frames = collect_tables(tables)
```

To generate additional events:

```python
result = colliderml.simulate(preset="ttbar-quick")
print(result.run_dir)   # your events, one directory per table
```

`colliderml.load()` always reads the released dataset; read generated
tables from `result.run_dir` (or `result.parquet_dir` for a particle-flow
run). See [What comes out](/guide/simulation#what-comes-out).

## Contents

| Component | Purpose |
| :-- | :-- |
| CLI | Unified `colliderml` command (download, simulate, balance, …) |
| Loading | One-line `colliderml.load()` and config-driven `load_tables` |
| Exploding | Event-table → flat tables (`explode_*`) |
| Linking | Follow particle, hit, cell and track links (`colliderml.Event`, `colliderml.linked`) |
| Pile-up overlay | Overlay pile-up sub-events from the pool on hard-scatter events (`overlay_pileup`) |
| Physics utilities | Pileup subsampling, decay traversal labels, calibration |
| Simulate | Full simulation pipeline, local or remote |
| Remote (SaaS) | HTTP client for the ColliderML backend |
| Tasks (benchmarks) | Benchmark task registry and reference baselines |
| Benchmarks (timing) | CI warn-only download-speed harness |


