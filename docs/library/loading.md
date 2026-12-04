# Loading: Config-driven Local Parquet

The ColliderML loader reads local Parquet shards (downloaded via the CLI) with Polars.

## Load tables

Use `colliderml.core.load_tables` to read object tables from the local cache.

```python
from colliderml.core import load_tables, collect_tables

cfg = {
    "dataset_id": "CERN/ColliderML-Release-1",
    "channels": "ttbar",
    "pileup": "pu0",
    "objects": ["particles", "tracker_hits", "calo_hits", "tracks"],
    "split": "train",
    "lazy": True,
    "max_events": 200,
}

tables = load_tables(cfg)      # dict[str, pl.DataFrame | pl.LazyFrame]
frames = collect_tables(tables)  # dict[str, pl.DataFrame]
```

The columns, units and id links of each table are in [Data Structure](/guide/data-structure).

## Config fields

- `channels`: string or list (or `"all"`)
- `pileup`: `"pu0"`, `"pu200"`, etc.
- `objects`: `["particles", "tracker_hits", "calo_hits", "tracks"]`
- `split`: typically `"train"`
- `lazy`: `True` to `scan_parquet`, `False` to `read_parquet`
- `max_events`: exact event limit enforced locally across all tables
- `data_dir`: optional override for cache directory (otherwise uses defaults / env var)

## Event selection (`max_events`)

Event selection is consistent across objects: `event_id`s are selected from a reference table (`particles` by default), and all other tables are filtered to match. This gives a deterministic event slice from full local shards.


