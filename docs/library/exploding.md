# Exploding: Event Tables → Flat Tables

ColliderML stores each object collection as an event table with one row per `event_id`. Many columns are lists (one entry per particle, hit, or cell in that event).

The `colliderml.polars` helpers explode these list columns from Polars frames into flat, object-as-row pandas DataFrames.

## Recommended pattern

Filter to the required events before exploding:

```python
import polars as pl
from colliderml.polars import explode_particles

evt = frames["particles"].filter(pl.col("event_id") == event_id)
particles_flat = explode_particles(evt)
```

## Particles

```python
from colliderml.polars import explode_particles

particles_flat = explode_particles(frames["particles"])
```

Output columns:

- `event_id`
- `particle_index` (per-event row index)
- particle columns (scalar per row, previously list elements)

## Tracker hits

```python
from colliderml.polars import explode_tracker_hits

hits_flat = explode_tracker_hits(frames["tracker_hits"])
```

## Calorimeter hits (cells + contributions)

Calorimeter hits have nested contributions:

```python
from colliderml.polars import explode_calo_cells_and_contribs

cells, contribs = explode_calo_cells_and_contribs(frames["calo_hits"])
```

- `cells`: one row per calorimeter cell hit
- `contribs`: one row per contribution (cell position repeated per contrib)



