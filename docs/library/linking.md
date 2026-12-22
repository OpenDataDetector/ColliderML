# Linking: particles, hits, cells and tracks

The four tables of a release are linked by ids within an event:

| From | Column | Points to |
| :-- | :-- | :-- |
| `tracker_hits` | `particle_id` | `particles.particle_id` |
| `calo_hits` | `contrib_particle_ids` | `particles.particle_id` (one list per cell) |
| `tracks` | `majority_particle_id` | `particles.particle_id` |
| `tracks` | `hit_ids` | position in the event's `tracker_hits` lists (0-based) |
| `particles` | `parent_id` | `particles.particle_id` |

`colliderml.linked` follows these links for you, in two ways:

- `colliderml.Event`: one event as Python objects. Good for looking at events one at a time.
- Join helpers: whole datasets as Polars frames. A lazy frame in gives a lazy frame out.

## One event as objects

```python
import colliderml

frames = colliderml.load("ttbar_pu0", max_events=10)
event = colliderml.Event(frames, event_id=0)

track = event.tracks[0]
particle = track.particle()           # majority particle
print(particle.pdg_id, len(track.hits()), len(particle.hits()))

parent = particle.parent()            # None if there is no stored parent
children = particle.children()
deposits = particle.calo_contributions()
print(sum(c.energy for c in deposits))  # GeV in the calorimeter, this particle only
```

Every column of a table reads as an attribute (`particle.px`, `hit.layer_id`,
`track.qop`), and `obj.to_dict()` gives the whole row. The links are:

| Object | Methods |
| :-- | :-- |
| `Particle` | `hits()`, `tracks()`, `calo_contributions()`, `parent()`, `children()` |
| `TrackerHit` | `particle()`, `tracks()` |
| `Track` | `hits()` (in `hit_ids` order), `particle()` |
| `CaloCell` | `contributions()` |
| `CaloContribution` | `particle()`, `energy`, `time`, `cell` |

`event.particle(particle_id)` looks a particle up by id. `event.tables` holds
the flat Polars frame of each table. `colliderml.events(frames)` iterates over
all events.

A link can point to nothing. The method then returns `None`:

- `parent_id = -1`, or the parent is not stored. Many primary particles have a
  `parent_id` from the generator record that is not in `particles`.
- A track without a majority particle (`majority_particle_id = 2**64 - 1`).

`colliderml.Event(frames, event_id)` raises a `KeyError` if no table has that
`event_id`. An event that is missing from some tables only (no objects of
that kind) gives empty lists there.

`Event` filters the frames for one event and builds Python lookups on first
use, so it suits exploring a few events. For a whole dataset, use the joins
below.

## Whole datasets as joins

```python
import polars as pl
from colliderml import linked

# One row per (track, hit), with the hit columns.
th = linked.track_hits(frames["tracks"], frames["tracker_hits"])
purity = th.group_by("event_id", "track_index").agg(
    (pl.col("particle_id") == pl.col("majority_particle_id")).mean().alias("purity")
)

# Tracker hits with the columns of the particle that made them.
hits = linked.join_particles(linked.flatten(frames["tracker_hits"]), frames["particles"])

# Tracks with their majority particle.
tracks = linked.join_particles(
    linked.flatten(frames["tracks"]), frames["particles"], on="majority_particle_id"
)

# Calorimeter energy per particle species.
contribs = linked.join_particles(
    linked.calo_contributions(frames["calo_hits"]), frames["particles"], columns=["pdg_id"]
)
per_species = contribs.group_by("particle_pdg_id").agg(pl.col("energy").sum())

# Particles with the columns of their parent (parent_pdg_id, parent_px, ...).
with_parents = linked.join_parents(frames["particles"])
```

| Helper | Rows | Index columns |
| :-- | :-- | :-- |
| `flatten(table, index_name)` | one per object | `event_id`, `index_name` |
| `track_hits(tracks, tracker_hits)` | one per (track, hit) | `track_index`, `hit_index` |
| `calo_contributions(calo_hits)` | one per (cell, particle) | `cell_index`, `contrib_index` |
| `join_particles(table, particles, on=...)` | same as `table` | adds `particle_<column>` |
| `join_parents(particles)` | one per particle | adds `parent_<column>` |

All joins are left joins: a link to nothing gives nulls. `join_particles`
raises a `ValueError` if the table already has the columns it would add (a
second call); pass another `prefix` then. The helpers take
either event tables or their `flatten` output, and the index of `flatten` on
`tracker_hits` (`hit_index`) is the number that `hit_ids` holds.

Unlike the `colliderml.polars.explode_*` helpers, these return Polars frames,
not pandas.
