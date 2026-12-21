# Pile-up overlay

Release 1 has a pool of single minimum-bias collisions, `pileup_only_pu0`,
next to the hard-scatter samples (`ttbar_pu0`, ...). `colliderml.overlay`
samples sub-events from this pool and adds them to hard-scatter events at
truth level. You can build high pile-up events for any channel this way,
without downloading a full pile-up sample.

```python
import colliderml

hard_scatter = colliderml.load("ttbar_pu0", max_events=10)
pool = colliderml.load("pileup_only_pu0", max_events=1000)

events = colliderml.overlay_pileup(hard_scatter, pool, mu=200, max_reuse=10, seed=1)

events["particles"]      # hard scatter + pile-up, with a `subevent` column
events["tracker_hits"]   # concatenated hits
events["calo_hits"]      # cells merged, energies summed
events["overlay_map"]    # pool events used for each event
```

The recommended working point for Release 1 is `mu=200, max_reuse=10`:
on average 200 pile-up sub-events per event, and each pool sub-event used at
most 10 times across the dataset you produce. A pool then supports

```text
n_events = pool size x max_reuse / mu = pool size x 10 / 200
```

events. For example, the 10 million sub-events of the public pool
`pileup_only_pu0` (December 2026) give 500,000 events, and the 1,000
sub-events loaded above give 50. A pool that is too small raises a
`ValueError` before any event is built.

## What the combined events contain

| Table | How it is combined |
| :-- | :-- |
| `particles` | Concatenated, hard scatter first. New column `subevent` (0 = hard scatter, 1..N = pile-up). `vertex_primary` is `subevent + 1`, as in the released full pile-up files. |
| `tracker_hits` | Concatenated, hard scatter first, with `subevent`. |
| `calo_hits` | Cells with the same `detector, x, y, z` are merged: `total_energy` is summed and the contribution lists are concatenated. |
| `tracks` | Not overlaid. A combined event has no reconstructed tracks. |
| `overlay_map` | Per event: `n_pileup`, `pileup_event_ids` (pool `event_id` of each sub-event) and `particle_id_offsets`. |

`particle_id` is unique only within an event in the released files, so each
pile-up sub-event gets an offset, added to its `particle_id` in `particles`,
`tracker_hits` and `calo_hits.contrib_particle_ids`, and to `parent_id`.
Hard-scatter ids do not change. All links therefore still hold, and
[`colliderml.Event` and `colliderml.linked`](./linking.md) work on the result:

```python
event = colliderml.Event(events, event_id=0)
hit = event.tracker_hits[-1]
print(hit.subevent, hit.particle().subevent)   # same pile-up sub-event
```

## Reproducing and batching

The overlay map is the recipe of the mixing. `sample_overlay_map` draws it
without reading event data, and `overlay_pileup(..., overlay_map=...)` builds
the events of a given map, so a stored map rebuilds the same events:

```python
from colliderml.overlay import iter_overlay_pileup, sample_overlay_map

recipe = sample_overlay_map(hs_event_ids, pool_event_ids, mu=200, max_reuse=10, seed=1)
for batch in iter_overlay_pileup(hard_scatter, pool, overlay_map=recipe, batch_size=5):
    ...  # dict of tables for 5 events
```

A PU200 event has about 160k particles, 230k tracker hits and 700k
calorimeter cells. With the pool in memory, one event took 0.6 to 0.9 s to
build in our test (5 ttbar events, pool of 2,000 sub-events, peak memory
3.6 GB including the pool). With lazy frames the pool files are scanned once
per batch: use a larger `batch_size` there (5 events from one pool file of
10,000 sub-events: 16 s and 7.7 GB).

## Limitations

- Truth-level sum, no digitisation. The calorimeter threshold was applied to
  each sub-event before the sum, so merged cell energies are approximate near
  the threshold: a cell below threshold in every sub-event is absent.
- Tracker hits are not merged. This is exact for Release 1, which stores one
  measurement per simulated hit.
- Track reconstruction is not rerun. Hard-scatter hits keep their positions in
  `tracker_hits`, so `hit_ids` of the hard-scatter `tracks` table still point
  to the same hits.
- No vertex smearing is applied or needed: every Release 1 hard-scatter and
  `pileup_only` event already has its own vertex drawn from the beam spot.
