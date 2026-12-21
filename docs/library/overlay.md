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
most 10 times across the events of one call. The upper bound on the number of
events that a pool supports is

```text
n_events <= pool size x max_reuse / mu = pool size x 10 / 200
```

Sub-events are drawn in proportion to their remaining uses, so the pool is
used up evenly. The bound itself is not reached, because the number of
sub-events per event fluctuates and the sub-events of one event must all be
different. Measured at `mu=200, max_reuse=10` over 20 seeds: a pool of 1,000
sub-events (bound 50 events) gave 48 events with no failure and 49 events with
1 failure in 20; a pool of 10,000 (bound 500) gave 495 events, 99% of the
bound, with no failure; a pool of 100,000 (bound 5,000) gave 4,950 events with
no failure. Plan with about 97% of the bound: the 10 million sub-events of the
public pool `pileup_only_pu0` (December 2026) give about 485,000 events. A
pool that is too small raises a `ValueError` before any event is built.

The cap holds within one call of `overlay_pileup` (or one
`iter_overlay_pileup` iterator). Separate calls on the same pool do not know
about each other: share one overlay map between them (see below), or give each
call its own part of the pool. A map passed as `overlay_map` is checked against
`max_reuse` and raises a `ValueError` if it uses a sub-event more often.

The hard-scatter tables need unique `event_id` values and the Release 1
columns: overlay one channel at a time. Duplicate ids, a `tracker_hits` table
without `particle_id` (Release 2 has `particle_ids`) and unknown per-cell
columns in `calo_hits` raise a `ValueError`.

## What the combined events contain

| Table | How it is combined |
| :-- | :-- |
| `particles` | Concatenated, hard scatter first. New column `subevent` (0 = hard scatter, 1..N = pile-up). `vertex_primary` is `subevent + 1`, as in the released full pile-up files. |
| `tracker_hits` | Concatenated, hard scatter first, with `subevent`. |
| `calo_hits` | Cells with the same `detector, x, y, z` are merged: `total_energy` is summed and the contribution lists are concatenated. A null or NaN position equals another null or NaN. |
| `tracks` | Not overlaid. A combined event has no reconstructed tracks. |
| `overlay_map` | Per event: `n_pileup`, `pileup_event_ids` (pool `event_id` of each sub-event) and `particle_id_offsets`. |

`particle_id` is unique only within an event in the released files, so each
pile-up sub-event gets an offset, added to its `particle_id` in `particles`,
`tracker_hits` and `calo_hits.contrib_particle_ids`, and to `parent_id`.
Hard-scatter ids do not change. The offset of a sub-event is larger than every
id used by the sub-events before it, in `particles`, `tracker_hits` and
`calo_hits`. All links therefore still hold, and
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

hs_event_ids = hard_scatter["particles"]["event_id"].to_list()
pool_event_ids = pool["particles"]["event_id"].to_list()
recipe = sample_overlay_map(hs_event_ids, pool_event_ids, mu=200, max_reuse=10, seed=1)
for batch in iter_overlay_pileup(hard_scatter, pool, overlay_map=recipe, batch_size=5):
    ...  # dict of tables for 5 events
```

To produce a dataset in several jobs, draw one map, store it, and give each
job a slice of it (`overlay_map=recipe.slice(start, n)`): the reuse cap then
holds over all jobs.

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
