# Event Display

**Live:** [huggingface.co/spaces/murnanedaniel/colliderml-event-display](https://huggingface.co/spaces/murnanedaniel/colliderml-event-display)
**Source:** [`spaces/event-display/`](https://github.com/OpenDataDetector/ColliderML/tree/main/spaces/event-display)

Interactive 3D Plotly viewer for single ColliderML events. Select a
process and event ID to inspect tracker hits, reconstructed tracks, and
truth particles inside the OpenDataDetector geometry, with rotate, zoom,
and layer toggles.

## Displayed objects

| Marker | Object |
| :-- | :-- |
| Blue points | Tracker hits, coloured by detector layer (or `volume_id` / `particle_id` if layer is missing). |
| Red lines | Reconstructed tracks, approximated as helical polylines from the perigee parameters (`d0`, `z0`, `phi`, `theta`, `qop`). This is a visualisation aid, not a physics-accurate reconstruction. |
| Yellow dashes | Truth-particle momentum vectors from the primary vertex, restricted to primary particles and capped at the 20 highest-momentum entries. |

## Datasets

The dropdown includes a subset of the catalogue to fit the Space's
resources:

```
ttbar_pu0
ttbar_pu200
higgs_portal_pu10
zmumu_pu0
diphoton_pu0
single_muon_pu0
```

Each selection loads at most 50 events into memory. For another process,
open an issue, or run the Space locally and edit `DATASETS` in `app.py`.

## Data loading

The app reads from its on-disk cache
(`_cached_events/<dataset>/*.parquet`) when present; `cache_events.py`
populates it by calling `colliderml.load()` once per dataset and writing
parquet files. With an empty cache, the app calls `colliderml.load()`
directly from the HuggingFace repo (slower on the first request, then
cached in memory via `functools.lru_cache`).

## Running locally

```bash
cd spaces/event-display
pip install -r requirements.txt
python app.py
# Open http://localhost:7860
```

## Customisation

- Add a dataset: append to `DATASETS` in `app.py` and re-run
  `cache_events.py`.
- Add a visualisation layer (e.g. calo cells): follow `tracker_hits` in
  `render_event()` and add the `colliderml.load` table to
  `_load_dataset()`.
- Change the colour scheme: edit the Plotly `Scatter3d` traces (search
  for `Viridis` and `crimson` in `app.py`).
