# ColliderML

<AboutData>

ColliderML is the largest full-detail simulation dataset from a virtual detector experiment, providing detector responses and reconstructed physics objects for high-energy physics machine learning.

Because the detector is virtual, simulation choices are not tied to a construction timeline, budget, or politics. The design targets realistic physics, a detailed geometry, hard computing challenges, and an ML-friendly structure.

### The Open Data Detector

The simulation uses the Open Data Detector (ODD), an HL-LHC-class detector with a silicon tracker, electromagnetic and hadronic calorimeters, and a muon system.

![The full Open Data Detector in cutaway](/detector/detector-full.jpg)

![The ODD silicon tracker](/detector/detector-tracker.jpg)

![The ODD calorimeter and solenoid in cross-section](/detector/detector-calo.jpg)

### Simulated event

A simulated ttbar event rendered in the browser: reconstructed tracks, calorimeter energy deposits, raw tracker hits, and clustered jets. Drag to orbit, scroll to zoom.

<EventDisplay />

Event display powered by [hep-viz](https://github.com/FinnbarWilson/hep-viz)
(Wilson & Facini, UCL; [doi:10.5281/zenodo.18387794](https://doi.org/10.5281/zenodo.18387794)).
See more on the [detector & events page](/visualize).

</AboutData>

::: tip Tutorial
Start with the [tutorial](/guide/tutorial): loading data, local and remote simulation, benchmarks, and the model zoo.
:::

## Using ColliderML

- Load pre-generated events with `colliderml.load("ttbar_pu0", max_events=200)` (downloads on first call and caches locally).
- Simulate new events locally with [`colliderml.simulate(preset="ttbar-pflow-quick")`](/guide/simulation) (generation, Geant4, tracking, and Pandora particle flow), or on the ColliderML backend with `remote=True`.
- Evaluate models on six benchmark tasks (tracking, jets, anomaly detection, and systems constraints) with [`colliderml.tasks.evaluate(...)`](/guide/tasks).
- View events or rankings in the [event display](https://huggingface.co/spaces/murnanedaniel/colliderml-event-display) and [leaderboard](https://huggingface.co/spaces/murnanedaniel/colliderml-leaderboard) HuggingFace Spaces.

## Get the Data

Download data with the `colliderml` CLI and load it in Python with Polars. The dataset is also on [HuggingFace](https://huggingface.co/datasets/CERN/ColliderML-Release-1) for the `datasets` library.

### Quick Start

1. Install and download:

```bash
pip install colliderml
colliderml download --channels ttbar --pileup pu0 --objects particles,tracker_hits,calo_hits,tracks --max-events 200
```

2. Load in Python (same config as the download):

```python
from colliderml.core import load_tables, collect_tables

cfg = {
    "dataset_id": "CERN/ColliderML-Release-1",
    "channels": "ttbar",
    "pileup": "pu0",
    "objects": ["particles", "tracker_hits", "calo_hits", "tracks"],
    "split": "train",
    "lazy": False,
    "max_events": 200,
}
tables = load_tables(cfg)
frames = collect_tables(tables)  # dict[str, pl.DataFrame]
# e.g. frames["particles"], frames["tracker_hits"]
```

For exploding tables, pileup subsampling, and calibration, see the [library docs](/library/overview) and the [loader notebook](https://github.com/OpenDataDetector/ColliderML/blob/main/notebooks/colliderml_loader_exploration.ipynb).

### Interactive Configuration

Select a dataset configuration to generate the matching code:

<DataConfig />

Report errors or unexpected behavior by [opening an issue](https://github.com/OpenDataDetector/ColliderML/issues) on GitHub.
<!-- CHANGELOG:DATASET:START -->
::: details Dataset Changelog (latest 5)
- (0.4.0, 2026-05-27): HF-native leaderboard score store: `huggingface.co/datasets/CERN/colliderml-benchmark-results` receives one JSON per submission at `results/<task>/<user>/<sha12>.json`. Client-side `colliderml.tasks.submit(..., model_repo_id=...)` also writes `.eval_results/colliderml_<task>.yaml` to the user's HF model repo so scores render on the model card.
- (0.4.0, 2026-05-27): `CERN/ColliderML-Release-1` configs reorganised into per-pileup/per-object splits (`{channel}_{pileup}_{tracker_hits,particles,calo_hits,tracks}`), replacing the monolithic per-channel layout. Event-range downloads now pull ~700 MB for the `tracking` eval split instead of multiple GB.
- (0.2.0, 2025-11-07): Datasets hosted on HuggingFace Hub.
- (0.2.0, 2025-11-07): Added support for the HuggingFace `datasets` library.
- (0.2.0, 2025-11-07): Migrated from NERSC manifest-based distribution to HuggingFace datasets.
See the full changelog: [Changelog](/changelog).
:::
<!-- CHANGELOG:DATASET:END -->
