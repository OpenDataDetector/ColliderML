# Platform tutorial

Covers downloading a tracker-hits sample from HuggingFace, local
container simulation, remote simulation submission, leaderboard
tracking evaluation, and publishing a model repo to the model-zoo Space.

Code blocks match
[`notebooks/tutorial.ipynb`](https://github.com/OpenDataDetector/ColliderML/blob/main/notebooks/tutorial.ipynb).

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.10 or newer |
| Install | `pip install 'colliderml[all]'` |
| Disk space | ~2 GB for the Section 1 dataset slice |
| Local simulation (Section 2) | Docker or Podman on `$PATH`, plus about 9 GB for the sim image and Geant4 data (one-time download) |
| Backend (Sections 3–4) | Reachable ColliderML backend (default: `https://colliderml-backend.onrender.com`). For a local backend, see [Running the backend yourself](#running-the-backend-yourself). |
| HuggingFace (Sections 3–5) | Account and token (`huggingface-cli login`) |

On machines with a tight `$HOME` quota (e.g. NERSC login nodes),
redirect caches first:

```bash
export COLLIDERML_DATA_DIR=/scratch/$USER/colliderml-cache
export HF_HOME=/scratch/$USER/hf-cache
```

## Architecture

```
┌──────────────┐   HTTP    ┌────────────────┐   SFAPI   ┌───────────┐
│ your laptop  │──────────▶│ backend (FastAPI│──────────▶│ Perlmutter│
│ colliderml.* │           │  +  Postgres)  │           │  (Slurm)  │
└──────┬───────┘           └────────┬───────┘           └─────┬─────┘
       │                            │                         │
       │  HuggingFace Hub           │   uploads artefacts     │
       ▼                            ▼                         ▼
┌──────────────┐            ┌──────────────────┐      ┌───────────┐
│ datasets,    │            │ HF dataset repos │◀─────│ pipeline  │
│ model zoo,   │            │  (simulated      │      │  output   │
│ Spaces       │            │   events)        │      └───────────┘
└──────────────┘            └──────────────────┘
```

Sections 1 and 5 use only HuggingFace (left column). Section 2 runs
locally. Sections 3 and 4 use the full stack.

---

## 1. Loading data from HuggingFace

Released datasets live at
[`CERN/ColliderML-Release-1`](https://huggingface.co/datasets/CERN/ColliderML-Release-1).
Each HuggingFace config is one table of one sample, named
`<channel>_<pileup>_<table>` (e.g. `ttbar_pu0_tracker_hits`).
`colliderml.load()` takes a sample name (`ttbar_pu0`) and a list of
tables, downloading missing shards to the cache and loading them with
Polars.

```python
from colliderml.core.hf_download import discover_remote_configs
import colliderml

configs = discover_remote_configs("CERN/ColliderML-Release-1")
print(f"{len(configs)} configs available; first six:", configs[:6])

frames = colliderml.load(
    "ttbar_pu0",
    tables=["tracker_hits", "particles"],
    max_events=200,
)
row = frames["tracker_hits"].row(0, named=True)
print("event_id:", row["event_id"], "number of hits:", len(row["x"]))
```

### Details

- `discover_remote_configs` queries the HF repo and extracts unique
  `data/<config>/...` prefixes from the files present rather than a
  hardcoded manifest.
- `colliderml.load(...)` resolves `"ttbar_pu0"` to parquet shards for
  the requested tables, downloads missing shards into
  `$COLLIDERML_DATA_DIR` (default `~/.cache/colliderml`), and loads
  them with Polars.
- `max_events=200` limits downloaded shards (whole shards only: here
  the first shard of each table, 1000 events and about 0.36 GB for
  these two tables) and slices the first 200 events. Later calls read
  cached shards.

The nested schema (one row per event, list columns across hits) lets
Polars scan shards lazily without exploding them into flat tables.

---

## 2. Local simulation

The `ghcr.io/opendatadetector/sw` container bundles MadGraph, Pythia,
Geant4 + ddsim, and ACTS. `colliderml.simulate` runs the full chain
(hard-scatter generation → parton shower → detector simulation → track
reconstruction) in one call.

| Parameter | Description |
|---|---|
| `channel` | Physics process (`ttbar`, `higgs_portal`, …; see `colliderml.simulate.load_presets()`). |
| `events` | Number of hard-scatter events (~10–30 s of Geant4 stepping each on a laptop CPU). |
| `pileup` | Average soft pp interactions overlaid per hard scatter (`0` is signal only; LHC conditions are ~200; cost scales roughly linearly). |

With small values, the pipeline finishes in about 3 minutes once the
image and Geant4 data are cached (154 s on a Perlmutter CPU node):

```python
import colliderml

CHANNEL = "higgs_portal"
EVENTS = 2
PILEUP = 5

result = colliderml.simulate(
    channel=CHANNEL,
    events=EVENTS,
    pileup=PILEUP,
    quiet=True,
)
print("run directory:", result.run_dir)
print("stages run:   ", [s.name for s in result.stages])
```

Named presets bundle these parameters:
`colliderml.simulate(preset="ttbar-quick")` is equivalent to
`channel="ttbar", events=10, pileup=0`. Call
`colliderml.simulate.load_presets()` to list them.

### Details

On first run, `colliderml.simulate`:

1. Detects the container runtime in order: `docker`, `podman-hpc`,
   `podman`.
2. Clones `colliderml-production` (pinned in
   `colliderml/simulate/pipeline_config.yaml`) into
   `~/.cache/colliderml/simulate/`.
3. Downloads the Geant4 data (about 2 GB) into the same cache. The ODD
   geometry is included in the container image.

For each stage (Pythia Generation, Detector Simulation, Digitization &
Reconstruction), it runs the stage script inside a container with the
output directory mounted. The returned `SimulationResult` records the
stages (`result.stages`) and output paths; per-stage wall time and peak
memory are written to `<output>/pipeline_timing.csv`.

Output tables follow the released layout (one row per event, list
columns), but `colliderml.load()` reads only the released dataset. Read
local outputs with `pyarrow` or `pandas` (see
[What comes out](./simulation.md#what-comes-out)).

---

## 3. Simulation as a Service

A single-muon sample runs in minutes on a laptop, whereas a full
`ttbar + PU=200` run takes a day of CPU time and tens of GB of output.
The SaaS backend accepts a JSON request, queues a Slurm job on NERSC
Perlmutter via SFAPI, polls it to completion, and uploads the artefacts
to an HF dataset repo under your account.

```python
from colliderml import remote

print(f"You have {remote.balance():.0f} credits available.")

sub = remote.submit(channel="ttbar", events=10, pileup=10)
print(f"request_id: {sub.request_id}, state: {sub.state}, credits: {sub.credits_charged}")

final = remote.wait_for(sub.request_id, poll_interval=1, timeout=120)
print("final state:", final.state, "output repo:", final.output_hf_repo)
```

An identical second `submit` hits the backend's dedup cache:

```python
dup = remote.submit(channel="ttbar", events=10, pileup=10)
assert dup.request_id == sub.request_id  # same request
assert dup.credits_charged == 0          # no double-charge
```

### Details

`POST /v1/simulate` executes five steps on the backend:

1. Hashes the request config and checks the dedup table. If a completed
   request with the same hash exists within the last 7 days, it returns
   that result (`credits_charged=0`).
2. Runs credit and abuse checks. If the kill switch
   (`POST /admin/freeze`) is active, it returns 503.
3. Inserts a row into `simulation_requests` with state `queued`.
4. Calls `SFAPIRunner.submit`. With real NERSC credentials
   (`SFAPI_CLIENT_ID`, `SFAPI_CLIENT_SECRET`), it renders
   `app/sbatch_template.sh.j2`, uploads it to
   `/pscratch/sd/.../colliderml/`, POSTs to SFAPI `/compute/jobs`, and
   polls `/compute/jobs/{id}` every 60 s. In mock mode (local dev
   default), a task marks the request completed after 2 seconds.
5. Returns `(request_id, state=queued, credits_charged, …)`.

`remote.wait_for` polls `GET /v1/requests/{id}` every `poll_interval`
seconds until a terminal state (`completed`, `failed`, or `cancelled`).
On success, `output_hf_repo` is an HF dataset repo URL under your
account containing the parquet shards, loadable with `colliderml.load()`.

::: tip Mock vs real SFAPI
Unless `SFAPI_CLIENT_ID` and `SFAPI_CLIENT_SECRET` are set, the backend
runs in mock mode: requests transition through queued → running →
completed in about 2 seconds with the same API responses, without
running the pipeline. See the internal
[SFAPI runner docs](../internal/sfapi.md) for production setup.
:::

---

## 4. Tracking benchmark

The `tracking` task requires reconstructing particle tracks from
detector hits in `ttbar_pu200` events. Input is tracker hits only
(positions and measurements); submissions are parquet files with three
columns: `event_id`, `hit_id`, and `track_id`.

For the held-out eval split (events 90 000–99 999), particle-to-hit
truth is held on the server only.

### Scoring metric

On the training split (events 0–89 999), truth (`particle_id`) is
available locally, allowing oracle baselines to test the metric.

The primary metric is **TrackML weighted efficiency** under the
double-majority rule:

> A reconstructed track is **correct** if one truth particle owns ≥50%
> of the track's hits AND contributes ≥50% of its own hits to the track.
>
> Efficiency = sum of hit weights in correct tracks ÷ total hit weight.

Companion metrics:

| Metric | Definition |
|---|---|
| Fake rate | Fraction of tracks where no single particle dominates (fails the first half of the rule) |
| Duplicate rate | Fraction of truth particles matched to more than one reconstructed track |
| Physics efficiency (pT > 1 GeV) | Fraction of high-pT primary particles with at least one reconstructed track |

```python
import colliderml
from colliderml.tasks.tracking.baselines import (
    noised_oracle_predictions,
    perfect_oracle_predictions,
)
from colliderml.tasks.tracking.metrics import trackml_weighted_efficiency

# Use training events (0–999) where truth is available locally.
tracking = colliderml.tasks.get("tracking")
truth = tracking.load(tables=["tracker_hits"], event_range=(0, 50))["tracker_hits"]

perfect = perfect_oracle_predictions(truth)
noised = noised_oracle_predictions(truth, split_fraction=0.1, merge_fraction=0.1, seed=42)

print("perfect oracle eff:", trackml_weighted_efficiency(perfect, truth))
print("noised oracle eff: ", trackml_weighted_efficiency(noised, truth))
```

- `split_fraction` breaks tracks into asymmetric fragments; the small
  fragment falls below 50% and counts as a fake, reducing efficiency
  roughly linearly.
- `merge_fraction` merges two tracks so neither particle holds a
  majority, losing both; the efficiency penalty is roughly quadratic
  near zero.

### Spatial-clustering baseline

Without truth, the simplest baseline clusters hits spatially along
approximate helical trajectories:

```python
import numpy as np
import pyarrow as pa
from sklearn.cluster import DBSCAN

# Load eval-range tracker_hits (no truth here — only positions).
eval_hits = tracking.load(
    tables=["tracker_hits"],
    event_range=(90_000, 90_050),
)["tracker_hits"]

cols = eval_hits.to_pydict()
x = np.array(cols["tx"])       # global x position
y = np.array(cols["ty"])       # global y position
z = np.array(cols["tz"])       # global z position

# Cylindrical coords — better for helical tracks.
r = np.sqrt(x**2 + y**2)
phi = np.arctan2(y, x)
eta = np.arctanh(z / np.sqrt(x**2 + y**2 + z**2 + 1e-9))

# Cluster per-event (DBSCAN doesn't know about event boundaries,
# so we loop). This is deliberately naive — a real tracker would
# use a GNN or Kalman filter.
events = np.array(cols["event_id"])
track_ids = np.full(len(events), -1)

for eid in np.unique(events):
    mask = events == eid
    features = np.column_stack([phi[mask], eta[mask], r[mask] / r.max()])
    labels = DBSCAN(eps=0.15, min_samples=3).fit_predict(features)
    # Shift labels to avoid collisions across events.
    labels[labels >= 0] += track_ids.max() + 1
    track_ids[mask] = labels

preds = pa.table({
    "event_id": pa.array(cols["event_id"]),
    "hit_id":   pa.array(cols["hit_id"]),
    "track_id": pa.array(track_ids.tolist()),
})
print(f"DBSCAN found {len(set(track_ids)) - 1} track candidates")
```

::: warning Column names may vary
Position column names (`tx`, `ty`, `tz`) depend on the dataset release.
Inspect `eval_hits.column_names` and `tracking.inputs` for available
tables and columns.
:::

### Submit to the leaderboard

```python
result = colliderml.tasks.submit("tracking", preds)
print("server scores: ", result["scores"])
print("credits earned:", result["credits_earned"])
```

### Details

`POST /v1/benchmark/tracking/submit` loads the submitted parquet bytes
with pyarrow and computes `trackml_weighted_efficiency`, `fake_rate`,
`duplicate_rate`, and `physics_eff_pt1` against server-held truth for
events 90 000–99 999. Beating the leaderboard best on any metric with
`higher_is_better=True` credits your account. The leaderboard Space
(`spaces/leaderboard/`) polls `/v1/leaderboard/tracking`.

DBSCAN ignores curvature, momentum, and layer ordering. A Kalman filter,
GNN, or transformer uses the same submission flow: produce
`(event_id, hit_id, track_id)` rows and call
`colliderml.tasks.submit("tracking", preds)`.

---

## 5. Publishing to the model zoo

The model zoo at
[`spaces/model-zoo`](https://huggingface.co/spaces/murnanedaniel/colliderml-model-zoo)
is a HuggingFace Hub filter: any Hub model tagged `colliderml` is
listed, with no backend registry or approval step. Publish with
`huggingface_hub.create_repo` and `upload_folder`:

```python
import pathlib, textwrap
from huggingface_hub import HfApi, create_repo, upload_folder

hf_user = HfApi().whoami()["name"]
model_dir = pathlib.Path("/tmp/colliderml-tutorial-model")
model_dir.mkdir(exist_ok=True)

(model_dir / "config.json").write_text(
    '{"kind": "noised-oracle", "split_fraction": 0.1, "merge_fraction": 0.1}\n'
)
(model_dir / "README.md").write_text(textwrap.dedent("""
    ---
    tags:
      - colliderml
      - tracking
    license: mit
    ---
    # Noised-oracle tracker (tutorial)

    Pedagogical baseline for the ColliderML tracking task. Not a real
    tracker — serves as a calibration point for evaluating real
    submissions.
"""))

repo_id = f"{hf_user}/colliderml-tutorial-tracker"
create_repo(repo_id, exist_ok=True)
upload_folder(folder_path=str(model_dir), repo_id=repo_id)
print("published:", f"https://huggingface.co/{repo_id}")
```

Refresh the model-zoo Space to see the new repo.

### Details

The README YAML frontmatter sets `tags: [colliderml, tracking]`. On each
page load, the model-zoo Space queries:

```python
huggingface_hub.list_models(filter="colliderml")
```

and displays the returned repos.

Without a backend registry, there is no moderation, provenance linking,
or guaranteed compatibility with evaluation tooling. A future
`/v1/models` endpoint could link model cards to leaderboard scores or
run evaluation inference directly.

---

## API by section

| Section | API |
|---|---|
| 1 | `colliderml.load()`, `colliderml.core.hf_download` |
| 2 | `colliderml.simulate()`, preset catalogue, container auto-clone |
| 3 | `colliderml.remote.{submit, wait_for, balance}`, dedup cache |
| 4 | `colliderml.tasks.{get, evaluate, submit}`, tracking metrics, oracle baselines |
| 5 | `huggingface_hub.create_repo`, the `tags: [colliderml]` contract |

## Reference card

```python
import colliderml
from colliderml import remote
from colliderml.tasks.tracking.baselines import noised_oracle_predictions
from huggingface_hub import create_repo, upload_folder

# 1. Load data
frames = colliderml.load("ttbar_pu0", tables=["tracker_hits"], max_events=200)

# 2. Run the pipeline locally
result = colliderml.simulate(channel="higgs_portal", events=2, pileup=5)

# 3. Submit a remote simulation
sub = remote.submit(channel="ttbar", events=10_000, pileup=200)
final = remote.wait_for(sub.request_id)

# 4. Score a tracking submission
preds = noised_oracle_predictions(truth_hits, split_fraction=0.05)
result = colliderml.tasks.submit("tracking", preds)

# 5. Publish a model (standard HF)
create_repo(f"{user}/my-tracker", exist_ok=True)
upload_folder(folder_path="...", repo_id=f"{user}/my-tracker")
```

## Additional features

- Other benchmark tasks (`jets`, `anomaly`, `tracking_latency`,
  `tracking_small`, `data_loading`) include reference baselines and use
  the same `colliderml.tasks.{get, evaluate, submit}` API.
- Custom tasks subclass `colliderml.tasks.BenchmarkTask`, register via
  `@register`, include reference baselines, and are added to the
  backend's task list by an operator.
- The unlisted [operator docs](../internal/overview.md) cover backend
  deployment, SFAPI credentials, admin Space operations, and the
  container image build checklist.
- The backend supports completion webhooks and multi-node sbatch
  templates for `*-benchmark` presets (for CI/CD workflows).

Report issues at
[github.com/OpenDataDetector/ColliderML/issues](https://github.com/OpenDataDetector/ColliderML/issues).

---

## Running the backend yourself {#running-the-backend-yourself}

::: details Operators and contributors (not needed for typical users)

By default, the client connects to the production backend at
`https://colliderml-backend.onrender.com`. For backend development,
integration tests, or a local stack, run it from
[`colliderml-production`](https://github.com/OpenDataDetector/colliderml-production):

```bash
git clone git@github.com:OpenDataDetector/colliderml-production.git
cd colliderml-production/backend
docker-compose up -d          # or podman-compose up -d
export COLLIDERML_BACKEND=http://localhost:8000
```

Grant tutorial credits with the setup script:

```bash
# from the public colliderml repo:
bash scripts/setup_tutorial_env.sh ../colliderml-production/backend your-hf-username
```

By default, the backend runs in mock SFAPI mode: requests complete in
~2 seconds without executing the pipeline. Set `SFAPI_CLIENT_ID` and
`SFAPI_CLIENT_SECRET` for Perlmutter job submission. See the
[operator docs](../internal/sfapi.md).
:::
