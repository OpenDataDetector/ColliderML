# Benchmark Tasks

Each benchmark task defines a dataset (e.g. ``ttbar_pu200``), a held-out
eval range of event IDs excluded from training, the permitted input
tables, and a set of metrics with directions (higher-is-better or
lower-is-better).

For the API reference, see [`colliderml.tasks`](../library/tasks.md).

## Task catalogue

| Task name | Dataset | Inputs | Primary metric | What it measures |
| :-- | :-- | :-- | :-- | :-- |
| `tracking` | `ttbar_pu200` | `tracker_hits` | `trackml_eff` | Track reconstruction quality |
| `jets` | `ttbar_pu0` | `tracks`, `calo_hits` | `btag_auc` | Jet flavour tagging (b / c / light). Not scorable yet: needs Release 2 jet truth |
| `anomaly` | mixed SM + BSM (`pu0`) | `tracks`, `calo_hits` | `auroc` | BSM event detection against SM background |
| `tracking_latency` | `ttbar_pu200` | `tracker_hits` | `events_per_sec` | Inference throughput for tracking |
| `tracking_small` | `ttbar_pu200` | `tracker_hits` | `trackml_eff` per tier | Tracking under a parameter budget |
| `data_loading` | `ttbar_pu200` | `tracker_hits` | `events_per_sec_local` | Raw data loading throughput |

List tasks in Python:

```python
import colliderml.tasks
print(colliderml.tasks.list_tasks())
```

## Installing the task runner

The task registry and local scoring are included in the base install.
Install the `tasks` extra only to run the scikit-learn reference
baselines (BDT for jets, IsolationForest for anomaly detection):

```bash
pip install "colliderml[tasks]"
```

## Scoring contract

Each task instance exposes three methods:

- `load_eval_inputs()`: returns the held-out eval data as a dict of
  pyarrow Tables (used by inference pipelines and by the backend to run
  baselines).
- `validate_predictions(preds)`: raises `ValueError` on wrong columns,
  sums, or coverage. Run locally before uploading.
- `score(preds)`: returns ``{metric_name: value}``.

`colliderml.tasks.evaluate` chains validation and scoring:

```python
import colliderml.tasks

scores = colliderml.tasks.evaluate("tracking", "my_tracks.parquet")
print(scores)
# {'trackml_eff': 0.87, 'fake_rate': 0.03, 'dup_rate': 0.04, 'physics_eff_pt1': 0.92}
```

Local scoring downloads truth tables for the full eval range. For
`tracking`, that is `tracker_hits` and `particles` for the last tenth of
`ttbar_pu200` (about 150 GB). To test on a smaller slice, set
`COLLIDERML_TRACKING_EVAL_RANGE` (e.g. `90000:90050`) before creating
the task; `validate_predictions` then checks coverage of that range.

## Eval splits

Each task withholds an event ID range (``eval_event_range``) for scoring.
A valid submission must cover at least half of that range (allowing
partial submissions during iteration), while leaderboard credit awards
require full coverage.

Load the eval events with `load()`:

```python
task = colliderml.tasks.get("tracking")
hits = task.load(tables=["tracker_hits"], event_range=task.eval_event_range)
# hits["tracker_hits"] is a pyarrow Table with events 90_000..100_000
```

Train only on events outside `eval_event_range`.

## Submitting to the leaderboard

To earn credits and appear on the public leaderboard, submit predictions
to the backend:

```python
import colliderml.tasks

result = colliderml.tasks.submit("tracking", "my_tracks.parquet")
print(result["scores"])         # backend's canonical scores
print(result["credits_earned"]) # non-zero if you beat a previous best
```

Submission requires the `remote` extra (for `requests`) and a
HuggingFace token (see
[Remote Simulation](./remote-simulation.md#prerequisites)). The backend
re-scores submissions against a held-out truth set not bundled with the
library and awards credits for new best scores.

## Reference baselines

Run each task's reference baseline as a Python module:

```bash
# CKF baseline for the tracking task: converts the tracks table of a
# `colliderml simulate` run into the task's parquet schema.
python -m colliderml.tasks.tracking.baselines.ckf \
    --run-dir ./colliderml_output/ttbar_pu200_100evt/runs/0 \
    --output ckf_preds.parquet

# GBDT baseline for jet classification (stops with an error until a
# release ships jet flavour truth)
python -m colliderml.tasks.jets.baselines.bdt \
    --channel ttbar_pu0 --max-events 1000 --output bdt_preds.parquet

# IsolationForest baseline for anomaly detection
python -m colliderml.tasks.anomaly.baselines.isoforest \
    --output iso_preds.parquet
```

The BDT and IsolationForest baselines require scikit-learn. The CKF
baseline requires a completed `colliderml simulate` run (see
[Local Simulation](./simulation.md)).

## Systems tasks vs. physics tasks

The physics tasks (`tracking`, `jets`, `anomaly`) score model output
against truth. The systems tasks (`tracking_latency`, `tracking_small`,
`data_loading`) measure wall-clock time, parameter count, and I/O
throughput. Accuracy alone does not determine deployability: a 10 GB
transformer cannot replace a 10 kB network achieving 95% of its score at
collider trigger latencies.

## See also

- [API reference](../library/tasks.md): function signatures
- [Remote simulation](./remote-simulation.md): generating training data
- [Leaderboard](https://huggingface.co/spaces/murnanedaniel/colliderml-leaderboard)
  (deployed from `spaces/leaderboard/`)
- New tasks or baselines can be added via PR (contributors earn credits).
