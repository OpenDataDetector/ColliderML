# `colliderml.tasks`

API reference for the benchmark task registry. For task definitions,
eval splits, and the leaderboard workflow, see
[Benchmark Tasks](../guide/tasks.md).

Install the `tasks` extra for the reference baselines:

```bash
pip install "colliderml[tasks]"
```

The registry and local scoring work with the base install; only the BDT
and IsolationForest baselines require scikit-learn.

## Registry

### `list_tasks() -> list[str]`

Returns every registered task name, sorted alphabetically.

```python
>>> import colliderml.tasks
>>> colliderml.tasks.list_tasks()
['anomaly', 'data_loading', 'jets', 'tracking', 'tracking_latency', 'tracking_small']
```

### `get(name: str) -> BenchmarkTask`

Returns a fresh instance of the task registered under ``name``.
Raises `ValueError` with the full list of available names on a miss.

### `register(cls: type[BenchmarkTask]) -> type[BenchmarkTask]`

Class decorator that registers a [`BenchmarkTask`](#benchmarktask-abc)
subclass (used internally by task modules and externally by plugins).
Raises `ValueError` at import time on duplicate `name` values.

```python
from colliderml.tasks import BenchmarkTask, register

@register
class MyTask(BenchmarkTask):
    name = "my_task"
    dataset = "ttbar_pu0"
    eval_event_range = (95_000, 100_000)
    inputs = ["tracks"]
    metrics = ["my_metric"]
    higher_is_better = {"my_metric": True}

    def load_eval_inputs(self):
        return self.load(tables=self.inputs, event_range=self.eval_event_range)

    def validate_predictions(self, preds):
        ...

    def score(self, preds):
        return {"my_metric": 0.42}
```

## Evaluation

### `evaluate(task_name, predictions) -> dict[str, float]`

Runs `validate_predictions()` and `score()` on the registered task.

```python
scores = colliderml.tasks.evaluate("tracking", "my_tracks.parquet")
```

`predictions` accepts:

- a path (`str` or `pathlib.Path`) to a parquet file
- an existing `pyarrow.Table`
- a `pandas.DataFrame`

Anything else raises `TypeError`.

### `submit(task_name, predictions, *, backend_url=None) -> dict`

Uploads predictions to the backend leaderboard and returns its response
(typically `{'scores': ..., 'credits_earned': ...}`).

Requires the `remote` extra (`pip install 'colliderml[remote]'`) and a
HuggingFace token; see [`colliderml.remote`](./remote.md). Non-2xx
responses raise `RuntimeError` with the backend's error message
verbatim.

Submission steps:

1. Coerce `predictions` to a pyarrow Table.
2. Validate locally (raises `ValueError` on invalid input before uploading).
3. Score locally and attach the preview to the multipart body.
4. POST the parquet bytes to
   `POST /v1/benchmark/<task_name>/submit` with the HF bearer token.
5. Return the backend's JSON body.

## `BenchmarkTask` ABC { #benchmarktask-abc }

Base class for every task. Subclasses set the following class
attributes:

| Attribute | Type | Meaning |
| :-- | :-- | :-- |
| `name` | `str` | Identifier used in URLs, the CLI, the leaderboard, and the registry. |
| `dataset` | `str` | `<channel>_<pileup>` key like `"ttbar_pu200"`. |
| `eval_event_range` | `tuple[int, int]` | Half-open range of event IDs withheld for scoring. |
| `inputs` | `list[str]` | Table names the task exposes to the model. |
| `metrics` | `list[str]` | Metric names in display order (first is primary). |
| `higher_is_better` | `dict[str, bool]` | Per-metric direction. Defaults to `True`. |

Subclasses must implement:

- `load_eval_inputs() -> dict[str, pa.Table]`: return the held-out
  eval data as pyarrow Tables.
- `validate_predictions(preds: pa.Table) -> None`: raise `ValueError`
  if the submission is malformed.
- `score(preds: pa.Table) -> dict[str, float]`: compute every metric.

The base class provides a `load()` helper for use inside
`load_eval_inputs()` and `score()`:

```python
def load(
    self,
    *,
    tables: list[str],
    dataset: str | None = None,
    max_events: int | None = None,
    event_range: tuple[int, int] | None = None,
) -> dict[str, pa.Table]: ...
```

`dataset` defaults to `self.dataset`; override it for multi-dataset
tasks such as anomaly detection. Missing parquets are downloaded via
[`colliderml.core.hf_download`](./loading.md) before calling
[`colliderml.core.loader.load_tables`](./loading.md).

`is_better(metric, new, current) -> bool` uses `higher_is_better` to
check whether a submission beats a prior best.

## Per-task details

### `tracking` (`TrackingTask`)

- Dataset: `ttbar_pu200`
- Eval range: `(90_000, 100_000)`
- Inputs: `tracker_hits`
- Metrics: `trackml_eff`, `fake_rate`, `dup_rate`, `physics_eff_pt1`
- Higher is better: `trackml_eff`, `physics_eff_pt1`
- Required prediction schema: `event_id`, `hit_id`, `track_id`

`physics_eff_pt1` is 0 unless predictions include `majority_particle_id`
(a particle counts as found when it is the `majority_particle_id` of any
row). `COLLIDERML_TRACKING_DATASET` (e.g. `ttbar_pu0`) and
`COLLIDERML_TRACKING_EVAL_RANGE` (`start:end`) override the dataset and
eval range for local scoring.

The primary metric is TrackML weighted efficiency: summed hit weights
across correctly reconstructed tracks divided by total hit weight. A
track is correct when a majority of its hits come from one particle, and
that particle contributes ≥ 50% of its hits to the track.

### `jets` (`JetClassificationTask`)

- Dataset: `ttbar_pu0`
- Eval range: `(90_000, 100_000)`
- Inputs: `tracks`, `calo_hits`
- Metrics: `btag_auc`, `light_rej_70`, `c_rej_70`
- Required prediction schema: `event_id`, `jet_id`, `prob_b`, `prob_c`,
  `prob_light` (probabilities must sum to 1 per row, ±0.02)

Release 1 has no jet table and no jet flavour truth, so this task cannot
be scored yet: `load_truth()`, and with it `evaluate("jets", ...)` and
`submit("jets", ...)`, raises `NotImplementedError` until a release ships
jet truth (planned for Release 2). `available` is `False` until then.

`score(preds, truth=None)` joins predictions to the truth table
(`event_id`, `jet_id`, `flavour` in `b`, `c`, `light`) on
`(event_id, jet_id)`, so row order does not matter. A predicted jet with
no truth jet raises `ValueError`, as do duplicate `(event_id, jet_id)`
rows. `light_rej_70` and `c_rej_70` are `1 / efficiency` of light and of
c jets on `prob_b` at 70% b-jet efficiency.

### `anomaly` (`AnomalyDetectionTask`)

- Dataset: virtual `mixed_sm_bsm` (3 SM + 3 BSM channels of Release 1)
- Eval set: source events `[0, 1000)` of each channel, 6000 events in all,
  with task-level `event_id` in `[0, 6000)`
- Inputs: `tracks`, `calo_hits`
- Metrics: `auroc`, `sig_eff_1fpr`
- Required prediction schema: `event_id` (task-level), `anomaly_score`

SM channels: `ttbar_pu0`, `ggf_pu0`, `dihiggs_pu0`.
BSM channels: `higgs_portal_pu0`, `hidden_valley_pu0`, `zprime_pu0`.

`eval_index()` returns the eval set as a table of task-level `event_id`,
source `channel`, `source_event_id` and `is_anomaly`. The task-level ids
come from a fixed shuffle, so an id does not give away the channel. The
label of each event is taken from its source channel in this table; a
`channel` column in the predictions is ignored. Scores are computed on
the submitted events; ids outside `[0, 6000)` and duplicate ids raise
`ValueError`. Source events from 1000 on are training data.

`load_eval_inputs()` returns `{"tracks": ...}` with the tracks of all
channels keyed by task-level `event_id`. It skips channels it cannot
load, so it still runs when only some channels are cached locally.

### `tracking_latency` (`TrackingLatencyTask`)

- Dataset: `ttbar_pu200`
- Eval range: `(99_000, 100_000)` (1000 events)
- Metrics: `wallclock_s`, `events_per_sec`
- Required schema: 1-row table with `wallclock_s`, `n_events`

Users report measured wall-clock time; the backend re-runs the code in a
standardised container for canonical numbers.

### `tracking_small` (`TrackingSmallModelTask`)

- Dataset: `ttbar_pu200`
- Eval range: `(90_000, 100_000)`
- Metrics: `trackml_eff`, `n_params`, `tier`
- Required schema: tracking predictions plus a constant `n_params` column

Parameter tiers: tier 1 < 10k, tier 2 < 100k, tier 3 < 1M, tier 4 does
not qualify. The leaderboard sorts by tier (smaller first), then by
TrackML efficiency within a tier.

### `data_loading` (`DataLoadingTask`)

- Dataset: `ttbar_pu200`
- Eval range: `(0, 10_000)`
- Metrics: `events_per_sec_local`, `events_per_sec_streaming`
- Required schema: 1-row table with `local_seconds`, `streaming_seconds`,
  `n_events`

## Reference baselines

Three reference baselines ship as Python modules:

| Baseline | Module | Dependency | Purpose |
| :-- | :-- | :-- | :-- |
| CKF (tracking) | `colliderml.tasks.tracking.baselines.ckf` | none | Converts the tracks table of a `colliderml simulate` run into the task's schema, with `majority_particle_id` |
| GBDT (jets) | `colliderml.tasks.jets.baselines.bdt` | scikit-learn | Shallow gradient-boosted trees on per-event kinematics |
| IsoForest (anomaly) | `colliderml.tasks.anomaly.baselines.isoforest` | scikit-learn | Unsupervised anomaly detection on per-event features |

All three expose `main()` and `--help`. Importing scikit-learn is
deferred inside the baseline scripts, so `tasks` remains importable
without scikit-learn installed.

## Internal helpers

- `colliderml.tasks.parse_dataset_name(name)`: splits `"ttbar_pu200"`
  into `("ttbar", "pu200")`.
- `colliderml.tasks.load_task_data(dataset, *, tables, max_events=None, event_range=None)`:
  function called by `BenchmarkTask.load()`.

## See also

- [Benchmark Tasks guide](../guide/tasks.md): task concepts and leaderboard workflow
- [`colliderml.load`](./loading.md): low-level loader used by tasks
- [`colliderml.remote`](./remote.md): SaaS client used by `submit()`
- [Leaderboard Space](https://huggingface.co/spaces/murnanedaniel/colliderml-leaderboard): live rankings
