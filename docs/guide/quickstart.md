# Quickstart Guide

## Installation

With pip:

```bash
pip install colliderml
```

From source:

```bash
git clone https://github.com/OpenDataDetector/ColliderML.git
cd ColliderML
pip install -e .
```

## Loading a Dataset

Datasets are hosted on HuggingFace Hub and load via `datasets`.
Configurations are large (`ttbar_pu0_particles` is 223 GB in 1000 shards), so start with one shard:

```python
from datasets import load_dataset

# Load one shard of the ttbar particles dataset (no pileup): 1000 events, 0.2 GB
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/ttbar_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)

print(f"Loaded {len(dataset)} events")
```

This prints `Loaded 1000 events`. Passing the configuration name instead
(`load_dataset("CERN/ColliderML-Release-1", "ttbar_pu0_particles", split="train")`)
downloads all shards. The examples below use `dataset` from this block.

## Local CLI and Loader Workflow

For local analysis, `colliderml.load("ttbar_pu0", max_events=200)` downloads and caches shards on first call, and `colliderml.polars.explode_*` flattens event tables:

```python
import colliderml
from colliderml.polars import explode_particles

# Downloads on first call, reads from the local cache afterwards.
frames = colliderml.load("ttbar_pu0", tables=["particles"], max_events=200)
particles_flat = explode_particles(frames["particles"])
```

See the [Library overview](/library/overview), [CLI download](/library/cli), [Local loading](/library/loading), and [Exploding tables](/library/exploding).

## Generating Events

Run the simulation chain locally in Docker or Podman (generation, Geant4, tracking, and Pandora particle flow), or submit a job to the ColliderML backend:

```python
import colliderml

# Local: needs `pip install "colliderml[sim]"` plus Docker or Podman.
result = colliderml.simulate(preset="ttbar-pflow-quick", output_dir="./ttbar_pflow")
print(result.parquet_dir)                   # the parquet tables land here

# Remote: needs `pip install "colliderml[remote]"` and an HF token.
result = colliderml.simulate(preset="higgs-portal-quick", remote=True)
print(result.remote_request_id)
```

See the [Local Simulation](./simulation.md) and [Remote Simulation](./remote-simulation.md) guides.

## Benchmark Tasks

Added in v0.4.0. Six built-in benchmark tasks (`tracking`, `jets`,
`anomaly`, and three systems tasks) score model predictions:

```python
import colliderml.tasks

# What's available?
print(colliderml.tasks.list_tasks())

# Score local predictions
scores = colliderml.tasks.evaluate("tracking", "my_preds.parquet")
print(scores)

# Upload to the leaderboard (earns credits on new bests)
colliderml.tasks.submit("tracking", "my_preds.parquet")
```

See the [Benchmark Tasks guide](./tasks.md).

## Understanding Dataset Structure

Configurations combine three components:

| Component | Description |
| :-- | :-- |
| Process | Simulated physics process (e.g., `ttbar`, `ggf`, `dihiggs`) |
| Pileup | Pileup condition (e.g., `pu0` for no pileup, `pu200` for 200 pileup) |
| Object Type | Detector data type or hierarchy level |

### Available Configurations

Names follow `{process}_{pileup}_{object_type}`, such as `ttbar_pu0_particles`, `ggf_pu200_calo_hits`, or `dihiggs_pu0_tracks`.

Object types:

- `particles`: truth-level particle information (Monte Carlo truth)
- `tracker_hits`: detector measurements in the tracking system
- `calo_hits`: detector measurements in the calorimeter
- `tracks`: reconstructed particle tracks

### Loading Different Configurations

Shard files are stored under `data/<configuration>/`:

```python
from datasets import load_dataset

def first_shard(config):
    return load_dataset(
        "CERN/ColliderML-Release-1",
        data_files=f"data/{config}/train-00000-of-01000.parquet",
        split="train",
    )

particles = first_shard("ttbar_pu0_particles")        # truth-level particles
tracker_hits = first_shard("ttbar_pu0_tracker_hits")  # tracker hits (detector measurements)
tracks = first_shard("ttbar_pu0_tracks")              # reconstructed tracks
```

## Accessing Event Data

### Single Event

```python
# Get the first event
event = dataset[0]

# Inspect available fields
print("Event fields:", list(event.keys()))

# Access specific fields
for key, value in event.items():
    if hasattr(value, '__len__'):
        print(f"{key}: {len(value)} items")
    else:
        print(f"{key}: {value}")
```

### Batch Loading

```python
# Load first 10 events as a batch
batch = dataset[:10]

# batch is a dictionary where each value is a list
print("Batch keys:", list(batch.keys()))

# Process batch data
for key, values in batch.items():
    if hasattr(values, '__len__'):
        print(f"{key}: batch of {len(values)} events")
```

### Iteration

```python
# Iterate over all events
for event in dataset:
    # Process each event
    print(f"Processing event with {len(event.keys())} fields")

    # Your analysis code here
    break  # Remove this to process all events
```

## Streaming Mode

For datasets that do not fit in memory, enable streaming:

```python
from datasets import load_dataset

# Load in streaming mode
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    "ttbar_pu0_particles",
    split="train",
    streaming=True  # Enable streaming
)

# Iterate without loading everything into memory
for i, event in enumerate(dataset):
    if i >= 10:  # Process first 10 events
        break
    print(f"Event {i}: {list(event.keys())}")
```

## Available Physics Processes

First-shard examples for each process:

### Top Quark Pair Production (ttbar)

```python
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/ttbar_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)
```

### Gluon-Gluon Fusion / Higgs (ggf)

```python
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/ggf_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)
```

### Di-Higgs Production (dihiggs)

```python
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/dihiggs_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)
```

All configurations are listed on the [CERN/ColliderML-Release-1 dataset page](https://huggingface.co/datasets/CERN/ColliderML-Release-1).

## Data Inspection Example

```python
from datasets import load_dataset
import numpy as np

# Load one shard
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/ttbar_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)

print(f"\nDataset Information:")
print(f"  Total events: {len(dataset)}")
print(f"  Features: {dataset.features}")

# Inspect first event
event = dataset[0]
print(f"\nFirst Event Structure:")

for key, value in event.items():
    print(f"  {key}:")
    print(f"    Type: {type(value)}")

    # Columns other than event_id hold one list per event
    if isinstance(value, list):
        value = np.asarray(value)
        print(f"    Shape: {value.shape}")
        print(f"    Dtype: {value.dtype}")

        # Print statistics for numeric arrays
        if np.issubdtype(value.dtype, np.number) and value.size > 0:
            print(f"    Range: [{np.min(value):.3f}, {np.max(value):.3f}]")
            print(f"    Mean: {np.mean(value):.3f}")
```

## Using with PyTorch or TensorFlow

### PyTorch

```python
from datasets import load_dataset

dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    data_files="data/ttbar_pu0_particles/train-00000-of-01000.parquet",
    split="train",
)

# Convert to PyTorch format
dataset.set_format(type="torch", columns=["event_id", "px", "py", "pz"])

# Use with PyTorch DataLoader. Events have different numbers of particles,
# so keep each batch as a list of events instead of stacking them.
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=list)
batch = next(iter(dataloader))
print(len(batch), batch[0]["px"].shape)
```

With the default `collate_fn` the `DataLoader` fails on the first batch
(`stack expects each tensor to be equal size`), because every column except
`event_id` has a different length in each event.

### TensorFlow

```python
# Convert to TensorFlow format
tf_dataset = dataset.to_tf_dataset(
    columns=['your_feature_columns'],
    batch_size=32,
    shuffle=True
)
```

## See Also

- Load, explode, and process tables with the [library](/library/overview)
- Download cache paths: [Cache location](/library/cli#cache-location)
- [Platform tutorial](./tutorial.md) and [exploration notebook](https://github.com/OpenDataDetector/ColliderML/blob/main/notebooks/colliderml_loader_exploration.ipynb)

## Getting Help

Report issues on [GitHub Issues](https://github.com/OpenDataDetector/ColliderML/issues) or consult the [CERN/ColliderML-Release-1 dataset page](https://huggingface.co/datasets/CERN/ColliderML-Release-1).
