# Installation

## Requirements

- Python 3.10 or newer
- pip or conda

## Install from PyPI

```bash
pip install colliderml
```

Core dependencies:
- `datasets`, `huggingface_hub`: HuggingFace Hub downloads
- `polars`, `pyarrow`, `pandas`: parquet table reading and processing
- `numpy`, `pyyaml`, `h5py`

## Install from Source

For development or unreleased changes:

```bash
# Clone the repository
git clone https://github.com/OpenDataDetector/ColliderML.git
cd ColliderML

# Install in development mode
pip install -e .
```

### Optional feature sets (`extras`)

Optional extras keep the base install small:

```bash
# Run simulation pipelines locally (requires Docker or Podman separately)
pip install "colliderml[sim]"

# Submit simulation jobs to the SaaS backend (no Docker needed)
pip install "colliderml[remote]"

# Reference baselines for the benchmark task runner (brings scikit-learn)
pip install "colliderml[tasks]"

# Development tools (testing, formatting, linting, type-checking)
pip install "colliderml[dev]"
```

- `sim`: Python dependencies for driving the container runtime. Container
  images and supporting data (about 40 GB with particle flow) download on
  first use of `colliderml.simulate()`. See [Local Simulation](./simulation.md).
- `remote`: installs `requests` for `colliderml.remote.submit`, `status`,
  `balance`, and `colliderml.simulate(remote=True)`. Requires a
  HuggingFace account and token. See [Remote Simulation](./remote-simulation.md).
- `tasks`: installs `scikit-learn` for the reference baselines (GBDT for
  jets, IsolationForest for anomaly detection). The task registry and
  local scoring work with the base install. See [Benchmark Tasks](./tasks.md).
- `dev`: `pytest`, `pytest-cov` (testing), `black` (formatting), `ruff`
  (linting), `mypy` (type checking).

## Using Conda

```bash
# Create a new environment
conda create -n colliderml python=3.11
conda activate colliderml

# Install ColliderML
pip install colliderml
```

## Verify Installation

```python
import colliderml
print(f"ColliderML version: {colliderml.__version__}")

# Read one event without downloading the whole dataset
from datasets import load_dataset
dataset = load_dataset(
    "CERN/ColliderML-Release-1",
    "ttbar_pu0_particles",
    split="train",
    streaming=True,
)
event = next(iter(dataset))
print(f"Successfully loaded event {event['event_id']} with {len(event['particle_id'])} particles")
```

This prints `Successfully loaded event 0 with 1846 particles`. Omit
`streaming=True` only if you want the full configuration on disk:
`ttbar_pu0_particles` alone is 223 GB.

## Troubleshooting

### HuggingFace Hub Access

ColliderML datasets are public and require no authentication. If
connection issues occur:

1. Check your internet connection.
2. Set a HuggingFace cache directory:
   ```bash
   export HF_HOME=/path/to/cache
   ```
3. See the [HuggingFace datasets documentation](https://huggingface.co/docs/datasets).

### Python Version Issues

ColliderML requires Python 3.10 or newer:

```bash
python --version
```

Use conda or pyenv if the system Python is older.

## See also

- [Quickstart Guide](./quickstart.md)
- [Understanding Dataset Structure](./quickstart.md#understanding-dataset-structure): dataset layout and organisation
