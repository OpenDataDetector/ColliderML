# `colliderml.simulate`

API reference for simulation. For container runtimes, caching, and
pipeline stages see [Local Simulation](../guide/simulation.md); for the
SaaS backend see [Remote Simulation](../guide/remote-simulation.md).

## Top-level entry point

### `simulate(...)` → `SimulationResult`

```python
colliderml.simulate(
    *,
    preset: str | Preset | None = None,
    channel: str | None = None,
    events: int | None = None,
    pileup: int | None = None,
    seed: int = 42,
    output_dir: str | Path | None = None,
    image: str | None = None,
    reco_image: str | None = None,
    particle_flow: bool | None = None,
    threads: int | None = None,
    pandora_processes: int | None = None,
    prebuilt_madgraph: bool = True,
    madgraph_process: str | None = None,
    remote: bool = False,
    run_id: str = "0",
    prod_root: str | Path | None = None,
    runtime: str | None = None,
    quiet: bool = False,
) -> SimulationResult
```

Runs the full pipeline for one (channel, events, pileup) configuration.

**Parameter semantics**

- `preset`: name of a bundled preset (see
  [`load_presets()`](#list_presets)) or a [`Preset`](#preset-dataclass)
  instance. Supplies defaults for `channel`, `events`, `pileup`, and
  `particle_flow`.
- Explicit `channel`, `events`, and `pileup` values override the preset;
  pass any subset (e.g. `pileup=40`) to modify a preset.
- `output_dir`: defaults to
  `./colliderml_output/<channel>_pu<pileup>_<events>evt/`.
- `seed`: forwarded to every stage. With more than one thread, runs
  with the same seed are not always identical. Of four `ttbar-pflow-quick`
  runs with seed 42, three gave identical tables; one had the same
  generator output (`merged_events.hepmc3`) but differed from Geant4 on.
- `image`, `reco_image`: sim image (generation, Geant4, ACTS tracking,
  packaging) and reco image (calorimeter digitisation and Pandora). Both
  default to the [pinned versions](#pinned-pipeline-versions).
- `particle_flow`: when `True`, continues after tracking through truth
  particle tables, calorimeter digitisation, Pandora particle flow, and
  final parquet tables under `<output_dir>/parquet/`. Defaults to the
  preset's value, or `False` without a preset. See
  [Local Simulation](../guide/simulation.md#run-the-full-chain).
- `threads`, `pandora_processes`: Geant4/ACTS thread count and concurrent
  Pandora processes. `threads` defaults to the CPUs available to the
  process, at most 8 and at most one per event, and is at least 2 (with one
  thread the pinned sim image's Geant4 step writes every event twice);
  `pandora_processes` defaults to 1. One Pandora process uses about 2 GB
  without pile-up and about 6 GB at pile-up 200.
- `prebuilt_madgraph`: when `True` (the default), downloads the FxFx ttbar
  MadGraph process compiled in the pinned sim image and skips the MadGraph
  Init stage. It applies only with the pinned sim image, the pinned FxFx
  init and generation configs, and the build scripts the process was built
  from. `False` skips the download and compiles the checkout's MadGraph
  configs in the run, which takes hours for FxFx (unless
  `madgraph_process="simple"`).
- `madgraph_process`: what runs when the compiled FxFx process cannot be
  used (failed download, size or sha256 mismatch, another sim image, changed
  MadGraph configs or build scripts). `"auto"`: the simple process, `p p > t t~`
  at NLO without extra jets, compiled in the run in about 5 minutes, with a
  warning at the start of the run. `"compile"`: the checkout's MadGraph
  configs, compiled in the run (hours for FxFx). `"simple"`: always the simple process, without the
  download. `None` (the default) reads `COLLIDERML_MADGRAPH_PROCESS`, else
  `"auto"`. The simple process gives fewer tracks per event: about 46 in our
  tests, 53 with the FxFx process. Local runs only: with `remote=True` an
  explicit value is a `ValueError`. See
  [The MadGraph process](../guide/simulation.md#the-madgraph-process).
- `remote`: when `True`, submits to the SaaS backend instead of running
  locally. Requires `pip install "colliderml[remote]"` and a HuggingFace
  token; see [`colliderml.remote`](./remote.md).
- `run_id`: subdirectory name under `output_dir/runs/`. Non-particle-flow
  runs can share an `output_dir` under different `run_id`s. A
  particle-flow run must keep the default `"0"` and use its own
  `output_dir`. `simulate()` raises `FileExistsError` if the run already
  exists.
- `prod_root`: path to an existing `colliderml-production` checkout.
  Leave `None` for the default auto-clone behaviour.
- `runtime`: forces `"docker"`, `"podman"`, or `"podman-hpc"`;
  auto-detected otherwise.
- `quiet`: when `True`, suppresses per-stage progress messages; stage logs
  are still printed.

**Errors**

- `ValueError`: neither preset nor channel supplied, unknown channel,
  unknown `madgraph_process` (it takes `"auto"`, `"compile"` or `"simple"`),
  or `remote=True` combined with particle flow.
- `ContainerRuntimeError`: no container runtime available and
  `remote=False`.
- `RuntimeError`: a pipeline stage exited non-zero.
- `FileExistsError`: the run already exists in `output_dir`.
- `FileNotFoundError`: the production checkout is missing a stage script
  or config (for the simple process: `pipeline-v0.3.2` and older checkouts).

**Example**

```python
import colliderml

result = colliderml.simulate(
    preset="higgs-portal-quick",
    output_dir="runs/hp10",
    seed=1234,
)
print(result.run_dir)
for fp in result.list_files():
    print(" ", fp.name)
```

## `SimulationResult` dataclass

```python
@dataclass
class SimulationResult:
    channel: str
    events: int
    pileup: int
    output_dir: Path
    run_dir: Path
    stages: list[StageRun]
    remote_request_id: str | None = None
    particle_flow: bool = False
    madgraph_process: str | None = None
    madgraph_prebuilt: bool = False
    madgraph_reason: str | None = None
```

| Field | Meaning |
| :-- | :-- |
| `channel` | Simulated physics channel. |
| `events` | Requested event count (actual may differ slightly for some channels). |
| `pileup` | Pileup level. |
| `output_dir` | Passed output directory (or computed default). |
| `run_dir` | `<output_dir>/runs/<run_id>/`, per-run artefact directory. |
| `stages` | One `StageRun(name, stage, returncode)` per executed stage. |
| `remote_request_id` | Backend request ID (set only when `remote=True`). |
| `particle_flow` | Whether particle flow and final tables were produced. |
| `madgraph_process` | `"fxfx"` (NLO ttbar with up to two extra jets, FxFx merged, as in the released samples), `"simple"` (NLO ttbar without extra jets), `"custom"` (MadGraph init and generation configs that are neither of these pinned ones, from your own pipeline checkout), or `None` for a channel without MadGraph. |
| `madgraph_prebuilt` | `True` when the compiled FxFx process was downloaded instead of compiled in the run. |
| `madgraph_reason` | Why the compiled FxFx process was not used; `None` when it was. |

Properties and methods:

- `parquet_dir`: `<output_dir>/parquet/`, final tables of a particle-flow
  run laid out as `{truth,reco}/<table>/*.parquet`.
- `metadata_path`: `<output_dir>/configs/<run_id>/run_metadata.json`, with
  the library version, channel, events, pile-up, seed, pipeline ref and
  commit, images
  and, under `madgraph`, the three MadGraph fields above. A particle-flow
  run also writes it to `parquet_dir` (with a warning instead if that
  directory is not writable, as with Docker, which writes it as root).
- `list_files()`: sorted `list[Path]` of every file under `run_dir`.
- `tables()`: `dict[str, list[Path]]` of final parquet files by table name
  (`"pfos"`, `"tracks"`, ...); empty without particle flow.

## `Preset` dataclass

```python
@dataclass(frozen=True)
class Preset:
    name: str
    channel: str
    events: int
    pileup: int
    description: str = ""
    particle_flow: bool = False
```

Helper methods:

- `as_dict()`: plain dict view for JSON/YAML serialisation.

## `load_presets() -> dict[str, Preset]` { #list_presets }

Loads the bundled preset catalogue from `presets.yaml` (shipped as package
data for editable installs, wheels, and sdists).

```python
from colliderml.simulate import load_presets
catalogue = load_presets()
for name, preset in sorted(catalogue.items()):
    print(f"{name:25s} {preset.channel:15s} events={preset.events:>6}  pileup={preset.pileup}")
```

## `resolve_preset(name, presets=None) -> Preset`

Looks up a preset by name; raises `ValueError` listing all available names
on a miss.

## Pinned pipeline versions

The production-repo ref and the two container images are pinned together
in `colliderml/simulate/pipeline_config.yaml`, which ships with the
package:

```python
from colliderml.simulate import load_pipeline_config

cfg = load_pipeline_config()
print(cfg.production_ref, cfg.sim_image, cfg.reco_image)
```

| Field | Environment override | Per-call override |
| :-- | :-- | :-- |
| `production_ref` | `COLLIDERML_PRODUCTION_REF` | `prod_root=` (your own checkout) |
| `sim_image` | `COLLIDERML_SIM_IMAGE` | `image=` / `--image` |
| `reco_image` | `COLLIDERML_RECO_IMAGE` | `reco_image=` / `--reco-image` |
| MadGraph process mode | `COLLIDERML_MADGRAPH_PROCESS` | `madgraph_process=` / `--madgraph-process` |
| Download location of the compiled process | `COLLIDERML_MADGRAPH_URL` (for example a `file://` URL) | |

The same file lists, under `madgraph_processes`, the MadGraph processes
compiled in the pinned sim image: a download URL, the sha256 of the file,
and the init config it was built from with that file's sha256. The file is
kept in `<cache>/simulate/madgraph/<sha256>.tgz`. `cfg.madgraph_processes`
holds them as `MadGraphProcess` entries. A file from `COLLIDERML_MADGRAPH_URL`
is checked against the same size and sha256. Under `madgraph_configs` it
lists the sha256 of the init and generation configs of the `fxfx` and
`simple` processes, which name the process of a run
(`cfg.madgraph_configs`).

## Auto-cloning the production repo

The pipeline scripts, YAML stage configs, and container bootstrap script
live in [`OpenDataDetector/colliderml-production`](https://github.com/OpenDataDetector/colliderml-production).
The public library clones that repository on first use into
`<cache>/production/<sha256 of the ref>/`, one checkout per ref, and mounts it inside the
container as `/workspace`. Runs at different refs at the same time each use
their own checkout.

```python
from colliderml.simulate.docker import (
    clone_colliderml_production,
    default_cache_root,
    COLLIDERML_PRODUCTION_REF,
)

print("cache root:", default_cache_root())
print("pinned ref:", COLLIDERML_PRODUCTION_REF)

# Idempotent; fetches if the checkout of this ref already exists.
prod = clone_colliderml_production()
print("cloned to:", prod)
```

To test another branch without editing the library, set
`COLLIDERML_PRODUCTION_REF` before calling `simulate()`.

To force a re-clone, pass `force_refresh=True` to
`clone_colliderml_production`, or delete the checkout so `simulate()`
clones it again. The single checkout of 0.5.1 and older,
`<cache>/colliderml-production/`, is no longer used and can be deleted.

## Container runtime helpers

Exported from `colliderml.simulate.docker`:

| Function | Purpose |
| :-- | :-- |
| `get_container_runtime()` | Return `"docker"`, `"podman-hpc"` or `"podman"`, whichever is found first in that order; raise `ContainerRuntimeError` if none is installed. |
| `runtime_settings(runtime)` | The extra options the runtime needs on this host, with the reason for each (`RuntimeSettings`). Empty for Docker. For Podman: `--security-opt label=disable` with SELinux, `--network host` when rootless Podman cannot open `/dev/net/tun`, `--storage-opt <driver>.ignore_chown_errors=true` without a subordinate UID range, and `--root`/`--runroot` under `$COLLIDERML_CONTAINER_STORAGE`. |
| `check_runtime_available(runtime=None)` | Verify the runtime daemon is reachable (`runtime info`). |
| `check_image_available(image, *, runtime=None)` | Return `True` iff the image is already pulled locally. |
| `pull_image(image=None, *, interactive=True, runtime=None)` | Pull the image (default: the pinned sim image), prompting before the download when running on a tty. Unpacked, the sim image is 6 GB and the reco image 27 GB. |
| `default_cache_root()` | `$COLLIDERML_CACHE`/`simulate` or `~/.cache/colliderml/simulate` if unset. |
| `clone_colliderml_production(cache_root=None, *, ref=None, force_refresh=False)` | Clone or refresh the production repo at `ref` (default: the pinned ref) into its own checkout. |
| `run_pipeline(...)` | Low-level multi-stage runner used by `simulate()`. |

These primitives are primarily for debugging CI failures or writing custom
orchestrators.

## Pipeline introspection

`colliderml.simulate.pipeline` exposes the channel-to-stages mapping used
by `simulate()` for inspecting stages before starting a container:

```python
from colliderml.simulate.pipeline import (
    CHANNEL_STAGES,
    get_channel_stages,
    list_channels,
)

print(list_channels())
for stage in get_channel_stages("ttbar", particle_flow=True):
    print(f"  {stage.name:42s} {stage.image:5s} ({stage.script})")
```

`get_channel_stages(channel)` returns the stages up to tracking;
`particle_flow=True` adds the four stages after it. Each `Stage` names the
image it runs in (`"sim"` or `"reco"`). `generate_stage_manifest` raises
`FileNotFoundError` if the production checkout lacks the config of a stage.

Preview the stage manifest passed to the container runner:

```python
from pathlib import Path
from colliderml.simulate.docker import clone_colliderml_production
from colliderml.simulate.pipeline import generate_stage_manifest

prod = clone_colliderml_production()
for step in generate_stage_manifest("higgs_portal", prod_root=prod):
    print(step["name"], "→", step["config_path"])
```

## See also

- [Local Simulation guide](../guide/simulation.md): running the full chain
- [Remote Simulation guide](../guide/remote-simulation.md): SaaS variant
- [`colliderml.load()`](./loading.md): loading the released dataset
- [Benchmark tasks](./tasks.md): scoring simulated events
