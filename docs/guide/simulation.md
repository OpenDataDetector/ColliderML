# Local Simulation

ColliderML can generate new events on your own machine with the same chain
that produced the released dataset:

1. MadGraph and Pythia8 generate the events (Pythia8 alone for the Pythia-only channels).
2. Geant4 simulates the Open Data Detector (ODD), through DDSim.
3. ACTS digitises the tracker, finds and fits tracks, and reconstructs primary vertices.
4. The calorimeter hits are digitised and Pandora builds clusters and particle-flow objects.
5. Everything is written as parquet tables with the layout of the released dataset.

Every stage runs in a container: steps 1 to 3 in the OpenDataDetector
software image, step 4 in the ColliderML reconstruction image. You need
Python and Docker or Podman, and no physics software of your own.

You can stop after step 3 (tracking only), which skips the reconstruction
image and is quicker to set up.

This page covers running the chain on your own workstation or on a node of
a shared cluster. To hand the work to the ColliderML backend instead, see
[Remote Simulation](./remote-simulation.md).

## When to run locally

| Use local simulation when | Use remote simulation when |
| :-- | :-- |
| You want tight iteration on a few events | You need >100 events with pile-up |
| You have Docker or Podman and the disk space below | You do not have a container runtime |
| You want offline reproducibility | You want someone else to pay the compute bill |
| You need particle flow (remote runs stop after tracking) | You only need tracks |

## What you need

| | |
| :-- | :-- |
| Software | Python 3.10 or newer, `git`, and Docker, Podman or `podman-hpc` (see [HPC systems](#on-an-hpc-system-with-podman-hpc) and [CERN lxplus](#on-cern-lxplus)) |
| CPU | x86-64 with AVX2. ARM machines, Apple Silicon included, are not supported |
| Disk | About 40 GB with particle flow: the two images take 6 GB and 27 GB once unpacked, the Geant4 data 2 GB, the compiled MadGraph process 0.4 GB, and ten events without pile-up 0.5 GB. Tracking only: about 10 GB |
| Memory | In ten events without pile-up the largest process used 3.3 GB (Geant4 with 8 threads; 2.2 GB with 2). Pile-up needs much more, see [below](#more-events-more-pile-up) |
| Network | For the first run, to download the images, the pipeline code and the Geant4 data. Later runs reuse the local copies |

The timings and memory numbers on this page come from one machine (a node of
NERSC Perlmutter, AMD EPYC 7763, with `podman-hpc`). They show what to
expect; they are not tested minimum requirements.

## Install

```bash
pip install "colliderml[sim]"
```

Particle flow needs `colliderml` 0.5.0 or later: `colliderml list-presets`
must show `ttbar-pflow-quick`. The download of the compiled MadGraph process
and the Podman settings below need 0.5.1, the choice of
[MadGraph process](#the-madgraph-process) and `run_metadata.json` need 0.5.2.

## Run the full chain

```bash
colliderml simulate --preset ttbar-pflow-quick --output ./ttbar_pflow
```

or from Python:

```python
from colliderml.simulate import simulate

result = simulate(preset="ttbar-pflow-quick", output_dir="./ttbar_pflow")
print(result.parquet_dir)
```

This runs ten ttbar events without pile-up. The stages are printed as they
run, each followed by its own log (not shown here):

```
Downloading the compiled MadGraph process (382 MB) from https://github.com/...
Running ttbar pipeline (10 events, pileup=0, particle flow) ...
  [1/8] MadGraph Generation ...
  [1/8] MadGraph Generation: done
  [2/8] Pythia Generation ...
  [2/8] Pythia Generation: done
  ...
  [8/8] Parquet Packaging ...
  [8/8] Parquet Packaging: done
Done. Output: /path/to/ttbar_pflow/runs/0
MadGraph process: fxfx (downloaded); see /path/to/ttbar_pflow/configs/0/run_metadata.json
  digi_provenance.json (0.0 MB)
  edm4hep.root (41.9 MB)
  ...
Tables: /path/to/ttbar_pflow/parquet
  truth_tracks
  ...
```

The stages in between are Detector Simulation,
Digitization & Reconstruction, Truth Particle Tables, Calorimeter
Digitization & Particle Flow, and Calorimeter & Particle Flow Tables. The
logs of Detector Simulation and Digitization & Reconstruction contain
`Error in cling::AutoLoadingVisitor::InsertIntoAutoLoadingState` lines from
ROOT; in our runs they did not affect the output.

The output directory must be new: `simulate` stops if it already holds a run.

For tracking only, leave out particle flow:

```bash
colliderml simulate --preset ttbar-quick --output ./ttbar_tracks
```

This stops after Digitization & Reconstruction and does not need the
reconstruction image.

## What happens on the first run

1. The container runtime is detected: `docker`, then `podman-hpc`, then
   `podman`. `--runtime` (or `runtime=`) chooses one. For Podman, also
   when it is installed as `docker`, the options this host needs are chosen
   and printed (see [Podman settings](#podman-settings)).
2. You are asked before each image is pulled. In a non-interactive session
   the pull goes ahead.
3. The pipeline code (`colliderml-production`) is cloned into
   `~/.cache/colliderml/simulate/production/<ref>/`, at the version this
   release of the library is pinned to.
4. For ttbar, the MadGraph process compiled in the pinned sim image (382 MB)
   is downloaded into the same cache and checked against its sha256. The
   MadGraph Init stage, which compiles it, is then skipped. If the download
   fails, see [The MadGraph process](#the-madgraph-process).
5. The Geant4 physics data (about 2 GB) is downloaded into the same cache.
6. The stages run, and a `SimulationResult` with the output paths is returned.

Steps 2 to 5 happen once; later runs start with the stages.

## The MadGraph process

The ttbar events come from one of two MadGraph processes:

| Process | Generator settings | Compiling it |
| :-- | :-- | :-- |
| `fxfx` | `p p > t t~` with up to two extra jets at NLO, FxFx merged, as in the released samples | Hours (13 h for one of the released campaigns). The library downloads a compiled copy instead |
| `simple` | `p p > t t~` at NLO without extra jets, the ttbar process of 0.5.0 | About 5 minutes, in the run |

The compiled `fxfx` process cannot be used when the download fails, when the
file has another size or sha256 than the pinned one, with another sim image
(`--image`), or with pipeline code whose MadGraph configs or build
scripts differ from the ones it was built with. What happens then depends on
`madgraph_process=` in Python, `--madgraph-process` on the command line, or
the environment variable `COLLIDERML_MADGRAPH_PROCESS`:

| Value | Compiled process usable | Not usable |
| :-- | :-- | :-- |
| `auto` (default) | `fxfx`, downloaded | `simple`, with a warning |
| `compile` | `fxfx`, downloaded | `fxfx`, compiled in the run (hours) |
| `simple` | `simple`, nothing downloaded | `simple` |

With `auto`, the run prints the warning once, before the first stage:

```
warning: the compiled FxFx ttbar MadGraph process cannot be used: the download failed (ECONNREFUSED).
  This run uses the simple process instead: p p > t t~ at NLO without extra jets,
  compiled in the run (about 5 minutes). Its events have fewer tracks: about 46 per
  event against 53 with the FxFx process in our tests, and 62 in the released samples.
  To compile the FxFx process instead (hours), use madgraph_process="compile",
  --madgraph-process compile or COLLIDERML_MADGRAPH_PROCESS=compile.
```

For comparisons with the released data, use the `fxfx` process.
`--build-madgraph` (`prebuilt_madgraph=False`) skips the download and
compiles the `fxfx` process; with `--madgraph-process simple` the simple
process runs instead. The choice applies to local runs only.

The process a run used is in `result.madgraph_process`, `"fxfx"` or
`"simple"`, named by the sha256 of its MadGraph init and generation configs.
A run whose configs are neither of the pinned ones, from your own pipeline
checkout, is recorded as `"custom"`. `result.madgraph_prebuilt` says whether
it was downloaded, and
`result.madgraph_reason` why the download was not used. The same fields are
under `madgraph` in `run_metadata.json`, next to the stage configs in
`configs/0/` and, for a particle-flow run, next to the tables in `parquet/`.

### Behind a firewall or offline

The compiled process comes from a GitHub release asset: one HTTPS request to
`github.com`, redirected to a GitHub download host. Where that is blocked,
download the file on another machine. Its URL is in the library:

```bash
python -c "from colliderml.simulate import load_pipeline_config as c; print(c().madgraph_processes['ttbar'].url)"
```

Copy it to the machine and point the run at it:

```bash
export COLLIDERML_MADGRAPH_URL=file:///path/to/madgraph_process_docker_test_ttbar_v1_fxfx_sw-pr8.tgz
colliderml simulate --preset ttbar-pflow-quick --output ./ttbar_pflow
```

The file is checked against the pinned size and sha256 and copied into the
cache, so later runs need neither the variable nor the file. The first run
also downloads the images, the pipeline code and the Geant4 data.

## How long it takes

We ran `ttbar-pflow-quick` on a Perlmutter CPU node (128 cores) with the
images already pulled. The first run started with an empty cache, so its
whole-run time includes the clone of the pipeline code and the downloads of
the MadGraph process and the Geant4 data. The 0.5.0 column is the same
preset with `colliderml` 0.5.0, which compiled the MadGraph process, used
two threads and generated ttbar without extra jets:

| Stage | 0.5.0 | 0.5.1 | Largest process (0.5.1) |
| :-- | --: | --: | --: |
| MadGraph Init | 4 min 50 s | downloaded | |
| MadGraph Generation | 14 s | 50 s | 1.2 GB |
| Pythia Generation | under 1 s | under 1 s | 0.3 GB |
| Detector Simulation | 2 min 18 s | 1 min 18 s | 3.3 GB |
| Digitization & Reconstruction | 13 s | 14 s | 2.6 GB |
| Truth Particle Tables | 2 s | 2 s | 0.4 GB |
| Calorimeter Digitization & Particle Flow | 13 s | 14 s | 2.1 GB |
| Calorimeter & Particle Flow Tables | 4 s | 5 s | 0.5 GB |
| Parquet Packaging | 2 s | 2 s | 0.6 GB |
| Whole run, first run in a new cache | 10 min 52 s | 5 min 34 s | |
| Whole run, second run | | 4 min 17 s | |

With 0.5.1, Geant4 and ACTS used 8 threads. On the same events with two
threads, Detector Simulation took 2 min 39 s. MadGraph Generation takes
longer than in 0.5.0 because it generates 50 events of the merged process
for the ten that are kept, and compiles its shower interface in every run.
It uses every core it finds; with 16 it took the same time on this node.

On lxplus the same preset took the times below, each the first run in a
new cache. The 16 cores of the node were shared with other users; the load
average was between 10 and 17 during the 0.5.1 run:

| Stage | 0.5.0 | 0.5.1 |
| :-- | --: | --: |
| MadGraph Init | 8 min 14 s | downloaded |
| MadGraph Generation | 44 s | 1 min 40 s |
| Pythia Generation | 18 s | 8 s |
| Detector Simulation | 4 min 27 s | 2 min 19 s |
| Digitization & Reconstruction | 38 s | 31 s |
| Truth Particle Tables | 7 s | 3 s |
| Calorimeter Digitization & Particle Flow | 2 min 45 s | 44 s |
| Calorimeter & Particle Flow Tables | 35 s | 29 s |
| Parquet Packaging | 6 s | 5 s |
| Whole run | 23 min 13 s | 10 min 26 s |

Times on lxplus vary between runs. Two earlier 0.5.1 runs on the same node
took 24 and 17 minutes, the second with the cache already filled. Apart from the stages, a
first run spends about 6 minutes inside the first container on the Geant4
data, and every stage spends half a minute to a minute starting its
container and setting up its environment, against about 10 s on Perlmutter.

Most of the Pandora stage there is the start-up of ROOT in the
reconstruction image. Right after the image was pulled, one `podio-dump` in
a fresh container took 67 s on lxplus, against about 1 s on Perlmutter. Once
the image files were in the page cache it took 9 s.

Wall time and peak memory of every stage of your own run are written to
`<output>/pipeline_timing.csv`.

## What comes out

```
ttbar_pflow/
├── parquet/
│   ├── truth/
│   │   ├── particles/            # every particle of the event (generator and Geant4)
│   │   ├── generator_particles/  # generator history of the hard scatter
│   │   └── tracker_simhits/      # Geant4 tracker hits
│   ├── reco/
│   │   ├── tracker_hits/         # digitised tracker clusters
│   │   ├── tracks/               # ACTS tracks (CKF, ambiguity-resolved)
│   │   ├── truth_tracks/         # tracks fitted on truth-assigned hits
│   │   ├── vertices/             # primary vertices (AMVF)
│   │   ├── calo_cells/           # digitised calorimeter cells
│   │   ├── calo_clusters/        # Pandora clusters
│   │   └── pfos/                 # Pandora particle-flow objects
│   └── run_metadata.json         # versions, images and MadGraph process of the run
├── runs/0/                       # intermediate files of every stage (HepMC, EDM4hep, ROOT)
├── configs/0/                    # the stage configs this run used, and run_metadata.json
├── docker_test/                  # the compiled MadGraph process
└── pipeline_timing.csv
```

A tracking-only run has `particles`, `tracker_simhits`, `tracker_hits`,
`tracks` and `truth_tracks`, in `runs/0/`.

For ten events without pile-up the tables take 21 MB and the intermediate
files 207 MB. The MadGraph process in `docker_test/` is 382 MB; where the
cache and the output directory are on the same file system it is a hard
link to the cached copy and takes no extra space. Only `parquet/` is needed
for analysis.

Each table has one row per event. Every column except `event_id` is a list
with one entry per object. The tables are linked by ids within an event:

| From | Column | Points to |
| :-- | :-- | :-- |
| `tracks` | `hit_ids` | position in the event's `tracker_hits` lists (0-based) |
| `tracks` | `majority_particle_id` | `particles.particle_id` |
| `tracker_hits` | `particle_ids` | `particles.particle_id` |
| `pfos` | `track_ids` | `tracks.track_id` |
| `pfos` | `cluster_ids` | `calo_clusters.cluster_id` |
| `calo_clusters` | `cell_ids` | `calo_cells.cell_id` |
| `calo_cells` | `contrib_particle_ids` | `particles.particle_id` |

When you join:

- A track without a majority particle has `majority_particle_id = 2**64 - 1`.
- `generator_particles` is a subset of `particles` with the same
  `particle_id`: the particles of the hard scatter that the generator
  produced before the final state (the tops, the W bosons, the showers).
- `color_a` and `color_b` are 0 for every particle: the simulation output
  carries no colour-flow information.

`colliderml.load()` reads only the released dataset. Read your own tables with `pyarrow` or `pandas`. Here we count
the particle-flow objects and tracks per event:

```python
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

parquet = Path("ttbar_pflow/parquet")
pfos = pq.read_table(next((parquet / "reco/pfos").glob("*.parquet"))).to_pandas()
tracks = pd.read_parquet(next((parquet / "reco/tracks").glob("*.parquet")), columns=["event_id", "track_id"])

pfos["n_pfos"] = pfos["pfo_id"].str.len()
pfos["n_charged"] = pfos["charge"].apply(lambda q: int(np.count_nonzero(q)))
pfos["pt_sum"] = [np.hypot(px, py).sum() for px, py in zip(pfos["px"], pfos["py"])]
summary = pfos[["event_id", "n_pfos", "n_charged", "pt_sum"]].merge(
    tracks.assign(n_tracks=tracks["track_id"].str.len())[["event_id", "n_tracks"]], on="event_id")
print(summary)
```

Our test run printed (momenta in GeV):

```
   event_id  n_pfos  n_charged      pt_sum  n_tracks
0         0     139         31  234.791534        31
1         1     187         39  382.279114        40
2         2     211         48  377.914673        48
3         3     217         54  518.759644        54
4         4     321         81  622.030640        81
5         5     157         32  450.205750        32
6         6     305         57  490.829987        57
7         7     378         69  460.114014        69
8         8     246         73  502.422729        74
9         9     174         41  378.212830        41
```

A second run with the same seed can print different numbers: the Geant4
step with more than one thread is not always reproducible (see `seed` in the
[Simulate API](../library/simulate.md)).

`SimulationResult.tables()` returns the same files by table name.

## More events, more pile-up

```bash
colliderml simulate --channel ttbar --particle-flow \
    --events 100 --pileup 0 --threads 8 --pandora-processes 8 \
    --output ./ttbar_100
```

`--threads` sets the Geant4 and ACTS threads (2 or more; by default the
available CPUs, at most 8 and at most one per event). `--pandora-processes`
splits the Pandora stage into that many processes, each on a slice of the
events.

Pile-up is the mean number of extra proton-proton interactions overlaid on
each event. The released ColliderML pile-up samples use 200:

```bash
colliderml simulate --channel ttbar --particle-flow \
    --events 2 --pileup 200 --threads 2 --pandora-processes 2 \
    --output ./ttbar_pu200
```

We measured this command on the same machine:

| Stage | Wall time | Largest process |
| :-- | --: | --: |
| MadGraph Init, MadGraph Generation | 5 min 7 s | 1.0 GB |
| Pythia Generation (with the pile-up interactions) | 8 s | 0.3 GB |
| Detector Simulation | 11 min 49 s | 11.3 GB |
| Digitization & Reconstruction | 58 s | 7.5 GB |
| Truth Particle Tables | 6 s | 0.9 GB |
| Calorimeter Digitization & Particle Flow | 28 s | 5.4 GB per process |
| Calorimeter & Particle Flow Tables | 10 s | 1.1 GB |
| Parquet Packaging | 4 s | 0.9 GB |
| Whole run | 20 min 29 s | |

The run wrote 1.7 GB, of which the tables are 160 MB. These two events have
1,500 tracks and 5,800 particle-flow objects each. A Pandora process needed
up to 6.3 GiB for one pile-up 200 event in our tests of the reconstruction
image, so keep `--pandora-processes` times that below your free memory.

## Presets versus explicit parameters

Presets are named shorthand for common workloads:

```python
from colliderml.simulate import simulate

# Preset: channel, events, pile-up and particle flow in one name.
simulate(preset="ttbar-pflow-quick")

# Explicit parameters.
simulate(channel="higgs_portal", events=10, pileup=10, particle_flow=True)

# A preset as a starting point, with more pile-up:
simulate(preset="ttbar-pflow-quick", pileup=40, output_dir="./ttbar_pu40")
```

Explicit arguments win over the preset. `colliderml list-presets` lists them.

## On an HPC system with podman-hpc

Where the runtime is `podman-hpc` (NERSC Perlmutter, for example):

1. Pull the images on a login node before you start. `podman-hpc pull` also
   makes an image visible to the compute nodes; for an image you built or
   loaded yourself, run `podman-hpc migrate <image>`. The image names are
   the `sim_image` and `reco_image` values printed by
   `python -c "from colliderml.simulate import load_pipeline_config as c; print(c())"`.
2. Run the simulation on a compute node, one simulation per job step. Two
   job steps that started containers of the same image at the same time
   failed in our test.
3. Put the cache on a file system that handles many small files well. The
   Geant4 data is about 43,000 files, and copying it to a parallel file
   system took 28 minutes in our test. Set `COLLIDERML_CACHE` to a
   node-local or scratch directory.

## Podman settings

Rootless Podman often needs options that Docker does not. `colliderml`
reads `podman info` once per run and adds them to every Podman command,
also when Podman is installed as `docker`:

| Host | Option |
| :-- | :-- |
| SELinux enabled | `--security-opt label=disable`, so the container can read the mounted pipeline code and write the output directory |
| Rootless, `/dev/net/tun` cannot be opened | `--network host`: the rootless networks need that device, and the first stage downloads the Geant4 data |
| Rootless, no subordinate UID range for the user (no `/etc/subuid` entry) | `--storage-opt overlay.ignore_chown_errors=true` (or the `vfs` equivalent), unless the image store has it already. Without it the images do not unpack |
| `COLLIDERML_CONTAINER_STORAGE=<dir>` set | `--root <dir>/storage --runroot <dir>/run`, with the driver options of the configured store |

Your containers.conf and storage.conf are not changed. Docker and
`podman-hpc` runs get none of these, except that `podman-hpc` gets the first
two where they apply. `colliderml.simulate.docker.runtime_settings("docker")`
shows the choice for your machine.

## On CERN lxplus

On lxplus, `docker` is Podman 5 in rootless mode. We ran
`ttbar-pflow-quick` there with `colliderml` 0.5.1, without a containers.conf
or storage.conf of our own:

```bash
mkdir -p /tmp/$USER/colliderml && cd /tmp/$USER/colliderml
python3.11 -m venv venv
venv/bin/pip install "colliderml[sim]"
export COLLIDERML_CACHE=/tmp/$USER/colliderml/cache
venv/bin/colliderml simulate --preset ttbar-pflow-quick --output ./ttbar_pflow
```

- Use `python3.11`: the default `python3` of lxplus is 3.9, and
  `colliderml` needs 3.10 or newer.
- Keep the cache, the output and the images on `/tmp`. The AFS home quota
  is a few GB, and the images and the cache need about 36 GB. The lxplus
  nodes we used keep rootless Podman images in `/tmp/$USER/containers`
  already; if the `graphRoot` line of `podman info` shows a path
  under `/afs`, set `COLLIDERML_CONTAINER_STORAGE=/tmp/$USER/containers`.
  `colliderml` warns when the cache is on AFS.
- `/tmp` belongs to one node, and a new login can land on another one. There
  the images (32 GB, 28 minutes to pull in our test) and the cache are
  fetched again. Log in to the same node (`ssh lxplusNNN.cern.ch`) to reuse
  them.
- The Podman options lxplus needs are added and printed at the start of the
  run:

  ```
  docker: SELinux is enabled: --security-opt label=disable
  docker: rootless Podman without a usable /dev/net/tun: --network host
  ```

  and, on nodes whose storage configuration does not ignore ownership
  changes, `overlay.ignore_chown_errors=true`, because lxplus accounts have
  no subordinate UID range.
- lxplus is a shared interactive service: keep to a few events without
  pile-up there. Geant4 and ACTS take at most 8 of the 16 cores by default.
- For pile-up 200 or more events, use the batch service (HTCondor). We have
  not run the chain there. The job needs a worker node with Podman or Docker
  and about 40 GB of local disk for the images and the cache. The Geant4
  stage of the two-event pile-up 200 run above needed 11.3 GB of memory.

## Cache layout

Everything is under `$COLLIDERML_CACHE` (default `~/.cache/colliderml/`):

```
~/.cache/colliderml/simulate/
├── production/
│   └── pipeline-v0.3.3/            # the pipeline code, one checkout per version
├── madgraph/                       # compiled MadGraph processes, named by sha256 (382 MB for ttbar)
└── container_cache/
    └── g4data/                     # Geant4 physics data (~2 GB)
```

You can delete the tree at any time; the next run fills it again. To fetch
only the pipeline code again, call
`colliderml.simulate.docker.clone_colliderml_production(force_refresh=True)`.

## Overriding the pinned pipeline versions

The `colliderml-production` version and the two container images are pinned
together in
[`colliderml/simulate/pipeline_config.yaml`](../library/simulate.md#pinned-pipeline-versions).
Each has an environment variable override: `COLLIDERML_PRODUCTION_REF`,
`COLLIDERML_SIM_IMAGE` and `COLLIDERML_RECO_IMAGE`. To run a branch of the
pipeline code without editing the library:

```bash
export COLLIDERML_PRODUCTION_REF=my-feature-branch
colliderml simulate --preset ttbar-quick --output ./test
```

This is meant for pipeline developers; for anything you want to compare with
the released data, keep the pinned versions.

## Known limitations

| Limitation | What it means for you |
| :-- | :-- |
| No vertex-to-track links with the public sim image | `reco/vertices` has the vertex positions, covariances and track counts. The columns `track_ids`, `track_weights`, `truth_interaction` and `truth_interaction_dz` need an ACTS writer that the public image does not have yet |
| The released ttbar settings need the download | Since 0.5.1 the ttbar generator has the settings of the released samples (up to two extra jets, FxFx merged). Compiling that process takes hours, so without the download the run uses the simple process (0.5.2), or compiles with `--madgraph-process compile`. See [The MadGraph process](#the-madgraph-process) |
| MadGraph generates four times the events, plus ten | With the `fxfx` process the merging keeps about half of them. If fewer than the requested number are kept, the run stops after MadGraph Generation; run again with another seed |
| Fewer objects per event than the released-format sample | Our ten events have 53 tracks and 234 particle-flow objects per event, against 62 and 268 in the released-format sample (0.5.0, without extra jets: 46 and 213). Ten events are too few to say where the rest of the difference comes from |
| Not tested under HTCondor | We have run the chain on Perlmutter with `podman-hpc` and on lxplus with rootless Podman. We have not run it on a batch service |
| x86-64 only | There are no ARM builds of either image |
| One run per output directory, one file per table | For more than a few hundred events with pile-up, make several calls with different `seed` and `output_dir` |
| Two threads at least | With one thread the Geant4 step of the current sim image writes every event twice, so `--threads 1` is refused |
| `truth/particles` at pile-up | Every particle of the event is in the table, with 30 columns, at any pile-up. The released pile-up 200 sample has the 18-column Release 1 particle table there |
| No remote particle flow | `remote=True` stops after tracking |
| Docker writes files as root | With Docker (not Podman) the output belongs to root: `sudo chown -R $USER ./ttbar_pflow` |

## Troubleshooting

| Message | What to do |
| :-- | :-- |
| `No container runtime on PATH` | Install Docker or Podman, or run remotely with `simulate(..., remote=True)` |
| `daemon is not responding` | Start Docker Desktop on macOS and Windows, or the `dockerd` service on Linux; `docker info` shows whether it runs |
| The first run stays at `Pulling ...` | The images are 6 GB and 27 GB. Let the pull finish; later runs reuse them |
| `... has no scripts/cli/docker_stage_env.sh`, or `... not found: the colliderml-production checkout at ...` | The cached pipeline code does not match this version of the library. Delete that checkout (under `~/.cache/colliderml/simulate/production/`) and run again |
| `... already holds a run` | `simulate()` does not write into an output directory that has results in it. Choose a new `output_dir` |
| `Permission denied` for `/workspace/...`, `lchown ... invalid argument`, or `pasta failed ... /dev/net/tun` | Podman errors that the options in [Podman settings](#podman-settings) avoid. Check that the run printed them, and that `pip show colliderml` reports 0.5.1 or later |
| `MadGraph Generation wrote N showered events ..., fewer than ...` | The merging kept fewer events than the run needs. Run again with another `seed` |
| `the compiled FxFx ttbar MadGraph process cannot be used` | The run goes on with the simple process. For the released settings, check the network (or see [Behind a firewall or offline](#behind-a-firewall-or-offline)) and run again in a new output directory, or use `--madgraph-process compile` |

If a stage fails, send us the stage name, its error output and
`<output>/pipeline_timing.csv` if it exists.

## Next steps

- All `simulate()` arguments: [Simulate API](../library/simulate.md)
- The CLI equivalent: [`colliderml simulate`](../library/cli.md#simulate-run-the-pipeline)
- Use the outputs in a benchmark: [Benchmark Tasks](./tasks.md)
- Run on the ColliderML backend: [Remote Simulation](./remote-simulation.md)
