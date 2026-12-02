---
search: false
---

# Running production stages (`run_stage.py`)

Operator reference for `run_stage.py` on NERSC Perlmutter. Scripts are in
[`colliderml-production`](https://github.com/OpenDataDetector/colliderml-production)
under `scripts/cli/`.

::: tip Entry points
- `run_stage.py`: NERSC production (interactive smoke runs and SLURM jobs), driven by config YAML.
- `run_docker.sh` and `run_pipeline_docker.sh`: local development and `colliderml.simulate` via `docker run` (not covered here).
:::

## Execution model

`run_stage.py` is identical across both run mechanisms; the container and batch
logic sits in `cli_utils.py`, `env_setup.yaml`, and `job_submission.py`.

- Inputs are config YAML files rather than job-description flags. The `stage:`
  field selects the stage, and events, environment, execution mode, and output
  paths are all configured there. There is no `--stage`, `--config`, or
  `--output` flag.
- One config file corresponds to one stage. A dataset runs a sequence of configs
  (gen → sim → digi → convert) under `configs_production/<campaign>/<dataset>/`.
- `env_setup.yaml` provides default environment settings, merged beneath the
  stage config. Per-stage blocks list shell commands sourced before the stage
  script runs.
- Every run is git-committed for provenance. `run_stage.py` exits on
  `master`/`main` unless `--allow-master` is passed, and writes
  `expanded_config.yaml` and a `.git_commit_success` marker to the dataset
  directory.
- Every stage script is invoked as `python <script>.py --config <yaml>
  --output <run_dir> --output-subdir <ID> --seed <dataset>_<version>_run<ID>`.

## Run mechanisms: shifter vs podman-hpc

| | Old (shifter / cvmfs / conda) | New (podman-hpc container) |
| :-- | :-- | :-- |
| Branch / PR | GitHub `master` (all pre-2026-06 datasets) | PRs [#42](https://github.com/OpenDataDetector/colliderml-production/pull/42) / [#43](https://github.com/OpenDataDetector/colliderml-production/pull/43) + `feat/two-container-pipeline`; used from `drift_beamspot` onward |
| Environment | mixed: shifter-ATLAS image + cvmfs LCG views + bare-metal ACTS/dd4hep + conda | one self-contained image (spack HEP stack), no cvmfs, no conda |
| Container tech | `shifter --image=… --module=cvmfs` | `podman-hpc run` (+ `podman-hpc load -i <tarball>` per node) |
| Containerised stages | only `SHIFTER_STAGES` (pythia/gun gen, merge_smear, sim, digi, calo_digi, pandora); MadGraph ran on the host | every stage runs in the image (including MadGraph with the MG5-PY8 interface baked in) |
| Default image | `registry.cern.ch/atlasadc/atlas-grid-almalinux9` | `ghcr.io/opendatadetector/sw:pr-8` (or the two-container sim/reco pair) |
| Datasets produced | `hard_scatter/*` (zprime, tth, …), `full_pileup/*`, pilots | `drift_beamspot/*`, everything new |

### Shifter / cvmfs (old)

For stages in `SHIFTER_STAGES`, `cli_utils` emits
`shifter --image=registry.cern.ch/atlasadc/atlas-grid-almalinux9 --module=cvmfs …`
and the per-stage `env_setup.yaml` block sources the environment inside the
container. For example, `simulation` runs ATLAS local setup
(`source $ATLAS_LOCAL_ROOT_BASE/user/atlasLocalSetup.sh`), and `madgraph`
sources a cvmfs LCG view
(`source /cvmfs/sft.cern.ch/lcg/views/setupViews.sh <view>`) plus a local Python
environment. `madgraph_init` and `madgraph_generation` run on the host against a
host-built MG5. Every dataset released up to mid-2026 used this path, though it
depends on cvmfs, host toolchains, and external ATLAS infrastructure.

### Podman-hpc container (new)

`run_stage.py` is invoked on a login node outside any container and launches
`podman-hpc`:

```
podman-hpc run --rm -v /global/cfs/cdirs/m4958:/global/cfs/cdirs/m4958 \
    -v $PSCRATCH:$PSCRATCH --entrypoint /bin/bash <image> \
    -c "source setup_container_env.sh && python simulation/digi_and_reco.py --config … --output …"
```

CFS and `$PSCRATCH` are bind-mounted at the same absolute paths, requiring no
path translation. In SLURM mode, the `job_submission.py` preamble runs
`podman-hpc image exists <c> || podman-hpc load -i <tarball>` once per node,
since nodes cannot pull from registries. Each `srun` task then wraps the stage
in `podman-hpc run`. The internal flag remains `use_shifter` for legacy reasons,
but the emitted command uses `podman-hpc` with no `shifter`, `cvmfs`, or `conda`
references.

Container selection fields:

| Field | Meaning |
| :-- | :-- |
| `common.container` | Image the stage runs in (e.g. `ghcr.io/opendatadetector/sw:pr-8`) |
| `common.container_tarball` | CFS tarball loaded per node via `podman-hpc load` in SLURM mode |
| `common.stage_containers` | Optional per-stage override: routes `calo_digitization`/`pandora_reco` to the key4hep reco image in the two-container model (`docs/TWO_CONTAINER_PIPELINE.md`); other stages fall back to `common.container` |

## Stage config

Example production config (`configs_production/drift_beamspot/single_muon_10GeV/digitization_config.yaml`):

```yaml
campaign: "drift_beamspot"        # -> output under <output_base_dir>/<campaign>/<dataset>/<version>/
dataset:  "single_muon_10GeV"
version:  "v1"
stage:    "digitization"          # -> STAGE_SCRIPT_MAP -> simulation/digi_and_reco.py

common:                           # NEW-mechanism fields (absent in old-mechanism configs)
  container:         "ghcr.io/opendatadetector/sw:pr-8"
  container_tarball: "/global/cfs/cdirs/m4958/.../sw_pr8_image.tar"

job_config:
  execution_mode: "interactive"   # interactive | distributed_slurm | monolithic_slurm | multi_node_slurm
  n_runs: 1                       # SLURM modes: number of runs; nodes = n_runs / runs_per_node
  runs_per_node: 1
  time_limit: "01:00:00"
  qos: "interactive"

events: 10000
threads: 64

# --- stage-specific knobs, read by the stage script ---
odd_geo_dir: /opt/odd             # geometry the image ships
digi_config: /opt/odd/config/odd-digi-smearing-config.json
digi: True
reco: True
output_parquet_arrow: True        # native ACTS parquet (see writer section below)

# interactive single-run into a known dataset dir; DISABLES validation/guardian:
debug_output_dir: ".../drift_beamspot/single_muon_10GeV/v1/runs/0"
```

## Execution modes & CLI

Mode precedence: CLI `--execution-mode` > `job_config.execution_mode` > default
(`distributed_slurm`).

| Mode | What it does |
| :-- | :-- |
| `interactive` | Runs the stage as a subprocess on the current node (smoke tests, pilots, debugging). |
| `distributed_slurm` | One SLURM job; runs fan out across nodes (production default). |
| `monolithic_slurm` | One SLURM job, everything in one allocation (e.g. `madgraph_init`, which cannot parallelise). |
| `multi_node_slurm` | Multi-node job; forced when multiple configs are passed. |

```
python scripts/cli/run_stage.py <config.yaml> [<config2.yaml> …] [options]
  --execution-mode {interactive,monolithic_slurm,distributed_slurm,multi_node_slurm}
  --dry-run              # SLURM modes: write batch scripts, don't sbatch — ALWAYS do this first
  --run-range START END  # subset of runs (START inclusive, END exclusive)
  --run-list ID [ID …]   # explicit run IDs
  --force-commit         # git-commit even if unchanged
  --allow-master         # permit running on master/main
```

Setting `debug_output_dir` in interactive mode writes to that directory and
skips the validation/guardian phase (the validator expects numbered `runs/N`
subdirectories). Use it for pilots only, not production samples.

## Stages

| `stage:` | script | notes |
| :-- | :-- | :-- |
| `madgraph_init` | `simulation/madgraph_init.py` | one-time process compile; monolithic; old: host / new: in-image |
| `madgraph_generation` | `simulation/madgraph_gen.py` | parallel event gen off the process tarball |
| `pythia_generation` | `simulation/pythia_gen.py` | |
| `particlegun_generation` | `simulation/particlegun_gen.py` | |
| `merge_smear` | `simulation/merge_and_smear.py` | pileup merge and/or vertex smear |
| `simulation` | `simulation/ddsim_run.py` | Geant4 via ddsim |
| `digitization` | `simulation/digi_and_reco.py` | ACTS digi → seeding → CKF → ambiguity |
| `calo_digitization` | `simulation/calo_digitization.py` | reco image (two-container) |
| `pandora_reco` | `simulation/pandora_reco.py` | reco image (two-container) |
| `convert_all` | `postprocessing/convert_all.py` | ROOT/edm4hep → parquet (legacy writer) |
| `build_*`, `build_manifest` | `postprocessing/*.py` | per-object converters / manifest |

## Parquet: `convert_all` vs native Arrow writer

Two paths produce Parquet output:

- Legacy `convert_all`: digitization writes ROOT (`measurements.root`,
  `particles.root`, `tracksummary_ambi.root`), and `convert_all` reads ROOT and
  edm4hep via `pyedm4hep` to write `parquet/{truth,reco}/…`. Every released
  dataset used this path. It still runs in `sw:pr-8`, where all dependencies
  (`pyarrow`, `pyedm4hep`, `polars`, …) are importable and checked by the
  env-setup pip guard (not only pyarrow).
- Native Arrow writer (`output_parquet_arrow: True` in the digitization config):
  the ACTS Arrow plugin writes `particles`, `tracker_hits`, `tracker_simhits`,
  and `tracks` Parquet directly during digitization without `convert_all`. Used
  from `drift_beamspot` onward.

### Regression check (2026-07)

A same-seed digitization of identical edm4hep input in `sw:pr-8` wrote both
outputs and compared them in `tests/regression/test_actsnative_vs_v1.py`:

- Fitted track parameters are bit-identical: max |native − convert_all| for
  `d0`, `z0`, `phi`, `theta`, `qOverP` is 0.0 across all matched tracks.
- Particle per-event counts and PDG multisets are identical. Tracker hits match
  under the schema mapping (one row per measurement: event-nested Release-2
  layout with a separate per-simhit `tracker_simhits` table vs flat v1).
- Intended differences: `convert_all` drops events with zero tracks, while the
  native writer keeps them as empty event rows. Downstream code must not assume
  identical event_id density. Table schemas also differ (flat v1 vs Release-2
  nested).

### Calorimeter Parquet

No available container image writes native calorimeter Parquet. The
tracker-hits-v2 ACTS rebase omitted PR #5441, so `EDM4hepCaloHitInputConverter`
is absent in both `sw:pr-8` and the older arrow-dev image. `digi_and_reco.py`
detects this and logs a warning. Calorimeter Parquet must be generated with
`convert_all` (or `convert_calo_digi.py` on Pandora reco output).

## Gotchas

- Launch `run_stage.py` with `software/colliderml_env/bin/python`. The default
  login-node PATH can resolve to an old Jupyter Python whose `simple_slurm`
  lacks `add_cmd`, crashing SLURM submission. That environment also suppresses
  INFO logging, so a successful run or dry-run may print nothing; check the exit
  code and `<dataset>/<version>/dry_run/` scripts. Commit configs before
  headless runs because the git-commit gate prompts interactively.
- Run from a config branch rather than `master`; the git guard blocks `master`
  unless `--allow-master` is passed.
- `podman-hpc` fails silently on shared-qos nodes. Use a login node or an
  exclusive, interactive, or debug allocation. Reco and Pandora stages are
  CPU-only (`-C cpu`).
- Manual container runs only: sourcing `setup_container_env.sh` by hand builds
  an ODD v4 factory library into `/cache` and prepends it to `LD_LIBRARY_PATH`.
  This shadows the image's `/opt/odd` v6 factories and causes a dd4hep "no
  factory" crash in geometry stages. `run_stage` avoids this by leaving
  `COLLIDERML_CACHE` at the image's baked cache. After manual sourcing, strip
  `/cache`:
  `export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '^/cache' | paste -sd:)`
- Pin container images by digest before scaling. `pr-4` and `pr-8` are mutable
  PR tags; a re-tag can change the stack mid-campaign.
- Host-built `madgraph_process.tgz` tarballs do not work inside the container
  (FastJet ABI and CutTools mismatch). Regenerate the process in-image with
  `madgraph_init` when switching mechanisms.
- `debug_output_dir` disables validation; use it for pilots only.
- File existence does not mean a stage finished. ROOT writers create files at
  startup and finalize at sequencer end, leaving readable partial files if a job
  is killed. Check the job log for "Processed N events", as the dataset loaders
  do.
- Do not merge ROOT histogram files across runs (this corrupts widths);
  row-concatenate TTrees or Parquet instead.
- Guardian `failure_report_*_FINAL.txt` files can be stale false alarms from
  earlier attempts (for example, globbing `events.hepmc3` when the config writes
  `events.hepmc`). Check `validation_reports/*.json` and the files on disk.

## Examples

```bash
# interactive pilot into a known dir (debug_output_dir set in the config):
python scripts/cli/run_stage.py configs_production/drift_beamspot/single_muon_10GeV/digitization_config.yaml

# production at scale — ALWAYS dry-run first, read the emitted batch script:
python scripts/cli/run_stage.py .../ttbar/digitization_config.yaml --dry-run
python scripts/cli/run_stage.py .../ttbar/digitization_config.yaml
python scripts/cli/run_stage.py .../ttbar/digitization_config.yaml --run-range 0 100   # subset

# one-time NLO process build (new mechanism: runs in-image):
python scripts/cli/run_stage.py .../ttbar/madgraph_init_config.yaml --execution-mode monolithic_slurm
```

## Status (2026-07)

- GitHub `master` holds the old shifter/cvmfs/conda mechanism. The podman-hpc
  container mechanism is in PRs #42 (run mechanism) and #43 (Pandora reco
  stages), with the drift_beamspot campaign in #50. The Perlmutter working copy
  is `colliderml-prod-container` on branch `feat/two-container-pipeline`.
- Regression suite: `tests/regression/` (same-seed dual-output driver and pytest
  comparison). Calo coverage is blocked on #5441.
- `README.md` and `scripts/cli/README.md` in the production repo predate the
  container mechanism and are superseded here.
