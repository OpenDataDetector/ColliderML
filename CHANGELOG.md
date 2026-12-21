# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

## [0.6.0] - 2026-12-21

### Added
- [docs] Data Structure guide page: every column of the Release 1 tables and of the Release 2 pilot v22 tables, with Arrow type, unit and the checks made on the files; how the tables join; events with no objects; Release 1 to Release 2 changes.
- [library] `colliderml.core.schema`: column names and Arrow types per dataset (`release-1`, `v22-pu0`, `v22-pu200`) and table, from `colliderml/core/schemas.json`, which `scripts/make_schema_json.py` writes from the parquet footers. `missing_columns()` lists the columns a frame lacks.
- [library] Linked access, `colliderml.Event` and `colliderml.linked`: follow the links between particles, tracker hits, calorimeter cells and tracks. `Event` gives one event as objects (`track.particle()`, `track.hits()`, `particle.hits()`, `particle.calo_contributions()`, `particle.parent()`, `particle.children()`, `hit.particle()`); the join helpers (`flatten`, `track_hits`, `calo_contributions`, `join_particles`, `join_parents`) do the same for whole datasets and return Polars frames. Limitation: `Event` builds Python lookups per event, so it suits looking at a few events; use the joins for whole datasets. `Event` raises `KeyError` for an `event_id` that is in none of the tables, and `join_particles` raises `ValueError` if the table already has the columns it would add. Docs page `library/linking`.
- [library] Pile-up overlay, `colliderml.overlay_pileup`, `colliderml.sample_overlay_map` and `colliderml.overlay.iter_overlay_pileup`: sample sub-events from a pool such as `pileup_only_pu0` and overlay them on hard-scatter events at truth level. Particles and tracker hits are concatenated, calorimeter cells are merged, particle ids stay unique within the event so the links above keep working, and the overlay map (pool events used per event) is returned and can be passed back to rebuild the same events. Recommended working point: `mu=200, max_reuse=10` (each pool sub-event used at most 10 times within one call; a map passed as `overlay_map` is checked against `max_reuse`). Sub-events are drawn in proportion to their remaining uses, which reaches about 97% of the bound `pool size x max_reuse / mu` events (measured: 99% for a pool of 10,000 or more). Duplicate hard-scatter `event_id` values, tables without the Release 1 columns and a pool that is too small raise `ValueError`. Docs page `library/overlay`. Limitations:
  - The reuse cap holds within one call or iterator. Separate calls on the same pool must share one overlay map or use different parts of the pool.
  - Overlaid events have no `tracks`: track reconstruction is not rerun.
  - Calorimeter thresholds were applied to each sub-event before the sum, so merged cell energies are approximate near the threshold.
  - Cells are merged by position (`detector, x, y, z`), because the Release 1 files have no cell identifier.
  - Truth-level sum without digitisation; tracker hits are concatenated, not merged.

### Changed
- [library] The minimum Polars version is 1.27.1 (`setup.py` said 0.20.0). The CI test selection fails on older versions: the new `linked` and `overlay` modules need 1.10, and `collect_tables` and the pile-up subsampling need 1.27. A CI job runs the tests on Polars 1.27.1.

### Fixed
- [library] Benchmark scores come from the task's own truth. `jets` drew its flavour labels from a random number generator and paired them with predictions by row order; Release 1 has no jet flavour truth, so `evaluate` and `submit` on `jets` now raise `NotImplementedError` until a release has it, and the scorer joins predictions to truth on `(event_id, jet_id)`. `anomaly` took its labels from the submitted `channel` column; it now labels each task-level `event_id` by its source channel (`AnomalyDetectionTask.eval_index()`), and its channels are Release 1 `pu0` channels (SM: `ttbar`, `ggf`, `dihiggs`; BSM: `higgs_portal`, `hidden_valley`, `zprime`) in place of `zmumu_pu0`, `zee_pu0` and `susy_gmsb_pu0`, which do not exist. The scoring tests run in the required CI.

## [0.5.2] - 2026-12-03

### Changed
- [library] When the compiled FxFx ttbar MadGraph process cannot be used (failed download, size or sha256 mismatch, another sim image, changed MadGraph configs or build scripts), the run uses the simple process: `p p > t t~` at NLO without extra jets, the ttbar process of 0.5.0, compiled in the run in about 5 minutes. A warning at the start of the run says why, that the events have fewer tracks (about 46 per event against 53 with the FxFx process in our tests, 62 in the released samples), and how to compile the FxFx process instead. In 0.5.1 the run compiled the FxFx process, which takes hours.
- [library] The pinned pipeline is `pipeline-v0.3.3`, which adds the configs of the simple process. The compiled process is also used only if `setup_container_env.sh` and the MadGraph generation config are the ones it was built with.
- [library] Each pipeline ref has its own checkout in `<cache>/production/<sha256 of the ref>/`, so runs at different refs at the same time (for example with `COLLIDERML_PRODUCTION_REF`) no longer switch each other's pipeline code. A run whose checkout is already at the ref's commit does not touch it, and without network a checkout stays where it is. The single checkout of 0.5.1, `<cache>/colliderml-production/`, is no longer used and can be deleted.
- [library] A new pipeline checkout is a shallow fetch of the ref, so `COLLIDERML_PRODUCTION_REF` takes a tag, a branch, a full `refs/...` name or a commit hash.
- [library] On native Windows the downloaded MadGraph process is put in place with plain paths (0.5.1 compiled the process there).
- [library] A failed download is reported by the kind of failure (HTTP status, error code, TLS, size or checksum), without the URL or host, which can carry credentials. Cache errors also fall back.
- [library] `colliderml.simulate.madgraph.use_prebuilt_process`, added in 0.5.1 for `simulate()`, is replaced by `choose_process` and `place_prebuilt`.

### Added
- [library] `simulate(madgraph_process=...)`, `colliderml simulate --madgraph-process` and `COLLIDERML_MADGRAPH_PROCESS`: `auto` (default, as above), `compile` (compile the FxFx process when the compiled copy cannot be used, hours) and `simple` (always the simple process).
- [library] `COLLIDERML_MADGRAPH_URL` sets another download location of the compiled process, for example a `file://` URL behind a firewall. The file is checked against the pinned size and sha256.
- [library] `SimulationResult.madgraph_process` (`fxfx` or `simple` when the run's MadGraph init and generation configs have the pinned sha256, else `custom`), `madgraph_prebuilt` and `madgraph_reason`, and `run_metadata.json` in `configs/<run_id>/` (and in `parquet/` of a particle-flow run) with the library version, the pipeline ref and commit, the images, the MadGraph process of the run and the sha256 of its MadGraph configs.
- [docs] The Local Simulation guide has a section on the MadGraph process, with a note for machines behind a firewall.

## [0.5.1] - 2026-12-02

### Added
- [library] Rootless Podman hosts such as CERN lxplus work without a containers.conf or storage.conf of your own. The runner detects Podman, also when it is installed as `docker`, and adds `--security-opt label=disable` where SELinux is enabled, `--network host` where rootless Podman has no usable `/dev/net/tun`, and `--storage-opt <driver>.ignore_chown_errors=true` for a user without a subordinate UID range. Docker runs are unchanged. The chosen options are printed at the start of a run (`colliderml.simulate.docker.runtime_settings`).
- [library] `COLLIDERML_CONTAINER_STORAGE=<dir>` puts Podman's image store in `<dir>/storage` and `<dir>/run`.
- [library] The ttbar MadGraph process compiled in the pinned sim image is downloaded (382 MB, checked against its size and sha256 in `pipeline_config.yaml`, kept in the cache) and the MadGraph Init stage is skipped. With another sim image, a changed init config or build script, or a failed download, the run compiles the process as before. `simulate(prebuilt_madgraph=False)` and `colliderml simulate --build-madgraph` compile it.
- [library] A run stops right after MadGraph Generation if it showered fewer events than requested.
- [library] A warning when the cache directory is on AFS.

### Changed
- [library] The pinned pipeline is `pipeline-v0.3.2`. Its ttbar process has the generator settings of the released samples: `p p > t t~` with up to two extra jets at NLO, FxFx merged (0.5.0: no extra jets). The merging keeps about half of the MadGraph events, so MadGraph is asked for 4 x N + 10 events for N events.
- [library] Geant4 and ACTS use as many threads as there are CPUs available, at most 8 and at most one per event (0.5.0: 2). `--threads` still sets the number.
- [library] The stage progress lines read `[1/8] MadGraph Generation: done`.
- [docs] The Local Simulation guide has a CERN lxplus section, new timings, and an updated list of limitations.

## [0.5.0] - 2026-11-27

### Added
- [library] `colliderml.simulate(particle_flow=True)` runs the chain past tracking: truth particle tables, calorimeter digitisation and Pandora particle flow (in a second, reco container), and the final parquet tables (`particles`, `generator_particles`, `tracker_simhits`, `tracker_hits`, `tracks`, `truth_tracks`, `vertices`, `calo_cells`, `calo_clusters`, `pfos`) under `<output_dir>/parquet/`. New preset `ttbar-pflow-quick`, new arguments `reco_image`, `threads`, `pandora_processes`, and the CLI flags `--particle-flow`, `--reco-image`, `--threads`, `--pandora-processes`.
- [library] `SimulationResult.parquet_dir` and `SimulationResult.tables()`.
- [library] `colliderml/simulate/pipeline_config.yaml` pins the production-repo ref and both container images in one place (`load_pipeline_config()`), with the overrides `COLLIDERML_PRODUCTION_REF`, `COLLIDERML_SIM_IMAGE`, `COLLIDERML_RECO_IMAGE`.
- [library] `podman-hpc` is accepted as a container runtime; `colliderml simulate --runtime`.
- [library] The reco image is `ghcr.io/opendatadetector/colliderml-reco:20261127`, pinned by digest. It is built from `image/colliderml-reco/` in ColliderML-Production.
- [docs] The Local Simulation guide covers the full chain: the commands, measured time, memory and disk, the output tables and the known limitations.

### Changed
- [library] The pinned pipeline is `pipeline-v0.3.0` with the `sw:pr-8` sim image. This changes what a local simulation without particle flow writes, compared with 0.4.2:
  - The run directory's `tracker_hits` table now holds the digitised clusters. The Geant4 hits it held before are in the new `tracker_simhits` table. Code that read `tracker_hits` from a 0.4.2 run reads different content under the same name.
  - A `truth_tracks` table is added. The `calo_hits` table is no longer written (calorimeter cells come from the particle-flow stages).
  - The detector description is ODD v6.0.2 (0.4.2: v5.0.0).
  - The MadGraph output stays in `runs/all/<run_id>/events.hepmc.gz`; it is no longer copied into the run directory.
  - Tracking seeds at the 3 T detector field with a seed minimum pT of 0.65 GeV, and AMVF vertexing runs.
- [library] Geant4 and ACTS run with 2 threads by default, and `threads=1` is refused: with one thread the Geant4 step of the pinned sim image writes every event twice.
- [library] `simulate()` refuses an output directory that already holds the run (`FileExistsError`), validates `run_id`, and fails if the production checkout lacks the config of a stage instead of skipping it.
- [library] The per-run stage configs are written to `<output_dir>/configs/<run_id>/` (0.4.2: `.overlays/` in the cached production checkout, shared between runs).
- [library] Every stage's wall time and peak memory are written to `<output_dir>/pipeline_timing.csv`.
- [library] Stages no longer have a two-hour timeout.

### Fixed
- [library] `collect_tables()` works with Polars 2.0, which removed `LazyFrame.collect(streaming=...)`; it uses `engine="streaming"` where that exists.
- [library] `subsample_pileup()` no longer keeps two per-event lists on every calorimeter cell row. On 200 ttbar events without pile-up its memory went past 300 GB; it now needs about 10 GB.
- [library] The CKF tracking baseline reads the `tracks` table of a `simulate` run directory (`runs/0/tracks`). It looked for flat files that the pipeline no longer writes. The flat-file input still works.
- [library] A `colliderml-production` cache directory that is not a git checkout is left alone with an error. Before, a failed clone into it could delete it.
- [library] `colliderml simulate` without `--image` passed `None` as the image name; it now uses the pinned image.
- [library] `colliderml.simulate(...)` raised `TypeError: 'module' object is not callable` once anything had imported the `colliderml.simulate` subpackage; it is now callable in any import order.
- [library] A cached production checkout that could not be switched to the requested ref was used as it was; this is now an error.
- [library] The MadGraph output was copied between run directories on the host, which fails with Docker (the directory belongs to root). Pythia now reads it where MadGraph left it.
- [docs] `colliderml.load()` does not read a simulation output directory; the local-simulation guide said it did.

## [0.4.2] - 2026-06-28

### Fixed
- [library] Default backend URL repointed from the dead `api.colliderml.com` (NXDOMAIN) to the live host, so out-of-the-box `colliderml.remote.*` / `colliderml.tasks.submit(...)` calls reach the SaaS backend. Override with `$COLLIDERML_BACKEND` as before.
- [library] Removed the phantom `single_muon` simulation channel: it had no released dataset config and was mis-routed through Pythia generation (it needs an ACTS particle-gun stage). It now errors cleanly instead of silently running a wrong pipeline.

### Changed
- [library] `simulate` uses the native-Arrow OpenDataDetector v5.0.0 image and drops the separate parquet-conversion stage (digitization writes parquet directly).
- [packaging] The `docs/` VitePress site is no longer bundled into the sdist (it had pulled ~5 MB of detector images / event JSON and a local `node_modules` into the source distribution).

## [0.4.1] - 2026-05-27

### Fixed
- [library] `colliderml.simulate(events=N, pileup=M, seed=K)` kwargs now actually take effect. They used to be advertised in the user-facing "Running … (N events, pileup=M)" message, then silently dropped — the static per-stage YAML configs won. The fix writes a per-run overlay under `prod_root/.overlays/<run_id>/` with the kwargs applied; each stage reads the overlay instead of the static config.
- [docs] Landing-page widget (`DataConfig.vue`) now filters channel buttons by the selected pileup level. The widget previously let users pick combinations that don't exist on Hub (e.g. `zee+pu0`, `higgs_portal+pu200`) and copied a CLI command that 404s on download. When the user switches pileup and the current channel isn't available there, the widget falls back to the first valid channel.
- [docs] Tutorial chapter 2 rewritten to show the three simulate knobs (`channel`, `events`, `pileup`) explicitly instead of hiding them behind a preset name. Defaults to a fast `events=2 pileup=5` demo.

## [0.4.0] - 2026-05-27

### Added
- [dataset] HF-native leaderboard score store: `huggingface.co/datasets/CERN/colliderml-benchmark-results` receives one JSON per submission at `results/<task>/<user>/<sha12>.json`. Pairs with the new client-side `colliderml.tasks.submit(..., model_repo_id=...)` which also lands a `.eval_results/colliderml_<task>.yaml` on the user's HF model repo so scores auto-render on the model card.
- [dataset] `CERN/ColliderML-Release-1` configs reorganised: per-pileup/per-object split (`{channel}_{pileup}_{tracker_hits,particles,calo_hits,tracks}`) replaces the prior monolithic per-channel layout. Enables event-range-scoped downloads (the `tracking` eval split is now ~700 MB to pull instead of multiple GB).
- [library] Top-level `colliderml.load(dataset, *, tables, max_events, event_range, …)` — a one-liner that downloads missing parquets on demand, then loads them with the existing Polars backend. Uses the same `<channel>_<pileup>` shorthand as the benchmark task runner.
- [library] `colliderml.simulate` subpackage — run the full Pythia / MadGraph / Geant4 / ACTS pipeline locally inside a Docker or Podman container, or submit to the SaaS backend with `remote=True`. Local simulate auto-clones the companion `colliderml-production` repo at a pinned git ref for pipeline scripts, mirroring the existing ODD and MG5aMC_PY8_interface cache pattern. Ships a bundled preset catalogue (`ttbar-quick`, `higgs-portal-quick`, `ttbar-dev`, `ttbar-benchmark`, …) accessible via `colliderml.simulate.load_presets()`.
- [library] `colliderml.remote` subpackage — HTTP client for the ColliderML SaaS backend service. Exposes `submit`, `status`, `wait_for`, `get_me`, `balance`, and a `RemoteSubmission` dataclass. Authentication is via a HuggingFace token resolved from the environment or the hub's saved credentials.
- [library] `colliderml.tasks` subpackage — registry and runner for six benchmark tasks: `tracking`, `jets`, `anomaly`, `tracking_latency`, `tracking_small`, `data_loading`. Each task defines a dataset, eval event range, input tables, metrics, and a `higher_is_better` direction. Reference baselines (CKF for tracking, scikit-learn GBDT for jets, IsolationForest for anomaly detection) run as `python -m colliderml.tasks.<task>.baselines.<name>`.
- [library] CLI subcommands: `simulate`, `list-presets`, `balance`, `status`. Each handler lazily imports its subsystem so existing `download` / `list-configs` commands stay fast.
- [library] Optional extras: `[sim]`, `[remote]`, `[tasks]`, and an `[all]` meta-extra that bundles everything plus `[dev]`. Base install stays lean.
- [library] `pyarrow>=14.0.0` added to `install_requires` (used by the task scoring code at the polars/arrow boundary).
- [docs] New guide pages: `guide/simulation`, `guide/remote-simulation`, `guide/tasks`. New library reference pages: `library/simulate`, `library/remote`, `library/tasks`. Navigation and sidebar extended to surface the new content.
- [docs] Installation page documents the new optional extras with prerequisites.
- [docs] Quickstart and library overview pages extended with simulate + tasks examples.
- [infra] `docs/.vitepress/config.ts` reads `VITEPRESS_BASE` from the environment so the same config builds both the canonical `/ColliderML/` site and a `/ColliderML/staging/` preview (infrastructure landing in a sibling commit; see B7).

### Changed
- [library] Top-level `colliderml` package now uses a `__getattr__` lazy loader for the optional `simulate`, `remote`, and `tasks` subsystems so `import colliderml` stays cheap when extras aren't installed.

## [0.3.0] - 2025-12-19

### Added
- [library] CLI commands: `colliderml download` for downloading HuggingFace datasets with local caching, `colliderml list-configs` for discovering available configurations.
- [library] Polars-based data loader with lazy/eager loading support and structured configuration (YAML/dict).
- [library] Physics utilities: pileup subsampling, decay-chain traversal with primary ancestor assignment, calorimeter calibration with region-specific scaling factors.
- [library] Flattening helpers to explode nested Parquet structures into pandas DataFrames for analysis.
- [library] Visualization utilities: coordinate transformations (eta, r), binned energy profile plotting.
- [library] Download timing benchmarks integrated into CI/CD.
- [docs] Reference exploration notebook demonstrating loader, physics utilities, and visualization.

### Changed
- [library] Data loading now uses local Parquet cache populated by CLI, not direct HuggingFace streaming.
- [library] Exploded/flattened data structures now return pandas DataFrames for downstream analysis.
- [library] Physics constants (calorimeter calibration factors) centralized in `colliderml.physics.constants`.

### Fixed
- [library] Decay traversal now correctly identifies root particles by broken parent links, ignoring the `primary` flag.
- [library] Pileup subsampling now correctly filters tracker hits and calorimeter contributions by particle ID.
- [library] Calorimeter calibration now handles both region names and raw detector IDs.

## [0.2.0] - 2025-11-07

### Added
- [dataset] Datasets now hosted on HuggingFace Hub for easier access and distribution.
- [dataset] Support for standard HuggingFace `datasets` library for data loading.
- [docs] Interactive dataset configurator with dynamic channel discovery from HuggingFace API.
- [docs] Updated documentation site with HuggingFace integration examples.

### Changed
- [dataset] Migrated from NERSC manifest-based distribution to HuggingFace datasets.
- [dataset] Data now stored in Parquet format with improved compression and accessibility.
- [docs] Simplified data access workflow using `load_dataset()` instead of custom CLI.

### Removed
- [docs] Removed NERSC manifest.json dependency from documentation build process.

## [0.1.0] - 2025-09-08

### Added
- [dataset] Initial release of ColliderML dataset with ttbar and ggf physics processes.
- [dataset] Four detector hierarchy levels: particles, tracker_hits, calo_hits, and tracks.
- [dataset] Approximately 100,000 simulated events per process with no pileup (pu0).
- [library] Initial `colliderml` Python library with data access utilities.
- [docs] Documentation website with VitePress framework.
- [docs] Dataset configuration modal for exploring available data.

---

Unreleased changes should be added under a `## [Unreleased]` header above with entries marked as `[dataset]`, `[library]`, or `[docs]`.
