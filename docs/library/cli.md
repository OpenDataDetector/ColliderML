# CLI reference

All CLI operations live under `colliderml`. Each subcommand accepts `--help`.

```bash
colliderml --help
colliderml <subcommand> --help
```

## `download`: fetch dataset shards

Download a subset (heuristic shard selection) for a process / pileup / object set:

```bash
colliderml download \
  --channels ttbar \
  --pileup pu0 \
  --objects particles,tracker_hits,calo_hits,tracks \
  --split train \
  --max-events 200
```

`--max-events` limits downloaded shards (best effort); the Polars loader
enforces exact event selection locally. Data goes to `$COLLIDERML_DATA_DIR`
(default `~/.cache/colliderml`) or `--out`.

## `list-configs`: inspect the cache or the remote repo

```bash
colliderml list-configs                       # locally cached configs
colliderml list-configs --remote              # query HuggingFace for what exists
```

## `simulate`: run the pipeline

New in v0.4.0. Runs the Pythia / MadGraph / Geant4 / ACTS pipeline
locally in Docker or Podman, or via the SaaS backend.

```bash
# Named preset, local container run (needs Docker/Podman):
colliderml simulate --preset ttbar-quick --local

# Explicit parameters, writes into ./runs/hp10/
colliderml simulate \
  --channel higgs_portal --events 10 --pileup 10 \
  --local --output ./runs/hp10

# Full chain with Pandora particle flow and the final parquet tables:
colliderml simulate --preset ttbar-pflow-quick --output ./ttbar_pflow

# Submit to the SaaS backend (needs an HF token):
colliderml simulate --preset ttbar-benchmark --remote
```

Options:

| Flag | Meaning |
| :-- | :-- |
| `--preset <name>` | Named preset; sets channel/events/pileup/particle flow if not supplied. |
| `--channel <name>` | Physics channel (`ttbar` or `higgs_portal`). |
| `--events <N>` | Number of events to generate. |
| `--pileup <N>` | Pileup level (0 for no pileup, 200 for HL-LHC). |
| `--seed <N>` | Random seed forwarded to every stage. Default: 42. |
| `--output <dir>` | Host output directory. Defaults to `./colliderml_output/<channel>_pu<pileup>_<events>evt`. |
| `--image <tag>` | Override the sim image. Defaults to the pinned ODD sw image. |
| `--reco-image <tag>` | Override the reco image (calorimeter digitisation and Pandora). Only used with particle flow. |
| `--particle-flow` / `--no-particle-flow` | Continue after tracking with particle flow and write the final parquet tables. Defaults to the preset's setting. |
| `--threads <N>` | Threads for Geant4 and ACTS, 2 or more. Default: the available CPUs, at most 8 and at most one per event. |
| `--build-madgraph` | Compile the FxFx ttbar MadGraph process in the run (hours) instead of downloading the copy compiled in the pinned sim image. With `--madgraph-process simple` the simple process runs instead. |
| `--madgraph-process <mode>` | What runs when the compiled FxFx ttbar process cannot be used: `auto` (default) the simple process, NLO ttbar without extra jets, compiled in about 5 minutes, with a warning; `compile` the FxFx process, compiled in the run (hours); `simple` always the simple process. Default: `$COLLIDERML_MADGRAPH_PROCESS`, else `auto`. See [The MadGraph process](../guide/simulation.md#the-madgraph-process). |
| `--pandora-processes <N>` | Concurrent Pandora processes. Default: 1. One needs about 2 GB without pile-up, about 6 GB at pile-up 200. |
| `--local` / `--remote` | Mutually exclusive; default is local if a runtime is available. |
| `--run-id <name>` | Subdirectory under `runs/`. Default: `0`, which particle-flow runs must keep. |
| `--runtime <name>` | `docker`, `podman-hpc` or `podman`. Default: the first one found, in that order. |
| `--quiet` | Suppress per-stage progress messages. |

See [Local Simulation](../guide/simulation.md) and
[Remote Simulation](../guide/remote-simulation.md) for details.

## `list-presets`: print the bundled preset catalogue

```bash
colliderml list-presets
```

Prints one line per preset: name, channel, event count, pileup,
particle-flow flag, and description. API equivalent:
[`colliderml.simulate.load_presets`](./simulate.md#list_presets).

## `balance`: show your credit balance

New in v0.4.0. Queries `/v1/me` on the SaaS backend and prints your
credit balance. Requires the `[remote]` extra and a HuggingFace token.

```bash
colliderml balance
# user:    alice
# credits: 42.00

colliderml balance --json    # also print the raw /v1/me body
```

## `status`: check a remote request

New in v0.4.0. Fetches a remote simulation request's state from
`/v1/requests/<request-id>`.

```bash
colliderml status req-abc123
# request_id:  req-abc123
# state:       running
# channel:     ttbar
# events:      1000
# pileup:      200

colliderml status req-abc123 --json   # full backend response body
```

## Cache location

- Default data cache: `~/.cache/colliderml`.
- Override with `$COLLIDERML_DATA_DIR` or `--out /path/to/cache`
  (`download` and `list-configs`).
- `simulate` uses `$COLLIDERML_CACHE/simulate/` (default
  `~/.cache/colliderml/simulate/`) for its container cache, auto-cloned
  production repo, and Geant4 physics tables.


