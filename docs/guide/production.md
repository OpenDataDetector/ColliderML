# Large-scale production

This page describes how we produce a full ColliderML release, for example the ttbar sample v23 with 1,280,000 events.
To make a few events on your own machine, see [Local simulation](./simulation.md).

The production code is in
[OpenDataDetector/ColliderML-Production](https://github.com/OpenDataDetector/ColliderML-Production). It runs on NERSC
Perlmutter. You need an account in the project `m4958` to run it as it is. Elsewhere you have to change the paths in
the configs and the Slurm options of the driver.

## The chain

| Stage | What it does | One unit |
|---|---|---|
| `digitization` | ACTS digitises the tracker hits, finds and fits tracks and vertices | one run |
| `pandora_reco` | the calorimeter hits are digitised, Pandora builds clusters and particle-flow objects | one run |
| `reco_tables` | the calorimeter, particle-flow and truth tables are written | one run |
| `package_parquet` | the tables are cut into the published files | 1,000 events |
| `verify` | every file is compared with its source, and the links between tables are followed | 1,000 events |
| `block` | distributions of 8 runs are compared with a reference block | 8 runs |

The input is the Geant4 output of Release 1. A run has 1,280 events.

## How we keep it reproducible

1. Before a production starts, we freeze the commit, the configs, the container images and the
   checksums of the inputs into a launch record. Every job compares itself with the record and refuses to start if
   something is different.
2. A job writes into its own folder. Its files are moved into place only when they are
   complete. A killed job leaves nothing behind that looks finished.
3. The production begins with 8 runs and compares their tracks with the previous version. Then it
   makes the first 16 runs up to the final files. The other runs start only if these pass.

## Run it

`docs/V23_RUNBOOK.md` in the production repository has every command. In short:

```bash
python scripts/production/prepare_v23.py --pilot $R --campaign hard_scatter
python scripts/production/v23_control.py freeze $R/launch_spec.yaml --out $R/launch_record.json
python scripts/production/run_v23.py $R/launch_record.json --launch-digest DIGEST --campaign hard_scatter
```

These commands make the 16 runs of a pilot. The full production uses the same driver, `run_v23.py`. The driver requests the nodes,
starts every stage when its inputs are ready, repeats a failed unit once, and stops when a check fails. If it is
stopped, the same command continues where it was.

## Resources

| Sample | Events | Node-hours | Time on 8 nodes | Size of the tables |
|---|---|---|---|---|
| ttbar, no pileup | 1,280,000 | about 80 | about 11 hours | about 2.3 TB |
| ttbar, 200 pileup | 100,000 | about 190 | about 1 day | about 5.6 TB |

These are estimates from pilots. A node is a Perlmutter CPU node with 128 cores. The Geant4 simulation is not included.
