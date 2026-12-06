# Data Structure

The columns, types and units of the Release 1 tables and of the Release 2 particle-flow pilot (v22), and the ids
that link them. Column lists and types were read from the parquet footers of the published files. Units and id
links were checked on a few events; each table is followed by the checks we made. Where we took a statement from a
README or the dataset card without checking it, we name the source and write "unchecked".

## Files

| | Release 1 | Release 2 pilot v22 |
| :-- | :-- | :-- |
| Where | Hugging Face [`CERN/ColliderML-Release-1`](https://huggingface.co/datasets/CERN/ColliderML-Release-1), config `<channel>_<pileup>_<table>` | [NERSC portal](https://portal.nersc.gov/cfs/m4958/ColliderML/hard_scatter/ttbar/v22/parquet/), `hard_scatter/ttbar/v22/parquet/<group>/<table>/` (PU0) and `full_pileup/ttbar/v22/...` (PU200) |
| Tables | `particles`, `tracker_hits`, `calo_hits`, `tracks` | `truth/particles`, `truth/tracker_simhits`, `reco/tracker_hits`, `reco/tracks`, `reco/truth_tracks`, `reco/calo_cells`, `reco/calo_clusters`, `reco/pfos` |
| Samples | 12 channel and pileup combinations | ttbar only: 10,240 events at PU0, 10,048 at PU200 |
| Events per file | 1,000 at PU0, 100 at PU200, 10,000 in `pileup_only_pu0` | 1,000 at PU0, 100 at PU200 |
| Read with | `colliderml.load()`, `load_tables()` | `pyarrow`, `polars` or `pandas` |

Every table has one row per event. `event_id` (`uint32`) is the only scalar column. Every other column is a list
with one entry per object (particle, hit, cell, track, ...), and per-object lists such as the hits of a track are
lists of lists. The lists of one row are aligned: entry `i` of every list column describes object `i`.

Types below are Arrow types: `float32` is Arrow `float`, and `list<float32>` is `list<element: float>`.

| Check | Files | Result |
| :-- | :-- | :-- |
| one schema per table | every file of Release 1 ttbar PU0 on NERSC and of both v22 samples | yes |
| Hugging Face matches NERSC | first file of each of the 48 Hugging Face configs | same schema per table |
| `event_id` unique per table | first file of each table | yes |
| rows sorted by `event_id` | first file of each table | yes, except v22 `tracker_hits`, `tracker_simhits`, `tracks`, `truth_tracks` |
| schema version in the file metadata | all of the above | none; the files carry no key-value metadata |

Because some v22 files are not sorted, join on `event_id`, never on row position.

## Events with no objects

An event with no objects of a type has no row in that table; it is not stored as an empty row.

| Sample | Table | Rows | Events | Source |
| :-- | :-- | --: | --: | :-- |
| Release 1 ttbar PU0 | `tracks` | 999,998 | 1,000,000 | all file footers |
| Release 1 ttbar PU0 | `particles`, `tracker_hits`, `calo_hits` | 1,000,000 | 1,000,000 | all file footers |
| Release 1 `pileup_only_pu0` | `tracks` | 6,109 | first 10,000 | dataset card, unchecked |
| Release 1 `pileup_only_pu0` | `tracker_hits` | 7,323 | first 10,000 | dataset card, unchecked |
| Release 1 `pileup_only_pu0` | `calo_hits` | 7,373 | first 10,000 | dataset card, unchecked |
| v22 PU0 | every table | 10,240 | 10,240 | all files |
| v22 PU200 | every table but `truth/particles` | 10,048 | 10,048 | all files |
| v22 PU200 | `truth/particles` | 10,100 | 10,048 | all files; the Release 1 files run to event 10,099 |

Join on `event_id` starting from the union of the event ids, and read a missing row as zero objects. An inner
join drops those events.

```python
import polars as pl

# frames: dict of table name -> pl.DataFrame, e.g. from colliderml.core.collect_tables
ids = pl.concat([f.select("event_id") for f in frames.values()]).unique().sort("event_id")
tracks = ids.join(frames["tracks"], on="event_id", how="left")
n_tracks = tracks.select("event_id", pl.col("track_id").list.len().fill_null(0).alias("n_tracks"))
```

## Release 1 tables

The checks used Release 1 ttbar PU0 from NERSC; the events are listed with each check.

### particles

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | event number |
| `particle_id` | `list<uint64>` | | edm4hep MCParticle index in the event; the id every other table uses |
| `pdg_id` | `list<int64>` | | PDG code (nuclei have 10-digit codes) |
| `mass` | `list<float32>` | GeV | |
| `energy` | `list<float32>` | GeV | |
| `charge` | `list<float32>` | e | |
| `vx`, `vy`, `vz` | `list<float32>` | mm | production vertex |
| `time` | `list<float32>` | ns | production time |
| `px`, `py`, `pz` | `list<float32>` | GeV | momentum at production |
| `perigee_d0`, `perigee_z0` | `list<float32>` | mm | truth perigee from ACTS; NaN where ACTS gives none |
| `vertex_primary` | `list<uint16>` | | primary-vertex index |
| `parent_id` | `list<int64>` | | `particle_id` of the parent |
| `primary` | `list<bool>` | | true for particles not created by Geant4 (v21 README) |

| Check | Events | Result |
| :-- | :-- | :-- |
| `energy` vs sqrt(p² + m²) | 0 to 19 | equal to 1e-7 relative: GeV |
| muon `mass` | 0 to 19 | 0.10566 |
| `particle_id` | 0 | not 0 to n-1: 1,846 of the 2,034 MCParticles are kept; the others are generator history |
| primary particles whose `parent_id` is not in the table | 0 to 99 | 42% (the parents are generator history) |
| `parent_id = -1` | 0 to 19, PU0 and PU200 | none |
| `vertex_primary` | 0 to 19 | 1 for every particle at PU0; 1 to 235 at PU200 |
| `perigee_d0` is NaN | 0 to 2 | 56% to 66% of the particles |
| `num_tracker_hits`, `num_calo_hits` | all files | not present |

The dataset card lists `num_tracker_hits` and `num_calo_hits` and gives `parent_id = -1` for particles without a
parent; neither holds in the files. The card says `vertex_primary = 1` is the hard scatter (unchecked).

### tracker_hits

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `x`, `y`, `z` | `list<float32>` | mm | digitised hit position |
| `true_x`, `true_y`, `true_z` | `list<float32>` | mm | Geant4 position |
| `time` | `list<float32>` | ns | Geant4 hit time |
| `particle_id` | `list<uint64>` | | particle that made the hit |
| `detector` | `list<uint8>` | | tracker code, see [detector codes](#detector-codes) |
| `volume_id` | `list<uint8>` | | ACTS volume |
| `layer_id` | `list<uint16>` | | ACTS layer |
| `surface_id` | `list<uint32>` | | ACTS sensitive surface |

| Check | Events | Result |
| :-- | :-- | :-- |
| hit radius, 1st to 99th percentile | 0 to 19 | 32 to 1,026 mm |
| measured minus true position, median, pixel volumes 16 to 18 | 0 to 4 | 0.01 mm |
| same, short strips 23 to 25 | 0 to 4 | 0.1 mm |
| same, long strips 28 to 30 | 0 to 4 | 27 to 35 mm: the position along the strip is not measured |
| `particle_id` found in `particles` | 0 to 19 | 100% |

### calo_hits

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `detector` | `list<uint8>` | | calorimeter code, see [detector codes](#detector-codes) |
| `total_energy` | `list<float32>` | GeV | Geant4 energy deposited in the active material of the cell (uncalibrated) |
| `x`, `y`, `z` | `list<float32>` | mm | cell position |
| `contrib_particle_ids` | `list<list<uint64>>` | | particles that deposited energy in the cell, one entry per particle |
| `contrib_energies` | `list<list<float32>>` | GeV | deposit of each of those particles |
| `contrib_times` | `list<list<float32>>` | ns | time of each contribution |

| Check | Events | Result |
| :-- | :-- | :-- |
| `total_energy` vs sum of `contrib_energies` | 0 to 19 | equal to 1e-7 relative |
| lengths of the three `contrib_` lists of a cell | 0 to 19 | equal |
| true energy / summed deposit, primary photons above 10 GeV, abs(eta) < 1, shower only in the ECAL barrel | 0 to 199 (25 photons) | median 38.0, 16th to 84th percentile 36.4 to 39.5 |
| a particle listed twice in one cell | 0 to 4 | never; the ids are not always ascending |
| `contrib_particle_ids` found in `particles` | 0 to 19 | 100% |

The energies are Geant4 deposits in the active material. The ratio of 38 matches the ECAL barrel factor of 37.5 in
`colliderml.physics.constants.ODD_CALO_SCALING_V0`, which [Physics utilities](/library/physics) applies.

### tracks

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `d0`, `z0` | `list<float32>` | mm | perigee impact parameters |
| `phi`, `theta` | `list<float32>` | rad | |
| `qop` | `list<float32>` | e/GeV | charge over momentum |
| `majority_particle_id` | `list<uint64>` | | particle with the most hits on the track; 2**64 - 1 if none |
| `hit_ids` | `list<list<uint32>>` | | positions of the hits of the track in the `tracker_hits` lists of the event, 0-based |
| `track_id` | `list<uint16>` | | 0 to n-1 within the event |

| Check | Events | Result |
| :-- | :-- | :-- |
| abs(1/qop) sin(theta) / pT of the majority particle | 0 to 19 | median 0.9998: e/GeV |
| `d0` minus `perigee_d0` of the majority particle | 0 to 19 | median 0.001 mm |
| `hit_ids` below the hit count of the event | 0 to 19 | always |
| hits of a track made by its majority particle | 0 to 4 | 99.2% |
| `track_id` is 0 to n-1 | 0 to 19 | yes |
| `majority_particle_id = 2**64 - 1` | 0 to 19 | none (v22 has such tracks; the value is from the v20 README) |

### Detector codes

From `colliderml.physics.detector_enums`. The Release 1 tracker codes follow `volume_id` as listed (events 0 to 2).

| Code | Detector | Release 1 `volume_id` |
| :-- | :-- | :-- |
| 0, 1, 2 | pixel negative endcap, barrel, positive endcap | 16, 17, 18 |
| 3, 4, 5 | short strips negative endcap, barrel, positive endcap | 23, 24, 25 |
| 6, 7, 8 | long strips negative endcap, barrel, positive endcap | 28, 29, 30 |
| 9, 10, 11 | ECAL negative endcap, barrel, positive endcap | |
| 12, 13, 14 | HCAL negative endcap, barrel, positive endcap | |

## Release 2 pilot v22 tables

The v22 tables hold ACTS and Pandora reconstruction of the Release 1 ttbar events, as described in the
[PU0](https://portal.nersc.gov/cfs/m4958/ColliderML/hard_scatter/ttbar/v22/) and
[PU200](https://portal.nersc.gov/cfs/m4958/ColliderML/full_pileup/ttbar/v22/) READMEs. PU0 and PU200 have the
same columns in every table except `truth/particles`. Pilot data: the next version (v23) changes some of what
follows.

Unless a check names other events, it used the first ten PU0 events and the first two PU200 events.

### truth/particles

At PU0 this is the complete record of every MCParticle: generator history and Geant4 particles. At PU200 the files
are the Release 1 files, with the Release 1 columns.

The PU0 table has the Release 1 columns, with the same units, plus:

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `generator_status` | `list<int32>` | | edm4hep generatorStatus: 0 for Geant4 particles, Pythia 8 codes otherwise |
| `simulator_status` | `list<int32>` | | edm4hep simulatorStatus bit word |
| `color_a`, `color_b` | `list<int32>` | | 0 for every particle |
| `parent_ids`, `daughter_ids` | `list<list<int64>>` | | all parent and daughter `particle_id`s |
| `endpoint_x`, `endpoint_y`, `endpoint_z` | `list<float32>` | mm | end vertex |
| `endpoint_px`, `endpoint_py`, `endpoint_pz` | `list<float32>` | GeV | momentum at the end vertex |

| Check | Events | Result |
| :-- | :-- | :-- |
| `particle_id` is 0 to n-1 | 0 | yes |
| `parent_id = -1` | 0 | the two beams |
| Release 1 particles present with the same `particle_id`, `pdg_id`, `px`, `pz` | 0 to 4, 9000 to 9002 | all |
| `color_a`, `color_b` | first file (1,000 events) | 0 everywhere |
| `vertex_primary` | 0 to 2 | 0 or 1 (0 for particles ACTS does not hold, v21 README) |

The v21 README calls `color_a` and `color_b` "colour-flow tags from the generator"; the files hold zeros. The bit
meanings of `simulator_status` and the `generator_status` ranges are in the v21 README.

### truth/tracker_simhits

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `true_x`, `true_y`, `true_z` | `list<float32>` | mm | Geant4 hit position |
| `true_time` | `list<float32>` | ns | |
| `tpx`, `tpy`, `tpz`, `tE` | `list<float32>` | GeV | four-momentum of the particle at the hit |
| `dE` | `list<float32>` | GeV | deposited energy |
| `particle_id` | `list<uint64>` | | particle that made the hit |
| `hit_index` | `list<uint16>` | | 65535 for every hit (not filled) |
| `detector` | `list<uint8>` | | see [known issues](#known-issues-in-v22) |
| `volume_id`, `layer_id`, `surface_id` | `list<uint8>`, `list<uint16>`, `list<uint32>` | | ACTS geometry ids |

| Check | Result |
| :-- | :-- |
| `tE` / sqrt(p² + m²), m from `particles` | 1.000 from the 1st to the 99th percentile: GeV |
| `dE` median | 8.3e-5 GeV (83 keV) |
| `true_time`, 1st percentile and median | 0.14 ns and 5.6 ns, for hits at r of 32 mm and beyond |
| `particle_id` found in `particles` | 100% |

### reco/tracker_hits

Digitised clusters from the ACTS geometric digitisation (v20 README).

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `loc0`, `loc1` | `list<float32>` | mm | local coordinates on the sensor surface |
| `var_loc0`, `var_loc1` | `list<float32>` | mm² | their variances |
| `time`, `var_time` | `list<float32>` | | 0 for every hit (not filled) |
| `subspace` | `list<uint8>` | | 1: `loc0` measured; 3: `loc0` and `loc1` measured |
| `x`, `y`, `z` | `list<float32>` | mm | global position |
| `detector` | `list<uint8>` | | see [known issues](#known-issues-in-v22) |
| `volume_id`, `layer_id`, `surface_id` | `list<uint8>`, `list<uint16>`, `list<uint32>` | | ACTS geometry ids |
| `size_loc0`, `size_loc1` | `list<uint16>` | channels | cluster size along each local axis |
| `n_channels` | `list<uint16>` | | channels in the cluster |
| `sum_activation` | `list<float32>` | | summed channel activation (unit unchecked) |
| `local_eta`, `local_phi`, `global_eta`, `global_phi`, `eta_angle`, `phi_angle` | `list<float32>` | | 0 for every hit (not filled) |
| `particle_ids` | `list<list<uint64>>` | | particles with a simhit in the cluster |
| `simhit_ids` | `list<list<uint32>>` | | positions of those simhits in the `tracker_simhits` lists of the event, 0-based |

| Check | Events | Result |
| :-- | :-- | :-- |
| sqrt(`var_loc0`), median and 99th percentile | | 0.015 mm and 0.036 mm: mm² |
| `subspace` and `var_loc1` | 0 to 2 | `var_loc1 = 0` exactly when `subspace = 1` (strip hits); pixel hits all have 3 |
| particles of the `simhit_ids` simhits equal `particle_ids` | | for every hit (36,088 at PU0) |
| entries of `particle_ids` per hit | | 1 or 2 (1st to 99th percentile) |
| the "not filled" columns | first PU0 file; PU200 events 5,000 to 5,099 | 0 everywhere |

### reco/tracks and reco/truth_tracks

`tracks` are ACTS CKF tracks after ambiguity resolution; `truth_tracks` are a fit of the hits assigned by truth
(v20 README). Both have the Release 1 track columns with the same units, plus:

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `t` | `list<float32>` | | track time parameter (unit unchecked) |
| `hit_outlier` | `list<list<bool>>` | | one flag per `hit_ids` entry |
| `cov_d0_d0`, `cov_d0_z0`, ..., `cov_qop_qop` | `list<float32>` | products of the parameter units | the 15 upper-triangle entries of the 5x5 covariance of (d0, z0, phi, theta, qop) |
| `chi2`, `ndf` | `list<float32>`, `list<int32>` | | fit chi² and degrees of freedom |
| `n_measurements`, `n_outliers`, `n_holes`, `n_shared_hits` | `list<int32>` | | hit counts |

| Check | Result |
| :-- | :-- |
| `n_measurements + n_outliers` vs length of `hit_ids` | equal for every track |
| length of `hit_outlier` vs length of `hit_ids` | equal for every track |
| `hit_ids` index `reco/tracker_hits` | in range; for `truth_tracks` every hit belongs to the majority particle, for `tracks` the median fraction is 1.0 |
| pT / truth pT, median | 0.999 |
| (d0 - truth `perigee_d0`) / sqrt(`cov_d0_d0`), PU0 `tracks` | median 0.03; 16th to 84th percentile -1.25 to 1.16 |
| `majority_particle_id = 2**64 - 1`, PU0 | 8 of 483 tracks |
| `majority_particle_id = 2**64 - 1`, PU200 | 76 of 2,265 tracks |
| `t` | between -2.3 and -0.1 |
| same tracks as Release 1 | no: a new reconstruction (event 0 has 18 tracks in both, 17 with the same majority particle) |

### reco/calo_cells

DDCaloDigi digitised cells (v20 README).

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `detector` | `list<uint8>` | | calorimeter code 9 to 14, see [detector codes](#detector-codes) |
| `cell_id` | `list<uint64>` | | cell identifier, unique within the event |
| `energy` | `list<float32>` | GeV | digitised, calibrated cell energy |
| `x`, `y`, `z` | `list<float32>` | mm | cell position |
| `time` | `list<float32>` | ns (v20 README) | median 0.3 ns |
| `contrib_particle_ids` | `list<list<uint64>>` | | particles that deposited energy in the cell, one entry per particle, ascending |
| `contrib_energies` | `list<list<float32>>` | GeV | Geant4 deposit of each particle in the active material of the cell (uncalibrated) |

### reco/calo_clusters

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `cluster_id` | `list<uint32>` | | 0 to n-1 within the event |
| `energy` | `list<float32>` | GeV | calibrated cluster energy from Pandora |
| `x`, `y`, `z` | `list<float32>` | mm | cluster position |
| `cell_ids` | `list<list<uint64>>` | | `calo_cells.cell_id` of the member cells |

### reco/pfos

| Column | Type | Unit | Content |
| :-- | :-- | :-- | :-- |
| `event_id` | `uint32` | | |
| `pfo_id` | `list<uint32>` | | 0 to n-1 within the event |
| `pdg` | `list<int32>` | | Pandora particle type: ±11, ±13, ±211, 22, 2112 |
| `charge` | `list<int8>` | e | -1, 0 or 1 |
| `energy` | `list<float32>` | GeV | |
| `px`, `py`, `pz` | `list<float32>` | GeV | |
| `goodness_of_pid` | `list<float32>` | | 0 for every PFO (not filled) |
| `cluster_ids` | `list<list<uint32>>` | | `calo_clusters.cluster_id`, 0 or 1 entries |
| `track_ids` | `list<list<uint32>>` | | `track_id` in `reco/tracks`, 0 or 1 entries |

| Check | Result |
| :-- | :-- |
| E² - p² for ±211 | 0.0195 GeV², the pion mass squared |
| E² - p² for ±13 | 0.0112 GeV², the muon mass squared |
| E² - p² for 11, 22, 2112 | 0 |
| tracks of charged PFOs | exactly one each |
| tracks of neutral PFOs | none |

### Calorimeter truth and energies

Each cell lists every particle that deposited energy in it, with its Geant4 deposit in GeV (`contrib_energies`).
These deposits are uncalibrated, as in Release 1: cell `energy` / sum of `contrib_energies` has a median of 38.6 at
PU0 and 38.7 at PU200. To share the calibrated energy of a cell among particles, weight `energy` by the fraction of
the summed deposit of each particle. The PU200 README gives the contributions in MeV; the files hold GeV.

The particle in `contrib_particle_ids` is the one that deposited the energy, often a shower secondary. Follow
`parent_ids` at PU0, or `parent_id`, to the particle that entered the calorimeter (v20 README).

| Check | Result |
| :-- | :-- |
| cells in more than one cluster | none |
| `cell_ids` entries found in `calo_cells` | 100% |
| cells in a cluster | 95% at PU0, 97% at PU200 |
| clusters per PFO | 0 or 1 |
| PFOs per cluster | exactly 1 |
| PFOs without a cluster | charged pions with a track (79 in PU0 events 0 to 39) |

Pandora stores no per-cell energy fraction. The cluster `energy` is the calibrated energy from Pandora and differs
from the sum of the cell energies. Their ratio depends on the PFO type and on where the cells are. Median per cluster in PU0
events 0 to 39, rows with fewer than 100 clusters left out:

| PFO type | Cells | Clusters | Cluster energy / sum of cell energy |
| :-- | :-- | --: | --: |
| photon, electron | ECAL only | 5,116 | 1.031 |
| charged pion, neutral hadron | ECAL only | 2,576 | 1.19 |
| charged pion | ECAL and HCAL | 1,238 | 1.70 |
| neutral hadron | ECAL and HCAL | 748 | 1.98 |
| neutral hadron | HCAL only | 311 | 3.34 |
| all, weighted by energy | | 10,089 | 1.37 |

At PU200 the HCAL-only ratio is lower, 2.8 to 2.9 in the two files checked; the photon and electron ratio is the same.

### Known issues in v22

| Issue | Checked | Advice |
| :-- | :-- | :-- |
| `detector` in `tracker_hits` and `tracker_simhits` is 6, 7, 8 for the pixel volumes and 255 for the strip volumes; Release 1 uses 0 to 8 | PU0 events 0 to 39, first PU0 file | use `volume_id` |
| the last ECAL layer and the last HCAL layer have `energy = 0` while their `contrib_energies` are not 0 | see below | drop these layers, or treat their energy as missing; fixed in v23 |
| about 0.2% of PU200 events have truth ids, mostly in `contrib_particle_ids`, with no row in `truth/particles` | unchecked (PU200 README) | a join drops those entries; fixed in v23 |
| `tracker_hits.time`, `var_time` and the six angle columns, `tracker_simhits.hit_index`, `pfos.goodness_of_pid` and, at PU0, `particles.color_a`, `color_b` are constant | first file of each | ignore them |

In PU0 events 0 to 9, 1% of the cells have zero energy. They are the outermost cells of each calorimeter:

| Detector | Zero-energy cells at |
| :-- | :-- |
| ECAL endcaps | abs(z) = 3,440 mm, the largest; every cell there |
| HCAL endcaps | abs(z) = 5,432 mm, the largest; every cell there |
| ECAL barrel | r = 1,490 to 1,519 mm (largest r: 1,519 mm) |
| HCAL barrel | r = 3,441 to 3,480 mm (largest r: 3,480 mm) |

The READMEs list the physics limitations of the Pandora reconstruction: muon ID, photon and electron purity,
resolution for neutral hadrons, and pileup subtraction for jets.

## How tables join

All ids are per event: join on `event_id` plus the id.

| From | Column | To | Checked |
| :-- | :-- | :-- | :-- |
| `tracks` (both releases), `truth_tracks` | `hit_ids` | position in the `tracker_hits` lists of the event | indices in range; hit truth matches the majority particle |
| `tracks`, `truth_tracks` | `majority_particle_id` | `particles.particle_id` | |
| Release 1 `tracker_hits` | `particle_id` | `particles.particle_id` | 100% found |
| Release 1 `calo_hits` | `contrib_particle_ids` | `particles.particle_id` | 100% found |
| v22 `tracker_hits` | `particle_ids` | `particles.particle_id` | 100% found |
| v22 `tracker_hits` | `simhit_ids` | position in the `tracker_simhits` lists of the event | particles agree for every hit |
| v22 `tracker_simhits` | `particle_id` | `particles.particle_id` | 100% found |
| `calo_cells` | `contrib_particle_ids` | `particles.particle_id` | 100% found |
| `calo_clusters` | `cell_ids` | `calo_cells.cell_id` | 100% found |
| `pfos` | `cluster_ids` | `calo_clusters.cluster_id` | 100% found |
| `pfos` | `track_ids` | `track_id` in `reco/tracks` | 100% found |
| PU0 `particles` | `parent_id`, `parent_ids`, `daughter_ids` | `particles.particle_id` | |

Between the releases:

| Id | Same in Release 1 and v22 | Checked |
| :-- | :-- | :-- |
| `event_id` | yes: run × 1280 + position in the run at PU0, run × 64 + position at PU200 (READMEs) | PU0 events 0 to 4 and 9000 to 9002: same particles; summed Geant4 calorimeter deposit within 0.5% in 7 of the 8 events, 4.5% in one |
| `particle_id` | yes | see [truth/particles](#truth-particles) |
| `track_id`, `hit_ids` | no: tracks and hits were reconstructed again | |
| cells | Release 1 calorimeter hits have no cell id | |

PFO to cluster, track and truth with Polars (run on PU0 events 0 to 4):

```python
import polars as pl

base = "v22/parquet"  # local copy of hard_scatter/ttbar/v22/parquet

def objects(path):
    """One row per object: explode the list columns of an event table."""
    df = pl.read_parquet(f"{base}/{path}/*.parquet")
    return df.explode([c for c in df.columns if c != "event_id"])

pfos = objects("reco/pfos").with_columns(
    pl.col("cluster_ids").list.first().alias("cluster_id"),
    pl.col("track_ids").list.first().alias("track_id"),
)
clusters = objects("reco/calo_clusters")
cells = objects("reco/calo_cells")
tracks = objects("reco/tracks").with_columns(pl.col("track_id").cast(pl.UInt32))

pfo_cluster = pfos.join(clusters.rename({"energy": "cluster_energy"}), on=["event_id", "cluster_id"], how="left")
pfo_track = pfos.join(tracks.select("event_id", "track_id", "majority_particle_id"),
                      on=["event_id", "track_id"], how="left")

# Geant4 deposit per (cluster, particle), GeV
cell_truth = (
    cells.select("event_id", "cell_id", "contrib_particle_ids", "contrib_energies")
    .explode(["contrib_particle_ids", "contrib_energies"])
    .rename({"contrib_particle_ids": "particle_id", "contrib_energies": "deposit"})
)
cluster_truth = (
    clusters.select("event_id", "cluster_id", "cell_ids")
    .explode("cell_ids")
    .rename({"cell_ids": "cell_id"})
    .join(cell_truth, on=["event_id", "cell_id"])
    .group_by("event_id", "cluster_id", "particle_id")
    .agg(pl.col("deposit").sum())
)
```

Track to hits to particles in Release 1:

```python
hits = (
    frames["tracker_hits"]
    .with_columns(pl.int_ranges(pl.col("x").list.len(), dtype=pl.UInt32).alias("hit_id"))
    .explode(["hit_id", "x", "y", "z", "particle_id"])
    .select("event_id", "hit_id", "x", "y", "z", "particle_id")
)
track_hits = (
    frames["tracks"]
    .select("event_id", "track_id", "majority_particle_id", "hit_ids")
    .explode(["track_id", "majority_particle_id", "hit_ids"])
    .explode("hit_ids")
    .rename({"hit_ids": "hit_id"})
    .join(hits, on=["event_id", "hit_id"])
)
```

## Release 1 to Release 2

| Release 1 | v22 | Change |
| :-- | :-- | :-- |
| `particles` | `truth/particles` | PU0: every MCParticle and 12 more columns (status words, colour, parent and daughter lists, end vertex). PU200: the Release 1 files |
| | `truth/tracker_simhits` | new: Geant4 tracker hits, with the true positions that Release 1 kept in `tracker_hits` |
| `tracker_hits` | `reco/tracker_hits` | new digitisation. `true_x/y/z` moved to `tracker_simhits`; `particle_id` (one per hit) became `particle_ids` (a list) and `simhit_ids`; local coordinates, variances and cluster shape added; `detector` codes differ |
| `tracks` | `reco/tracks` | new reconstruction; the 9 Release 1 columns plus time, outlier flags, covariance, chi², ndf and hit counts |
| | `reco/truth_tracks` | new |
| `calo_hits` | `reco/calo_cells` | `total_energy` (Geant4 deposit) became `energy` (digitised, calibrated); `cell_id` and `time` added; `contrib_times` dropped; `contrib_particle_ids` and `contrib_energies` keep their meaning |
| | `reco/calo_clusters`, `reco/pfos` | new: Pandora clusters and particle-flow objects |

## Column lists in the library

`colliderml.core.schema` returns the column names and Arrow types of each table from a JSON file that
`scripts/make_schema_json.py` writes from the published files. The parquet files carry no schema version, so
compare columns:

```python
from colliderml.core import schema

schema.datasets()                          # ['release-1', 'v22-pu0', 'v22-pu200']
schema.tables("v22-pu0")                   # ['particles', 'tracker_simhits', ...]
schema.columns("release-1", "tracks")      # ['event_id', 'd0', 'z0', ...]
schema.missing_columns(frames["tracks"], "release-1", "tracks")  # [] if all columns are present
```

## Sources

- Parquet files on NERSC CFS, `/global/cfs/cdirs/m4958/data/ColliderML/simulation/`, read on 2026-12-04: Release 1
  `hard_scatter/ttbar/v1` and the PU200 particles in `full_pileup/ttbar/v22`; v22 `hard_scatter/ttbar/v22` and
  `full_pileup/ttbar/v22`.
- Hugging Face `CERN/ColliderML-Release-1`: the first file of every config, and the
  [dataset card](https://huggingface.co/datasets/CERN/ColliderML-Release-1).
- The READMEs of `hard_scatter/ttbar/v20`, `v21`, `v22` and `full_pileup/ttbar/v22` on the NERSC portal.
