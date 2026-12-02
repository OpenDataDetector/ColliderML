# Physics utilities

Utilities operating on ColliderML tables (Polars DataFrame/LazyFrame) while preserving physical consistency.

## Pileup subsampling

Subsample full-pileup events to a target number of vertices.

Semantics:

- `vertex_primary` labels vertices as integers `1..N` per event
- To target pileup `K`, remove vertices with `vertex_primary > K`
- Remove particles and calo contributions from removed vertices

```python
from colliderml.physics import subsample_pileup

tables_sub = subsample_pileup(tables, target_vertices=50)
```

`tables` is a dict of tables such as `frames` from [Loading](./loading.md).
Filtering runs in Python per event: for 200 ttbar events without
pile-up it took about 4 minutes and 10 GB of memory.

## Decay traversal labels

Label each particle with its primary ancestor in the decay chain:

```python
from colliderml.physics import assign_primary_ancestor

particles_labeled = assign_primary_ancestor(frames["particles"])
```

## Calorimeter calibration

Apply calibration to calo hit energies (and optionally contribution energies).

### Default ODD calibration

```python
from colliderml.physics.calibration import apply_calo_calibration, odd_default_calo_calibration

calo_cal = apply_calo_calibration(frames["calo_hits"], odd_default_calo_calibration())
```

### YAML-based calibration

Provide a YAML mapping keyed by detector IDs or region names:

```yaml
detector_scale:
  ecal_barrel: 37.5
  ecal_endcap: 38.7
  hcal_barrel: 45.0
  hcal_endcap: 46.9
default_scale: 1.0
apply_to_contrib: true
```

```python
from colliderml.physics.calibration import apply_calo_calibration

calo_cal = apply_calo_calibration(frames["calo_hits"], "calibration.yaml")
```


