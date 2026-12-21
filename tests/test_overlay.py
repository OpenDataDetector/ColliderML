"""Unit tests for colliderml.overlay (no network).

Synthetic tables with the Release 1 schema: 6 hard-scatter events (ids
100..105) and a pool of 40 sub-events (ids 0..39). Every event has 3
particles with ids 1..3 (the same ids in every event, as in the released
files, where ids are only unique within an event), 2 tracker hits and 2
calorimeter cells. All events share cell (detector 9, x=1) and each has one
cell of its own, so the overlay has cells to merge.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import colliderml
from colliderml import overlay
from colliderml.linked import Event
from colliderml.overlay import iter_overlay_pileup, overlay_pileup, sample_overlay_map


def _tables(event_ids, with_empty: bool = False):
    u64, f32 = pl.List(pl.UInt64), pl.List(pl.Float32)
    n = len(event_ids)
    particles = pl.DataFrame(
        {
            "event_id": event_ids,
            "particle_id": [[1, 2, 3]] * n,
            "pdg_id": [[2212, 211, -211]] * n,
            "energy": [[float(e), 1.0, 2.0] for e in event_ids],
            "vertex_primary": [[1, 1, 1]] * n,
            "parent_id": [[-1, 1, 7]] * n,  # 7 is not stored (generator record)
        },
        schema_overrides={
            "event_id": pl.UInt32,
            "particle_id": u64,
            "energy": f32,
            "vertex_primary": pl.List(pl.UInt16),
            "parent_id": pl.List(pl.Int64),
        },
    )
    hit_events = event_ids[:-1] if with_empty else event_ids  # last event: no hits, no cells
    m = len(hit_events)
    tracker_hits = pl.DataFrame(
        {
            "event_id": hit_events,
            "x": [[float(e), float(e) + 0.5] for e in hit_events],
            "particle_id": [[2, 3]] * m,
        },
        schema_overrides={"event_id": pl.UInt32, "x": f32, "particle_id": u64},
    )
    calo_hits = pl.DataFrame(
        {
            "event_id": hit_events,
            "detector": [[9, 10]] * m,
            "total_energy": [[3.0, 0.5]] * m,
            "x": [[1.0, 1000.0 + e] for e in hit_events],
            "y": [[2.0, 2.0]] * m,
            "z": [[3.0, 3.0]] * m,
            "contrib_particle_ids": [[[2, 3], [3]]] * m,
            "contrib_energies": [[[1.0, 2.0], [0.5]]] * m,
            "contrib_times": [[[0.1, 0.2], [0.3]]] * m,
        },
        schema_overrides={
            "event_id": pl.UInt32,
            "detector": pl.List(pl.UInt8),
            "total_energy": f32,
            "x": f32,
            "y": f32,
            "z": f32,
            "contrib_particle_ids": pl.List(u64),
            "contrib_energies": pl.List(f32),
            "contrib_times": pl.List(f32),
        },
    )
    return {"particles": particles, "tracker_hits": tracker_hits, "calo_hits": calo_hits}


@pytest.fixture
def hard_scatter():
    return _tables(list(range(100, 106)))


@pytest.fixture
def pool():
    return _tables(list(range(40)), with_empty=True)


# -- sampling ------------------------------------------------------------------


def test_poisson_mean() -> None:
    m = sample_overlay_map(range(2000), range(50_000), mu=20, max_reuse=10, seed=0)
    n = m["n_pileup"].to_numpy()
    assert abs(n.mean() - 20) < 0.4  # standard error 0.1
    assert abs(n.var() - 20) < 3
    assert (m["pileup_event_ids"].list.len() == m["n_pileup"]).all()


def test_max_reuse_respected_and_no_repeat_within_event() -> None:
    # 100 events * mu 30 = 3000 draws from 320 pool events: close to the cap of 3200.
    m = sample_overlay_map(range(100), range(320), mu=30, max_reuse=10, seed=3)
    used = m.explode("pileup_event_ids")["pileup_event_ids"].drop_nulls()
    assert used.value_counts()["count"].max() <= 10
    assert (m["pileup_event_ids"].list.n_unique() == m["n_pileup"]).all()
    one = sample_overlay_map(range(10), range(100), mu=8, max_reuse=1, seed=1)
    assert one.explode("pileup_event_ids")["pileup_event_ids"].is_unique().all()


def test_pool_too_small() -> None:
    with pytest.raises(ValueError, match="pool too small"):
        sample_overlay_map(range(100), range(100), mu=200, max_reuse=10, seed=0)  # needs ~2000
    with pytest.raises(ValueError, match="pool too small"):
        sample_overlay_map(range(1), range(50), mu=200, max_reuse=10, seed=0)  # 200 different ones
    with pytest.raises(ValueError, match="unique"):
        sample_overlay_map(range(1), [1, 1, 2], mu=1)


def test_deterministic_with_seed(hard_scatter, pool) -> None:
    a = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=42)
    b = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=42)
    c = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=43)
    for name in a:
        assert a[name].equals(b[name])
    assert not a["overlay_map"].equals(c["overlay_map"])


# -- combined events -----------------------------------------------------------


def test_tables_and_counts(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=1)
    assert set(out) == {"particles", "tracker_hits", "calo_hits", "overlay_map"}  # no tracks
    omap = out["overlay_map"]
    assert omap["event_id"].to_list() == list(range(100, 106))
    for name in ("particles", "tracker_hits", "calo_hits"):
        assert out[name]["event_id"].to_list() == list(range(100, 106))
        assert out[name].schema["event_id"] == pl.UInt32
    n = omap["n_pileup"].to_numpy()
    assert out["particles"]["particle_id"].list.len().to_list() == (3 * (n + 1)).tolist()
    # pool event 39 has no hits and no cells
    with_hits = np.array([sum(i != 39 for i in ids) for ids in omap["pileup_event_ids"].to_list()])
    assert out["tracker_hits"]["x"].list.len().to_list() == (2 * (with_hits + 1)).tolist()
    # one shared cell + one own cell per sub-event
    assert out["calo_hits"]["x"].list.len().to_list() == (with_hits + 2).tolist()
    for col, dt in hard_scatter["particles"].schema.items():
        assert out["particles"].schema[col] == dt


def test_ids_unique_and_subevents_marked(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=1)
    for row in out["particles"].iter_rows(named=True):
        ids, sub = row["particle_id"], row["subevent"]
        assert len(set(ids)) == len(ids)
        assert ids[:3] == [1, 2, 3] and sub[:3] == [0, 0, 0]  # hard scatter first, ids unchanged
        assert sub == sorted(sub)
        assert [v - 1 for v in row["vertex_primary"]] == sub
        # the unstored parent (7 + offset) must not collide with a stored particle
        unstored = {p for p in row["parent_id"] if p >= 0} - set(ids)
        assert len(unstored) == sub[-1] + 1  # one per sub-event, none became a stored id
    hits = out["tracker_hits"].row(0, named=True)
    assert hits["subevent"][:2] == [0, 0] and hits["x"][:2] == [100.0, 100.5]
    omap = out["overlay_map"].row(0, named=True)
    assert omap["particle_id_offsets"] == [8 * (k + 1) for k in range(omap["n_pileup"])]  # span = 7 + 1


def test_links_resolve(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=6, max_reuse=10, seed=2)
    ev = Event(out, 101)
    used = out["overlay_map"].filter(pl.col("event_id") == 101)["pileup_event_ids"][0].to_list()
    assert len(ev.particles) == 3 * (len(used) + 1)
    by_sub = {}
    for p in ev.particles:
        by_sub.setdefault(p.subevent, []).append(p)
    for k, (proton, pip, pim) in by_sub.items():
        source = 101 if k == 0 else used[k - 1]
        assert proton.energy == float(source)  # the particles of the right source event
        assert pip.parent() == proton and proton.parent() is None and pim.parent() is None
        assert proton.children() == [pip]
        if source == 39:
            assert pip.hits() == [] and pip.calo_contributions() == []
            continue
        assert [h.x for h in pip.hits()] == [float(source)]
        assert [h.x for h in pim.hits()] == [float(source) + 0.5]
        assert all(h.subevent == k for h in pip.hits())
        assert [c.energy for c in pip.calo_contributions()] == [1.0]
        assert sorted(c.energy for c in pim.calo_contributions()) == [0.5, 2.0]
    for cell in ev.calo_cells:
        assert all(c.particle() is not None for c in cell.contributions())
        assert sum(c.energy for c in cell.contributions()) == pytest.approx(cell.total_energy)
    assert all(h.particle() is not None for h in ev.tracker_hits)


def test_calo_energy_conserved_and_cells_merged(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=5)
    for row, omap in zip(out["calo_hits"].iter_rows(named=True), out["overlay_map"].iter_rows(named=True)):
        n = 1 + sum(i != 39 for i in omap["pileup_event_ids"])
        assert sum(row["total_energy"]) == pytest.approx(3.5 * n)
        keys = list(zip(row["detector"], row["x"], row["y"], row["z"]))
        assert len(set(keys)) == len(keys)
        shared = keys.index((9, 1.0, 2.0, 3.0))
        assert shared == 0  # hard-scatter cells come first
        assert row["total_energy"][shared] == pytest.approx(3.0 * n)
        assert len(row["contrib_particle_ids"][shared]) == 2 * n
        assert len(set(row["contrib_particle_ids"][shared])) == 2 * n
        assert sum(row["contrib_energies"][shared]) == pytest.approx(3.0 * n)


def test_overlay_map_rebuilds_the_same_events(hard_scatter, pool) -> None:
    a = overlay_pileup(hard_scatter, pool, mu=5, max_reuse=10, seed=9)
    b = overlay_pileup(hard_scatter, pool, overlay_map=a["overlay_map"], batch_size=4)
    lazy = overlay_pileup(
        {k: v.lazy() for k, v in hard_scatter.items()}, {k: v.lazy() for k, v in pool.items()}, mu=5, seed=9
    )
    for name in a:
        assert a[name].equals(b[name])
        assert a[name].equals(lazy[name])


def test_batches_and_table_choice(hard_scatter, pool) -> None:
    batches = list(iter_overlay_pileup(hard_scatter, pool, mu=3, seed=0, batch_size=4, tables=["particles"]))
    assert [b["particles"].height for b in batches] == [4, 2]
    assert set(batches[0]) == {"particles", "overlay_map"}
    with pytest.raises(KeyError):
        overlay_pileup(hard_scatter, pool, tables=["tracks"])
    with pytest.raises(KeyError):
        overlay_pileup({"tracker_hits": hard_scatter["tracker_hits"]}, pool)


def test_mu_zero_returns_the_hard_scatter(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=0, seed=0)
    assert out["overlay_map"]["n_pileup"].to_list() == [0] * 6
    assert out["particles"].drop("subevent").equals(hard_scatter["particles"])
    assert out["calo_hits"].equals(hard_scatter["calo_hits"])


def test_capacity_close_to_the_bound() -> None:
    # bound: 10000 * 10 / 200 = 500 events; 97% of it must work
    for seed in range(3):
        m = sample_overlay_map(range(485), range(10_000), mu=200, max_reuse=10, seed=seed)
        used = m.explode("pileup_event_ids")["pileup_event_ids"]
        assert used.value_counts()["count"].max() <= 10
        assert (m["pileup_event_ids"].list.n_unique() == m["n_pileup"]).all()


def test_duplicate_hard_scatter_event_id_raises(hard_scatter, pool) -> None:
    two = {k: pl.concat([v, v]) for k, v in hard_scatter.items()}  # e.g. two channels concatenated
    with pytest.raises(ValueError, match="one channel at a time"):
        overlay_pileup(two, pool, mu=2, seed=0)
    with pytest.raises(ValueError, match="one channel at a time"):
        overlay_pileup(two, pool, overlay_map=pl.DataFrame({"event_id": [100], "pileup_event_ids": [[0]]}))
    with pytest.raises(ValueError, match="one channel at a time"):
        sample_overlay_map([1, 1], range(10), mu=1)
    # the same event twice in a map is allowed: two outputs from one hard-scatter event
    out = overlay_pileup(hard_scatter, pool, overlay_map=pl.DataFrame({"event_id": [100, 100], "pileup_event_ids": [[0], [1]]}))
    assert out["particles"]["particle_id"].list.len().to_list() == [6, 6]


def test_offsets_clear_ids_without_a_particle_row(hard_scatter, pool) -> None:
    # pool hits and cells of particle 9, which has no row in particles (ids 1..3, parent 7)
    p2 = dict(pool)
    p2["tracker_hits"] = pool["tracker_hits"].with_columns(pl.lit([2, 9]).cast(pl.List(pl.UInt64)).alias("particle_id"))
    omap = pl.DataFrame({"event_id": [100], "pileup_event_ids": [[0, 1]]})
    out = overlay_pileup(hard_scatter, p2, overlay_map=omap)
    assert out["overlay_map"]["particle_id_offsets"].to_list() == [[8, 18]]
    particles, hits = out["particles"].row(0, named=True), out["tracker_hits"].row(0, named=True)
    sub_of = dict(zip(particles["particle_id"], particles["subevent"]))
    assert hits["particle_id"] == [2, 3, 10, 17, 20, 27]
    # every hit points to a particle of its own sub-event, or to none
    assert [sub_of.get(i) for i in hits["particle_id"]] == [0, 0, 1, None, 2, None]
    p3 = dict(pool)
    p3["calo_hits"] = pool["calo_hits"].with_columns(
        pl.lit([[2, 30], [3]]).cast(pl.List(pl.List(pl.UInt64))).alias("contrib_particle_ids")
    )
    out = overlay_pileup(hard_scatter, p3, overlay_map=omap)
    assert out["overlay_map"]["particle_id_offsets"].to_list() == [[8, 39]]


def test_other_schemas_raise(hard_scatter, pool) -> None:
    def release2_hits(frames):
        out = dict(frames)
        out["tracker_hits"] = frames["tracker_hits"].with_columns(
            pl.col("particle_id").list.eval(pl.concat_list(pl.element())).alias("particle_ids")
        ).drop("particle_id")
        return out

    with pytest.raises(ValueError, match="particle_ids"):
        overlay_pileup(release2_hits(hard_scatter), release2_hits(pool), mu=1, seed=0)
    with_time = lambda f: {**f, "calo_hits": f["calo_hits"].with_columns(pl.col("x").alias("time"))}  # noqa: E731
    with pytest.raises(ValueError, match="unknown per-cell columns \\['time'\\]"):
        overlay_pileup(with_time(hard_scatter), with_time(pool), mu=1, seed=0)
    # a table that is not overlaid is not checked
    out = overlay_pileup(with_time(hard_scatter), with_time(pool), mu=1, seed=0, tables=["particles"])
    assert set(out) == {"particles", "overlay_map"}


def test_null_and_nan_cell_positions_merge(hard_scatter, pool) -> None:
    omap = pl.DataFrame({"event_id": [100], "pileup_event_ids": [[0]]})
    for value in (None, float("nan")):
        y = pl.lit([value, 5.0]).cast(pl.List(pl.Float32)).alias("y")
        hs = {**hard_scatter, "calo_hits": hard_scatter["calo_hits"].with_columns(y)}
        pu = {**pool, "calo_hits": pool["calo_hits"].with_columns(y)}
        row = overlay_pileup(hs, pu, overlay_map=omap)["calo_hits"].row(0, named=True)
        assert row["x"] == [1.0, 1100.0, 1000.0]
        assert row["total_energy"] == [6.0, 0.5, 0.5]
        assert row["contrib_particle_ids"] == [[2, 3, 10, 11], [3], [11]]
        assert row["contrib_energies"] == [[1.0, 2.0, 1.0, 2.0], [0.5], [0.5]]


def test_overlay_map_checked_against_max_reuse(hard_scatter, pool) -> None:
    omap = pl.DataFrame({"event_id": [100, 101, 102], "pileup_event_ids": [[0, 1], [0], [0]]})
    with pytest.raises(ValueError, match="more than max_reuse=2"):
        overlay_pileup(hard_scatter, pool, overlay_map=omap, max_reuse=2)
    assert overlay_pileup(hard_scatter, pool, overlay_map=omap, max_reuse=3)["particles"].height == 3
    with pytest.raises(ValueError, match="lacks the columns"):
        overlay_pileup(hard_scatter, pool, overlay_map=omap.drop("pileup_event_ids"))


def test_hard_scatter_hits_keep_their_positions(hard_scatter, pool) -> None:
    out = overlay_pileup(hard_scatter, pool, mu=5, seed=2)
    for before, after in zip(hard_scatter["tracker_hits"].iter_rows(named=True), out["tracker_hits"].iter_rows(named=True)):
        n = len(before["x"])
        assert after["x"][:n] == before["x"] and after["particle_id"][:n] == before["particle_id"]


def test_top_level_exports() -> None:
    assert colliderml.overlay_pileup is overlay.overlay_pileup
    assert colliderml.sample_overlay_map is overlay.sample_overlay_map
    assert (overlay.RECOMMENDED_MU, overlay.RECOMMENDED_MAX_REUSE) == (200, 10)


# -- real files (skipped when absent) ------------------------------------------

_SIM = Path(os.environ.get("COLLIDERML_TEST_SIMULATION", "/global/cfs/cdirs/m4958/data/ColliderML/simulation"))


def _real(channel: str, kind: str, obj: str, events: str) -> Path:
    return (
        _SIM / "hard_scatter" / channel / "v1" / "parquet" / kind / obj
        / f"hard_scatter.{channel}.v1.{kind}.{obj}.events{events}.parquet"
    )


_REAL_FILES = [
    _real(ch, kind, obj, ev)
    for ch, ev in (("ttbar", "0-999"), ("pileup_only", "0-9999"))
    for kind, obj in (("truth", "particles"), ("reco", "tracker_hits"), ("reco", "calo_hits"))
]


@pytest.mark.slow
@pytest.mark.skipif(not all(p.exists() for p in _REAL_FILES), reason="Release 1 parquet files not on this machine")
def test_real_files_small_overlay() -> None:
    names = ("particles", "tracker_hits", "calo_hits")
    hs = {n: pl.read_parquet(p, n_rows=2) for n, p in zip(names, _REAL_FILES[:3])}
    pool = {n: pl.read_parquet(p, n_rows=60) for n, p in zip(names, _REAL_FILES[3:])}
    ids = hs["particles"]["event_id"].to_list()
    hs = {n: t.filter(pl.col("event_id").is_in(ids)) for n, t in hs.items()}
    pool_ids = pool["particles"]["event_id"].to_list()
    pool = {n: t.filter(pl.col("event_id").is_in(pool_ids)) for n, t in pool.items()}
    out = overlay_pileup(hs, pool, mu=20, max_reuse=10, seed=0)

    omap = out["overlay_map"]
    for eid, used in zip(omap["event_id"].to_list(), omap["pileup_event_ids"].to_list()):
        p = out["particles"].filter(pl.col("event_id") == eid).explode(pl.exclude("event_id"))
        assert p["particle_id"].is_unique().all()
        assert p["vertex_primary"].n_unique() == len(used) + 1
        h = out["tracker_hits"].filter(pl.col("event_id") == eid).explode(pl.exclude("event_id"))
        assert h["particle_id"].is_in(p["particle_id"].to_list()).all()
        n_hits = sum(
            t.filter(pl.col("event_id").is_in(e))["x"].list.len().sum()
            for t, e in ((hs["tracker_hits"], [eid]), (pool["tracker_hits"], used))
        )
        assert h.height == n_hits
        c = out["calo_hits"].filter(pl.col("event_id") == eid)
        e_in = sum(
            t.filter(pl.col("event_id").is_in(e))["total_energy"].list.sum().sum()
            for t, e in ((hs["calo_hits"], [eid]), (pool["calo_hits"], used))
        )
        assert c["total_energy"].list.sum()[0] == pytest.approx(e_in, rel=1e-4)
        contrib = c.explode(pl.exclude("event_id")).explode("contrib_particle_ids", "contrib_energies", "contrib_times")
        assert contrib["contrib_particle_ids"].is_in(p["particle_id"].to_list()).all()
        assert contrib["contrib_energies"].sum() == pytest.approx(e_in, rel=1e-4)
    ev = Event(out, ids[0])
    hit = ev.tracker_hits[-1]
    assert hit.particle().subevent == hit.subevent > 0
