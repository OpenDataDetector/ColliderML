"""Unit tests for colliderml.linked (no network).

Synthetic two-event fixture with the Release 1 schema. Event 7:

* particles 100 (parent -1), 101 and 102 (parent 100), 103 (parent 999, not stored)
* tracker hits at positions 0..4 made by 101, 101, 102, 101, 103
* tracks: track 0 uses hits [3, 0, 1] (majority 101), track 1 uses [2, 4]
  (majority 102), track 2 has no majority particle (2**64 - 1) and hits [4]
* calo cells: cell 0 gets 101 and 102, cell 1 gets 102

Event 8 has one particle and no hits, cells or tracks (empty lists).
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import pytest

from colliderml import linked
from colliderml.linked import Event

NO_PARTICLE = 2**64 - 1


@pytest.fixture
def frames():
    u64 = pl.List(pl.UInt64)
    particles = pl.DataFrame(
        {
            "event_id": [7, 8],
            "particle_id": [[100, 101, 102, 103], [5]],
            "pdg_id": [[6, 211, -211, 22], [13]],
            "px": [[0.0, 1.0, 2.0, 3.0], [4.0]],
            "parent_id": [[-1, 100, 100, 999], [-1]],
        },
        schema_overrides={"event_id": pl.UInt32, "particle_id": u64, "parent_id": pl.List(pl.Int64)},
    )
    tracker_hits = pl.DataFrame(
        {
            "event_id": [7, 8],
            "x": [[0.0, 1.0, 2.0, 3.0, 4.0], []],
            "particle_id": [[101, 101, 102, 101, 103], []],
        },
        schema_overrides={"event_id": pl.UInt32, "x": pl.List(pl.Float32), "particle_id": u64},
    )
    tracks = pl.DataFrame(
        {
            "event_id": [7, 8],
            "track_id": [[0, 1, 2], []],
            "majority_particle_id": [[101, 102, NO_PARTICLE], []],
            "qop": [[0.1, -0.2, 0.3], []],
            "hit_ids": [[[3, 0, 1], [2, 4], [4]], []],
        },
        schema_overrides={
            "event_id": pl.UInt32,
            "track_id": pl.List(pl.UInt16),
            "majority_particle_id": u64,
            "qop": pl.List(pl.Float32),
            "hit_ids": pl.List(pl.List(pl.UInt32)),
        },
    )
    calo_hits = pl.DataFrame(
        {
            "event_id": [7, 8],
            "detector": [[1, 2], []],
            "total_energy": [[3.0, 5.0], []],
            "contrib_particle_ids": [[[101, 102], [102]], []],
            "contrib_energies": [[[1.0, 2.0], [5.0]], []],
            "contrib_times": [[[0.1, 0.2], [0.3]], []],
        },
        schema_overrides={
            "event_id": pl.UInt32,
            "detector": pl.List(pl.UInt8),
            "total_energy": pl.List(pl.Float32),
            "contrib_particle_ids": pl.List(u64),
            "contrib_energies": pl.List(pl.List(pl.Float32)),
            "contrib_times": pl.List(pl.List(pl.Float32)),
        },
    )
    return {"particles": particles, "tracker_hits": tracker_hits, "tracks": tracks, "calo_hits": calo_hits}


# -- object API ----------------------------------------------------------------


def test_event_counts_and_attributes(frames) -> None:
    ev = Event(frames, 7)
    assert [len(ev.particles), len(ev.tracker_hits), len(ev.tracks), len(ev.calo_cells)] == [4, 5, 3, 2]
    p = ev.particles[1]
    assert (p.particle_id, p.pdg_id, p.px) == (101, 211, 1.0)
    assert p.to_dict()["particle_index"] == 1
    with pytest.raises(AttributeError):
        p.no_such_column


def test_particle_links(frames) -> None:
    ev = Event(frames, 7)
    p101 = ev.particle(101)
    assert [h.index for h in p101.hits()] == [0, 1, 3]
    assert [t.track_id for t in p101.tracks()] == [0]
    assert [(c.cell.index, c.energy) for c in p101.calo_contributions()] == [(0, 1.0)]
    assert p101.parent() == ev.particle(100)
    assert {c.particle_id for c in ev.particle(100).children()} == {101, 102}
    assert ev.particle(100).parent() is None  # parent_id = -1
    assert ev.particle(103).parent() is None  # parent 999 not stored
    assert ev.particle(12345) is None


def test_track_and_hit_links(frames) -> None:
    ev = Event(frames, 7)
    t0 = ev.tracks[0]
    assert [h.index for h in t0.hits()] == [3, 0, 1]  # order of hit_ids
    assert {h.particle_id for h in t0.hits()} == {101}
    assert t0.particle().particle_id == 101
    assert ev.tracks[2].particle() is None  # no majority particle
    assert [t.index for t in ev.tracker_hits[4].tracks()] == [1, 2]
    assert ev.tracker_hits[2].particle().pdg_id == -211


def test_calo_cell_contributions(frames) -> None:
    ev = Event(frames, 7)
    contribs = ev.calo_cells[0].contributions()
    assert [(c.particle_id, c.energy) for c in contribs] == [(101, 1.0), (102, 2.0)]
    assert contribs[1].particle() == ev.particle(102)
    assert sum(c.energy for c in ev.particle(102).calo_contributions()) == pytest.approx(7.0)


def test_empty_event_and_missing_table(frames) -> None:
    ev = Event(frames, 8)
    assert len(ev.particles) == 1 and ev.tracker_hits == [] and ev.tracks == []
    assert ev.particles[0].hits() == []
    partial = Event({"particles": frames["particles"]}, 7)
    with pytest.raises(KeyError, match="tracker_hits"):
        partial.particles[0].hits()
    with pytest.raises(KeyError, match="event_id 999 is not in any"):
        Event(frames, 999)


def test_events_iterator_and_lazy_input(frames) -> None:
    assert [e.event_id for e in linked.events(frames)] == [7, 8]
    lazy = {k: v.lazy() for k, v in frames.items()}
    ev = next(linked.events(lazy, event_ids=[7]))
    assert ev.tracks[1].particle().particle_id == 102


def test_top_level_exports() -> None:
    import colliderml

    assert colliderml.Event is Event
    assert colliderml.linked.track_hits is linked.track_hits


# -- join helpers --------------------------------------------------------------


def test_flatten(frames) -> None:
    flat = linked.flatten(frames["tracker_hits"], "hit_index")
    assert isinstance(flat, pl.DataFrame)
    assert flat.height == 5  # empty event 8 gives no rows (no null row)
    assert flat["hit_index"].to_list() == [0, 1, 2, 3, 4]
    assert isinstance(linked.flatten(frames["tracker_hits"].lazy()), pl.LazyFrame)


def test_track_hits(frames) -> None:
    th = linked.track_hits(frames["tracks"], frames["tracker_hits"])
    assert th.height == 6
    t0 = th.filter(pl.col("track_index") == 0)
    assert t0["hit_index"].to_list() == [3, 0, 1]
    assert t0["x"].to_list() == [3.0, 0.0, 1.0]
    purity = (
        th.group_by("track_index")
        .agg((pl.col("particle_id") == pl.col("majority_particle_id")).mean().alias("purity"))
        .sort("track_index")
    )
    assert purity["purity"].to_list() == [1.0, 0.5, 0.0]


def test_calo_contributions(frames) -> None:
    c = linked.calo_contributions(frames["calo_hits"])
    assert c.columns[:6] == ["event_id", "cell_index", "contrib_index", "particle_id", "energy", "time"]
    assert c.select("cell_index", "contrib_index", "particle_id").rows() == [(0, 0, 101), (0, 1, 102), (1, 0, 102)]
    assert "total_energy" in c.columns


def test_join_particles(frames) -> None:
    hits = linked.join_particles(linked.flatten(frames["tracker_hits"]), frames["particles"], columns=["pdg_id"])
    assert hits["particle_pdg_id"].to_list() == [211, 211, -211, 211, 22]
    tracks = linked.join_particles(
        linked.flatten(frames["tracks"]), frames["particles"], on="majority_particle_id", columns=["px"]
    )
    assert tracks["particle_px"].to_list() == [1.0, 2.0, None]
    energy = (
        linked.join_particles(linked.calo_contributions(frames["calo_hits"]), frames["particles"], columns=["pdg_id"])
        .group_by("particle_pdg_id")
        .agg(pl.col("energy").sum())
        .sort("particle_pdg_id")
    )
    assert energy.rows() == [(-211, 7.0), (211, 1.0)]


def test_join_particles_twice_raises(frames) -> None:
    hits = linked.join_particles(linked.flatten(frames["tracker_hits"]), frames["particles"], columns=["pdg_id"])
    with pytest.raises(ValueError, match="already has the columns"):
        linked.join_particles(hits, frames["particles"], columns=["pdg_id"])
    again = linked.join_particles(hits, frames["particles"], columns=["pdg_id"], prefix="p2_")
    assert again["p2_pdg_id"].to_list() == again["particle_pdg_id"].to_list()


def test_join_parents(frames) -> None:
    p = linked.join_parents(frames["particles"], columns=["pdg_id"]).filter(pl.col("event_id") == 7)
    assert p["parent_pdg_id"].to_list() == [None, 6, 6, None]


def test_join_lazy_stays_lazy(frames) -> None:
    out = linked.track_hits(frames["tracks"].lazy(), frames["tracker_hits"])
    assert isinstance(out, pl.LazyFrame)
    assert out.collect().height == 6


# -- optional: one real Release 1 shard -------------------------------------------

_REAL = Path(
    os.environ.get(
        "COLLIDERML_TEST_RELEASE1_DIR",
        "/global/cfs/cdirs/m4958/usr/danieltm/ColliderML/software/colliderml_lib/data/CERN__ColliderML-Release-1",
    )
)


def _real_shard(obj: str) -> Path:
    return _REAL / f"ttbar_pu0_{obj}" / "data" / f"ttbar_pu0_{obj}" / "train-00000-of-01000.parquet"


@pytest.mark.skipif(
    not all(_real_shard(o).exists() for o in ("particles", "tracker_hits", "tracks")),
    reason="Release 1 ttbar_pu0 shard not available locally",
)
def test_real_release1_shard() -> None:
    """``hit_ids`` index tracker hits by position: tracks are almost pure on real data."""
    frames = {
        o: pl.scan_parquet(_real_shard(o)).filter(pl.col("event_id") < 2).collect()
        for o in ("particles", "tracker_hits", "tracks")
    }
    th = linked.track_hits(frames["tracks"], frames["tracker_hits"], columns=["particle_id"])
    assert th["particle_id"].null_count() == 0
    assert (th["particle_id"] == th["majority_particle_id"]).mean() > 0.9

    ev = Event(frames, 0)
    track = ev.tracks[0]
    assert track.particle() is not None
    assert sum(h.particle_id == track.majority_particle_id for h in track.hits()) >= len(track.hits()) / 2
    assert all(h.particle() is not None for h in ev.tracker_hits)
