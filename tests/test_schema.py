"""colliderml.core.schema reads the checked-in schemas.json."""

import json
from importlib import resources

import polars as pl
import pytest

from colliderml import DEFAULT_OBJECT_TABLES
from colliderml.core import schema


def test_json_is_packaged_and_complete():
    raw = json.loads(resources.files("colliderml.core").joinpath("schemas.json").read_text())
    assert raw["generated_by"] == "scripts/make_schema_json.py"
    assert schema.datasets() == ["release-1", "v22-pu0", "v22-pu200"]
    for ds in schema.datasets():
        for table in schema.tables(ds):
            cols = schema.column_types(ds, table)
            assert next(iter(cols)) == "event_id"
            assert cols["event_id"] == "uint32"
            # one row per event: every other column is a list
            assert all(t.startswith("list<") for c, t in cols.items() if c != "event_id")


def test_release1_tables():
    assert schema.tables("release-1") == DEFAULT_OBJECT_TABLES
    particles = schema.columns("release-1", "particles")
    assert "num_tracker_hits" not in particles and "num_calo_hits" not in particles
    assert schema.column_types("release-1", "calo_hits")["contrib_energies"] == "list<element: list<element: float>>"
    assert schema.columns("release-1", "tracks") == [
        "event_id", "d0", "z0", "phi", "theta", "qop", "majority_particle_id", "hit_ids", "track_id",
    ]


def test_v22_tables():
    expected = ["particles", "tracker_simhits", "tracker_hits", "tracks", "truth_tracks",
                "calo_cells", "calo_clusters", "pfos"]
    assert schema.tables("v22-pu0") == expected == schema.tables("v22-pu200")
    assert schema.column_types("v22-pu0", "pfos")["cluster_ids"] == "list<element: list<element: uint32>>"
    # PU0 truth/particles is the complete record; PU200 links to the Release 1 files
    assert "daughter_ids" in schema.columns("v22-pu0", "particles")
    assert schema.columns("v22-pu200", "particles") == schema.columns("release-1", "particles")
    for t in expected[1:]:
        assert schema.column_types("v22-pu0", t) == schema.column_types("v22-pu200", t)


def test_missing_columns():
    df = pl.DataFrame({"event_id": [0], "d0": [[0.1]], "z0": [[1.0]]})
    missing = schema.missing_columns(df, "release-1", "tracks")
    assert missing == ["phi", "theta", "qop", "majority_particle_id", "hit_ids", "track_id"]
    assert schema.missing_columns(df.lazy(), "release-1", "tracks") == missing
    assert schema.missing_columns(schema.columns("v22-pu0", "pfos"), "v22-pu0", "pfos") == []
    with pytest.raises(TypeError):
        schema.missing_columns("event_id", "release-1", "tracks")


def test_unknown_names():
    with pytest.raises(KeyError, match="release-1"):
        schema.tables("release-3")
    with pytest.raises(KeyError, match="calo_hits"):
        schema.columns("release-1", "calo_cells")
