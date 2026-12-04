#!/usr/bin/env python3
"""Write colliderml/core/schemas.json from the published parquet files.

Reads the footer of every shard of every table (no data pages), checks that all
shards of a table have one schema, and writes the column names and Arrow types.

    python scripts/make_schema_json.py --root /global/cfs/cdirs/m4958/data/ColliderML/simulation

The root is the NERSC copy of the data (``<root>/<sample>/<channel>/<version>/parquet``).
Release 1 is read from ``hard_scatter/ttbar/v1``; its schema is the same in every
channel and pileup of the Hugging Face dataset ``CERN/ColliderML-Release-1``
(checked on the first shard of all 48 configs, 2026-12-04).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parents[1] / "colliderml" / "core" / "schemas.json"

DATASETS = {
    "release-1": {
        "description": "Release 1 (Hugging Face CERN/ColliderML-Release-1), all channels and pileups",
        "source": "hard_scatter/ttbar/v1",
        "tables": {
            "particles": "truth/particles",
            "tracker_hits": "reco/tracker_hits",
            "calo_hits": "reco/calo_hits",
            "tracks": "reco/tracks",
        },
    },
    "v22-pu0": {
        "description": "Release 2 particle-flow pilot v22, ttbar without pileup",
        "source": "hard_scatter/ttbar/v22",
        "tables": {},
    },
    "v22-pu200": {
        "description": "Release 2 particle-flow pilot v22, ttbar at pileup 200",
        "source": "full_pileup/ttbar/v22",
        "tables": {},
    },
}

V22_TABLES = {
    "particles": "truth/particles",
    "tracker_simhits": "truth/tracker_simhits",
    "tracker_hits": "reco/tracker_hits",
    "tracks": "reco/tracks",
    "truth_tracks": "reco/truth_tracks",
    "calo_cells": "reco/calo_cells",
    "calo_clusters": "reco/calo_clusters",
    "pfos": "reco/pfos",
}


def table_schema(directory: Path) -> tuple[dict[str, str], int]:
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {directory}")
    schemas = {}
    for f in files:
        s = pq.read_schema(f)
        schemas.setdefault(tuple((c.name, str(c.type)) for c in s), []).append(f.name)
    if len(schemas) != 1:
        raise SystemExit(f"{directory}: {len(schemas)} different schemas across {len(files)} files")
    (cols,) = schemas
    return dict(cols), len(files)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/global/cfs/cdirs/m4958/data/ColliderML/simulation"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    out = {
        "generated_by": "scripts/make_schema_json.py",
        "note": "Column names and Arrow types read from the parquet footers; do not edit by hand.",
        "datasets": {},
    }
    for name, spec in DATASETS.items():
        tables = spec["tables"] or V22_TABLES
        entry = {"description": spec["description"], "source": spec["source"], "tables": {}}
        for table, rel in tables.items():
            cols, n = table_schema(args.root / spec["source"] / "parquet" / rel)
            entry["tables"][table] = {"path": rel, "files": n, "columns": cols}
            print(f"{name:10s} {table:16s} {n:5d} files {len(cols):3d} columns")
        out["datasets"][name] = entry
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
