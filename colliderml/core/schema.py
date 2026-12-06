"""Column lists of the published ColliderML tables.

The columns and Arrow types come from ``schemas.json`` next to this module,
written by ``scripts/make_schema_json.py`` from the parquet footers of the
published files. Datasets:

* ``release-1``: Release 1 (``CERN/ColliderML-Release-1``), tables
  ``particles``, ``tracker_hits``, ``calo_hits``, ``tracks``.
* ``v22-pu0``, ``v22-pu200``: the Release 2 particle-flow pilot v22 (ttbar),
  tables ``particles``, ``tracker_simhits``, ``tracker_hits``, ``tracks``,
  ``truth_tracks``, ``calo_cells``, ``calo_clusters``, ``pfos``.

The parquet files carry no schema version, so :func:`missing_columns` is the
check: it lists the columns a frame lacks against a dataset's table.

    >>> from colliderml.core import schema
    >>> schema.columns("release-1", "tracks")[:3]
    ['event_id', 'd0', 'z0']
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any, Dict, Iterable, List


@lru_cache(maxsize=1)
def _load() -> Dict[str, Any]:
    text = resources.files("colliderml.core").joinpath("schemas.json").read_text()
    return json.loads(text)["datasets"]


def datasets() -> List[str]:
    """Names of the datasets with a stored schema."""
    return list(_load())


def tables(dataset: str) -> List[str]:
    """Table names of ``dataset``."""
    return list(_dataset(dataset)["tables"])


def column_types(dataset: str, table: str) -> Dict[str, str]:
    """Column name -> Arrow type string (as ``str(pyarrow.DataType)``), in file order."""
    tabs = _dataset(dataset)["tables"]
    if table not in tabs:
        raise KeyError(f"no table {table!r} in {dataset!r}; tables: {', '.join(tabs)}")
    return dict(tabs[table]["columns"])


def columns(dataset: str, table: str) -> List[str]:
    """Column names of ``table`` in ``dataset``, in file order."""
    return list(column_types(dataset, table))


def missing_columns(frame: Any, dataset: str, table: str) -> List[str]:
    """Columns of ``dataset``/``table`` that ``frame`` does not have.

    ``frame`` is a Polars DataFrame or LazyFrame, a pandas DataFrame, a
    pyarrow Table or Schema, or an iterable of column names.
    """
    if hasattr(frame, "collect_schema"):  # Polars LazyFrame / DataFrame
        have = set(frame.collect_schema().names())
    elif hasattr(frame, "column_names"):  # pyarrow Table
        have = set(frame.column_names)
    elif hasattr(frame, "names"):  # pyarrow Schema
        have = set(frame.names)
    elif hasattr(frame, "columns"):  # pandas / Polars DataFrame
        have = set(frame.columns)
    else:
        have = set(_names(frame))
    return [c for c in columns(dataset, table) if c not in have]


def _names(cols: Iterable[str]) -> List[str]:
    if isinstance(cols, str):
        raise TypeError("pass a list of column names, not one string")
    return list(cols)


def _dataset(dataset: str) -> Dict[str, Any]:
    data = _load()
    if dataset not in data:
        raise KeyError(f"no schema for {dataset!r}; datasets: {', '.join(data)}")
    return data[dataset]
