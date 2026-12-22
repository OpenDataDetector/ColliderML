"""Follow the links between ColliderML object tables.

The four Release 1 tables are linked by ids within an event:

==================  ==========================  ==============================================
From                Column                      Points to
==================  ==========================  ==============================================
``tracker_hits``    ``particle_id``             ``particles.particle_id``
``calo_hits``       ``contrib_particle_ids``    ``particles.particle_id`` (one list per cell)
``tracks``          ``majority_particle_id``    ``particles.particle_id``
``tracks``          ``hit_ids``                 0-based position in the event's ``tracker_hits``
``particles``       ``parent_id``               ``particles.particle_id``
==================  ==========================  ==============================================

A link can point to nothing. ``parent_id`` is ``-1`` for a particle without a
parent, and in the released files many primary particles have a ``parent_id``
whose particle is not stored (a generator-level particle). A track without a
majority particle has ``majority_particle_id = 2**64 - 1``. These cases give
``None`` (object API) or nulls (joins), never an error.

Two ways in:

* :class:`Event` - one event as Python objects that follow the links:
  ``track.particle()``, ``particle.hits()``, ``particle.parent()``, ...
  Good for looking at events one at a time.
* Join helpers - :func:`flatten`, :func:`track_hits`,
  :func:`calo_contributions`, :func:`join_particles`, :func:`join_parents`.
  These work on whole datasets and return Polars frames (lazy in, lazy out).

Example::

    import colliderml

    frames = colliderml.load("ttbar_pu0", max_events=10)

    event = colliderml.Event(frames, event_id=0)
    track = event.tracks[0]
    particle = track.particle()
    print(particle.pdg_id, len(particle.hits()), len(track.hits()))

    # Every tracker hit with the columns of the particle that made it.
    hits = colliderml.linked.join_particles(
        colliderml.linked.flatten(frames["tracker_hits"]), frames["particles"]
    )
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import polars as pl

from colliderml.core.tables import PolarsTable

#: Per-event row-index column added by :func:`flatten` for each table.
INDEX_NAMES: Dict[str, str] = {
    "particles": "particle_index",
    "tracker_hits": "hit_index",
    "calo_hits": "cell_index",
    "tracks": "track_index",
}

_CONTRIB_COLS = ("contrib_particle_ids", "contrib_energies", "contrib_times")


# ---------------------------------------------------------------------------
# Join helpers (whole datasets, Polars in, Polars out)
# ---------------------------------------------------------------------------


def _schema(table: PolarsTable) -> pl.Schema:
    return table.collect_schema() if isinstance(table, pl.LazyFrame) else table.schema


def _list_cols(table: PolarsTable) -> List[str]:
    return [c for c, dt in _schema(table).items() if c != "event_id" and isinstance(dt, pl.List)]


def _as_lazy(table: PolarsTable) -> pl.LazyFrame:
    return table if isinstance(table, pl.LazyFrame) else table.lazy()


def _like(result: pl.LazyFrame, *inputs: PolarsTable) -> PolarsTable:
    """Collect ``result`` unless one of the inputs was lazy."""
    if any(isinstance(t, pl.LazyFrame) for t in inputs):
        return result
    return result.collect()


def _left_join(left: pl.LazyFrame, right: pl.LazyFrame, on: List[str]) -> pl.LazyFrame:
    """Left join that keeps the row order of ``left`` on every Polars version."""
    try:
        return left.join(right, on=on, how="left", maintain_order="left")
    except TypeError:  # Polars before 1.21 has no maintain_order and keeps the left order
        return left.join(right, on=on, how="left")


def flatten(table: PolarsTable, index_name: Optional[str] = None) -> PolarsTable:
    """Explode an event table into one row per object, staying in Polars.

    Every list column is exploded in lock-step and a 0-based per-event row
    index is added. For ``tracker_hits`` that index (``hit_index``) is the
    value that ``tracks.hit_ids`` refers to. Events whose lists are empty
    give no rows. For ``calo_hits`` the contribution columns stay as one
    list per cell; use :func:`calo_contributions` to explode them as well.

    Args:
        table: Event table (one row per ``event_id``, list columns).
        index_name: Name of the per-event index column. Defaults to
            ``"object_index"``; :class:`Event` uses :data:`INDEX_NAMES`.

    Returns:
        Flat table with ``event_id``, ``index_name`` and the former list
        columns as scalars. Same frame kind (eager or lazy) as the input.
    """
    name = index_name or "object_index"
    cols = _list_cols(table)
    if not cols:
        raise ValueError("flatten expects at least one list column besides 'event_id'.")
    out = (
        _as_lazy(table)
        .filter(pl.col(cols[0]).list.len() > 0)
        .explode(cols)
        .with_columns(pl.int_range(pl.len(), dtype=pl.UInt32).over("event_id").alias(name))
        .select(["event_id", name] + cols)
    )
    return _like(out, table)


def _flat(table: PolarsTable, index_name: str) -> pl.LazyFrame:
    """``flatten`` for tables that may already be flat (have ``index_name``)."""
    if index_name in _schema(table).names():
        return _as_lazy(table)
    return _as_lazy(flatten(_as_lazy(table), index_name))


def track_hits(
    tracks: PolarsTable,
    tracker_hits: PolarsTable,
    columns: Optional[Sequence[str]] = None,
) -> PolarsTable:
    """One row per (track, hit) with the columns of each hit on the track.

    ``tracks.hit_ids`` holds 0-based positions in the event's
    ``tracker_hits`` lists, so the join key is ``(event_id, hit_index)``.

    Args:
        tracks: ``tracks`` event table (or its :func:`flatten` output with
            ``track_index``).
        tracker_hits: ``tracker_hits`` event table (or flat with ``hit_index``).
        columns: Hit columns to keep. Defaults to all of them.

    Returns:
        Table with ``event_id, track_index, track_id, majority_particle_id,
        hit_index`` and the hit columns. A hit id outside the event's hit
        list gives nulls in the hit columns.
    """
    t = _flat(tracks, "track_index")
    keep = [c for c in ("track_id", "majority_particle_id") if c in t.collect_schema().names()]
    pairs = (
        t.select(["event_id", "track_index"] + keep + ["hit_ids"])
        .explode("hit_ids")
        .filter(pl.col("hit_ids").is_not_null())
        .with_columns(pl.col("hit_ids").cast(pl.UInt32).alias("hit_index"))
        .drop("hit_ids")
    )
    h = _flat(tracker_hits, "hit_index")
    if columns is not None:
        h = h.select(["event_id", "hit_index"] + [c for c in columns if c not in ("event_id", "hit_index")])
    out = _left_join(pairs, h, ["event_id", "hit_index"])
    return _like(out, tracks, tracker_hits)


def calo_contributions(calo_hits: PolarsTable) -> PolarsTable:
    """One row per (calorimeter cell, contributing particle).

    Args:
        calo_hits: ``calo_hits`` event table (or its :func:`flatten` output
            with ``cell_index``).

    Returns:
        Table with ``event_id, cell_index, contrib_index, particle_id,
        energy, time`` plus the cell columns (``detector``, ``x``, ``y``,
        ``z``, ``total_energy`` where present). ``energy`` is the
        contribution of that particle to the cell, in GeV.
    """
    cells = _flat(calo_hits, "cell_index")
    present = [c for c in _CONTRIB_COLS if c in cells.collect_schema().names()]
    out = (
        cells.filter(pl.col(present[0]).list.len() > 0)
        .explode(present)
        .with_columns(
            pl.int_range(pl.len(), dtype=pl.UInt32).over(["event_id", "cell_index"]).alias("contrib_index")
        )
        .rename(
            {
                k: v
                for k, v in {
                    "contrib_particle_ids": "particle_id",
                    "contrib_energies": "energy",
                    "contrib_times": "time",
                }.items()
                if k in present
            }
        )
    )
    names = out.collect_schema().names()
    first = ["event_id", "cell_index", "contrib_index"] + [c for c in ("particle_id", "energy", "time") if c in names]
    out = out.select(first + [c for c in names if c not in first])
    return _like(out, calo_hits)


def join_particles(
    table: PolarsTable,
    particles: PolarsTable,
    *,
    on: str = "particle_id",
    columns: Optional[Sequence[str]] = None,
    prefix: str = "particle_",
) -> PolarsTable:
    """Left-join particle columns onto a flat table through an id column.

    Use ``on="particle_id"`` for flat tracker hits or calorimeter
    contributions, ``on="majority_particle_id"`` for flat tracks.

    Args:
        table: Flat table with ``event_id`` and the ``on`` column.
        particles: ``particles`` event table, or flat.
        on: Column of ``table`` holding a ``particle_id``.
        columns: Particle columns to add. Defaults to all except
            ``event_id``, ``particle_id`` and ``particle_index``.
        prefix: Prefix for the added columns (``"particle_px"``, ...).

    Returns:
        ``table`` with the prefixed particle columns added. Rows whose id
        has no particle in the same event get nulls.

    Raises:
        ValueError: If ``table`` already has one of the columns to add (for
            example on a second call). Pass another ``prefix``.
    """
    p = _flat(particles, "particle_index")
    p_names = p.collect_schema().names()
    if columns is None:
        columns = [c for c in p_names if c not in ("event_id", "particle_id", "particle_index")]
    added = [f"{prefix}{c}" for c in columns]
    clash = [c for c in added if c in _schema(table).names()]
    if clash:
        raise ValueError(
            f"The table already has the columns {clash[:5]} that join_particles would add "
            f"(was it joined before?). Pass another prefix than {prefix!r}, or drop them first."
        )
    pid_dtype = p.collect_schema()["particle_id"]
    right = p.select(
        ["event_id", pl.col("particle_id").alias("__key")]
        + [pl.col(c).alias(f"{prefix}{c}") for c in columns]
    )
    left = _as_lazy(table).with_columns(pl.col(on).cast(pid_dtype, strict=False).alias("__key"))
    out = _left_join(left, right, ["event_id", "__key"]).drop("__key")
    return _like(out, table, particles)


def join_parents(
    particles: PolarsTable,
    *,
    columns: Optional[Sequence[str]] = None,
    prefix: str = "parent_",
) -> PolarsTable:
    """Flat particles with the columns of each particle's parent.

    ``parent_id = -1`` and parents that are not stored in the event give
    nulls.

    Args:
        particles: ``particles`` event table, or flat.
        columns: Parent columns to add. Defaults to all.
        prefix: Prefix for the added columns (``"parent_pdg_id"``, ...).
            The parent's own ``parent_id`` becomes ``parent_parent_id``.

    Returns:
        Flat particles (with ``particle_index``) plus the prefixed parent
        columns.
    """
    flat = _flat(particles, "particle_index")
    out = join_particles(flat, flat, on="parent_id", columns=columns, prefix=prefix)
    return _like(_as_lazy(out), particles)


# ---------------------------------------------------------------------------
# Object API (one event at a time)
# ---------------------------------------------------------------------------


class _Object:
    """A row of one flat table in an :class:`Event`. Columns read as attributes."""

    _table: str = ""

    __slots__ = ("event", "index")

    def __init__(self, event: "Event", index: int) -> None:
        self.event = event
        self.index = index

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self.event._table(self._table).columns:
            raise AttributeError(f"{type(self).__name__} has no column {name!r}")
        return self.event._column(self._table, name)[self.index]

    def to_dict(self) -> Dict[str, Any]:
        """All columns of this object as a dict."""
        return self.event.tables[self._table].row(self.index, named=True)

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and other.event is self.event  # type: ignore[attr-defined]
            and other.index == self.index  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((type(self).__name__, id(self.event), self.index))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(event_id={self.event.event_id}, index={self.index})"


class Particle(_Object):
    """A truth particle. Links: hits, tracks, calorimeter contributions, parent, children."""

    _table = "particles"
    __slots__ = ()

    def hits(self) -> List["TrackerHit"]:
        """Tracker hits created by this particle."""
        return [self.event.tracker_hits[i] for i in self.event._index("hits_by_particle").get(self.particle_id, [])]

    def tracks(self) -> List["Track"]:
        """Tracks whose majority particle is this particle."""
        return [self.event.tracks[i] for i in self.event._index("tracks_by_particle").get(self.particle_id, [])]

    def calo_contributions(self) -> List["CaloContribution"]:
        """Energy deposits of this particle in calorimeter cells."""
        cells = self.event.calo_cells
        return [
            cells[c].contributions()[k]
            for c, k in self.event._index("contribs_by_particle").get(self.particle_id, [])
        ]

    def parent(self) -> Optional["Particle"]:
        """The parent particle, or ``None`` (``parent_id = -1`` or parent not stored)."""
        i = self.event._index("particle_by_id").get(self.parent_id)
        return None if i is None else self.event.particles[i]

    def children(self) -> List["Particle"]:
        """Particles whose ``parent_id`` is this particle."""
        return [self.event.particles[i] for i in self.event._index("children_by_parent").get(self.particle_id, [])]


class TrackerHit(_Object):
    """A digitised tracker hit. ``index`` is the position that ``tracks.hit_ids`` uses."""

    _table = "tracker_hits"
    __slots__ = ()

    def particle(self) -> Optional[Particle]:
        """The particle that created this hit, or ``None`` if it is not stored."""
        return self.event.particle(self.particle_id)

    def tracks(self) -> List["Track"]:
        """Tracks that use this hit."""
        return [self.event.tracks[i] for i in self.event._index("tracks_by_hit").get(self.index, [])]


class Track(_Object):
    """A reconstructed track. Links: its hits and its majority particle."""

    _table = "tracks"
    __slots__ = ()

    def hits(self) -> List[TrackerHit]:
        """Tracker hits on this track, in the order of ``hit_ids``."""
        hits = self.event.tracker_hits
        return [hits[i] for i in self.hit_ids]

    def particle(self) -> Optional[Particle]:
        """The majority particle, or ``None`` if the track has none."""
        return self.event.particle(self.majority_particle_id)


class CaloCell(_Object):
    """A calorimeter cell with energy. Links: its contributions."""

    _table = "calo_hits"
    __slots__ = ()

    def contributions(self) -> List["CaloContribution"]:
        """One entry per particle that deposited energy in this cell."""
        cache = self.event._contrib_cache
        if self.index not in cache:
            n = len(self.contrib_particle_ids)
            cache[self.index] = [CaloContribution(self, k) for k in range(n)]
        return cache[self.index]


class CaloContribution:
    """The deposit of one particle in one calorimeter cell."""

    __slots__ = ("cell", "index")

    def __init__(self, cell: CaloCell, index: int) -> None:
        self.cell = cell
        self.index = index

    @property
    def particle_id(self) -> int:
        return self.cell.contrib_particle_ids[self.index]

    @property
    def energy(self) -> float:
        """Energy of this particle in the cell (GeV)."""
        return self.cell.contrib_energies[self.index]

    @property
    def time(self) -> float:
        return self.cell.contrib_times[self.index]

    def particle(self) -> Optional[Particle]:
        """The contributing particle, or ``None`` if it is not stored."""
        return self.cell.event.particle(self.particle_id)

    def __repr__(self) -> str:
        return f"CaloContribution(cell={self.cell.index}, particle_id={self.particle_id}, energy={self.energy:.4g})"


class Event:
    """One event from the ColliderML tables, with links between objects.

    Args:
        frames: Mapping of table name to Polars frame, as returned by
            :func:`colliderml.load`. Any subset of ``particles``,
            ``tracker_hits``, ``calo_hits``, ``tracks`` works; following a
            link into a missing table raises :class:`KeyError`.
        event_id: The event to take.

    Raises:
        KeyError: If none of the tables has a row for ``event_id``. An event
            that is in at least one table is fine: the tables it is missing
            from (no objects of that kind) give empty lists.

    Attributes:
        event_id: The event id.
        tables: Flat Polars DataFrame per table (one row per object, with
            the per-event index of :data:`INDEX_NAMES`).
    """

    def __init__(self, frames: Mapping[str, PolarsTable], event_id: int) -> None:
        self.event_id = int(event_id)
        self.tables: Dict[str, pl.DataFrame] = {}
        found = False
        for name, frame in frames.items():
            if name not in INDEX_NAMES:
                continue
            one = _as_lazy(frame).filter(pl.col("event_id") == self.event_id).collect()
            found = found or one.height > 0
            self.tables[name] = flatten(one, INDEX_NAMES[name])
        if self.tables and not found:
            raise KeyError(f"event_id {self.event_id} is not in any of the tables {list(self.tables)}.")
        self._columns: Dict[Tuple[str, str], list] = {}
        self._objects: Dict[str, list] = {}
        self._indices: Dict[str, dict] = {}
        self._contrib_cache: Dict[int, List[CaloContribution]] = {}

    # -- object lists --------------------------------------------------------

    def _list(self, table: str, cls: type) -> list:
        if table not in self._objects:
            n = self._table(table).height
            self._objects[table] = [cls(self, i) for i in range(n)]
        return self._objects[table]

    @property
    def particles(self) -> List[Particle]:
        return self._list("particles", Particle)

    @property
    def tracker_hits(self) -> List[TrackerHit]:
        return self._list("tracker_hits", TrackerHit)

    @property
    def calo_cells(self) -> List[CaloCell]:
        return self._list("calo_hits", CaloCell)

    @property
    def tracks(self) -> List[Track]:
        return self._list("tracks", Track)

    def particle(self, particle_id: Optional[int]) -> Optional[Particle]:
        """The particle with this ``particle_id``, or ``None``."""
        i = self._index("particle_by_id").get(particle_id)
        return None if i is None else self.particles[i]

    # -- internals -----------------------------------------------------------

    def _table(self, table: str) -> pl.DataFrame:
        if table not in self.tables:
            raise KeyError(f"Event has no {table!r} table; load it with tables=[..., {table!r}].")
        return self.tables[table]

    def _column(self, table: str, column: str) -> list:
        key = (table, column)
        if key not in self._columns:
            self._columns[key] = self._table(table).get_column(column).to_list()
        return self._columns[key]

    def _index(self, name: str) -> dict:
        if name not in self._indices:
            self._indices[name] = self._build_index(name)
        return self._indices[name]

    def _build_index(self, name: str) -> dict:
        out: dict = {}
        if name == "particle_by_id":
            return {pid: i for i, pid in enumerate(self._column("particles", "particle_id"))}
        if name == "children_by_parent":
            for i, parent in enumerate(self._column("particles", "parent_id")):
                out.setdefault(parent, []).append(i)
        elif name == "hits_by_particle":
            for i, pid in enumerate(self._column("tracker_hits", "particle_id")):
                out.setdefault(pid, []).append(i)
        elif name == "tracks_by_particle":
            for i, pid in enumerate(self._column("tracks", "majority_particle_id")):
                out.setdefault(pid, []).append(i)
        elif name == "tracks_by_hit":
            for i, ids in enumerate(self._column("tracks", "hit_ids")):
                for h in ids:
                    out.setdefault(h, []).append(i)
        elif name == "contribs_by_particle":
            for c, ids in enumerate(self._column("calo_hits", "contrib_particle_ids")):
                for k, pid in enumerate(ids):
                    out.setdefault(pid, []).append((c, k))
        else:  # pragma: no cover - internal misuse
            raise ValueError(name)
        return out

    def __repr__(self) -> str:
        counts = ", ".join(f"{k}={v.height}" for k, v in self.tables.items())
        return f"Event(event_id={self.event_id}, {counts})"


def events(frames: Mapping[str, PolarsTable], event_ids: Optional[Sequence[int]] = None) -> Iterator[Event]:
    """Iterate over events as :class:`Event` objects.

    Args:
        frames: Mapping of table name to Polars frame (from :func:`colliderml.load`).
        event_ids: Events to visit. Defaults to the ``event_id`` values of
            the first table, in order.

    Yields:
        One :class:`Event` per id. Each one filters the frames, so for
        dataset-wide work prefer the join helpers in this module.
    """
    if event_ids is None:
        name = next((n for n in INDEX_NAMES if n in frames), None)
        if name is None:
            raise KeyError(f"events expects one of the tables {list(INDEX_NAMES)}.")
        ids = _as_lazy(frames[name]).select("event_id").collect().get_column("event_id").to_list()
    else:
        ids = list(event_ids)
    for eid in ids:
        yield Event(frames, eid)


__all__ = [
    "INDEX_NAMES",
    "flatten",
    "track_hits",
    "calo_contributions",
    "join_particles",
    "join_parents",
    "Event",
    "events",
    "Particle",
    "TrackerHit",
    "Track",
    "CaloCell",
    "CaloContribution",
]
