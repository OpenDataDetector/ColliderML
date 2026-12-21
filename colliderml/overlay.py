"""Overlay pile-up sub-events on hard-scatter events at truth level.

Release 1 has, next to the hard-scatter samples (``ttbar_pu0``, ...), a pool
of single minimum-bias collisions (``pileup_only_pu0``). This module samples
sub-events from that pool and adds them to hard-scatter events, so that
high pile-up events can be built without downloading the full pile-up
samples:

* :func:`sample_overlay_map` draws the overlay map (the recipe): which pool
  events go on which hard-scatter event. No event data is read.
* :func:`overlay_pileup` builds the combined events from an overlay map (or
  draws one first) and returns them as event tables.
* :func:`iter_overlay_pileup` does the same in batches of events, to keep
  memory low.

What "combined" means:

* ``particles`` and ``tracker_hits`` are concatenated, hard scatter first.
* ``calo_hits`` are merged per cell (same ``detector, x, y, z``):
  ``total_energy`` is summed and the contribution lists are concatenated.
* ``tracks`` are not overlaid. A combined event has no reconstructed tracks.

Ids: every sub-event of a combined event gets an offset that is added to its
``particle_id`` (in ``particles``, ``tracker_hits`` and
``calo_hits.contrib_particle_ids``) and to ``parent_id`` (``-1`` stays
``-1``), so ids stay unique within the event and all links of
:mod:`colliderml.linked` keep working. The hard scatter has offset 0: its ids
do not change. As in the released full pile-up files, ``vertex_primary`` is 1
for the hard scatter and 2, 3, ... for the pile-up sub-events. ``particles``
and ``tracker_hits`` also get a ``subevent`` column (0 = hard scatter,
``vertex_primary - 1``).

Example::

    import colliderml
    from colliderml.overlay import overlay_pileup

    hard_scatter = colliderml.load("ttbar_pu0", max_events=10)
    pool = colliderml.load("pileup_only_pu0", max_events=1000)
    events = overlay_pileup(hard_scatter, pool, mu=200, max_reuse=10, seed=1)
    events["overlay_map"]   # pool events used for each event
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import polars as pl

from colliderml.core.tables import PolarsTable
from colliderml.linked import _CONTRIB_COLS, _as_lazy, _list_cols, _schema, flatten

#: Tables that :func:`overlay_pileup` combines. ``tracks`` is left out on purpose.
OVERLAY_TABLES = ("particles", "tracker_hits", "calo_hits")

#: Recommended working point for Release 1: mean pile-up and the largest
#: number of times one pool sub-event is used in a produced dataset.
RECOMMENDED_MU = 200
RECOMMENDED_MAX_REUSE = 10

_SUBEVENT_DTYPE = pl.UInt16

#: Fraction of the bound ``pool size * max_reuse / mu`` that the sampler
#: reaches in practice (measured at mu=200, max_reuse=10; see the docs page).
_PRACTICAL_FRACTION = 0.97

_CELL_KEYS = ("detector", "x", "y", "z")
_CELL_COLUMNS = _CELL_KEYS + ("total_energy",) + _CONTRIB_COLS


# ---------------------------------------------------------------------------
# Sampling: the overlay map
# ---------------------------------------------------------------------------


def _draw(rng: np.random.Generator, usage: np.ndarray, n: int, max_reuse: int, free_fraction: float) -> np.ndarray:
    """``n`` distinct pool positions, each drawn in proportion to its remaining uses.

    A position with ``usage == max_reuse`` is never drawn. Weighting by the
    remaining uses (``max_reuse - usage``) is the same as drawing use slots
    without replacement, so the pool is used up evenly and the sampling
    works up to a few percent below the bound ``pool size * max_reuse``.
    ``free_fraction`` is the fraction of all use slots still free.
    """
    size = usage.shape[0]
    chosen = np.empty(0, dtype=np.int64)
    for _ in range(6):
        need = n - chosen.shape[0]
        if need == 0:
            return chosen
        k = int(1.5 * need / max(free_fraction, 0.02)) + 16
        cand = rng.integers(0, size, size=k)
        cand = cand[rng.random(k) * max_reuse < max_reuse - usage[cand]]
        _, first = np.unique(cand, return_index=True)
        cand = cand[np.sort(first)]
        cand = cand[~np.isin(cand, chosen)]
        chosen = np.concatenate([chosen, cand[:need]])
    need = n - chosen.shape[0]
    if need:
        free = np.setdiff1d(np.flatnonzero(usage < max_reuse), chosen)
        if free.shape[0] < need:
            raise ValueError(
                f"Pile-up pool too small: an event needs {n} different sub-events, but only "
                f"{free.shape[0] + chosen.shape[0]} pool events have been used fewer than "
                f"max_reuse={max_reuse} times. In practice a pool supports about "
                f"{_PRACTICAL_FRACTION:.0%} of pool size * max_reuse / mu events. "
                "Use a larger pool, fewer events or a larger max_reuse."
            )
        weight = (max_reuse - usage[free]).astype(np.float64)
        chosen = np.concatenate([chosen, rng.choice(free, size=need, replace=False, p=weight / weight.sum())])
    return chosen


def sample_overlay_map(
    event_ids: Sequence[int],
    pool_event_ids: Sequence[int],
    mu: float = RECOMMENDED_MU,
    max_reuse: int = RECOMMENDED_MAX_REUSE,
    seed: Optional[int] = None,
) -> pl.DataFrame:
    """Draw which pool sub-events are overlaid on which hard-scatter event.

    For each hard-scatter event the number of pile-up sub-events is drawn
    from a Poisson distribution with mean ``mu``. The sub-events of one event
    are all different, and no pool sub-event is used more than ``max_reuse``
    times over the whole call. Sub-events are drawn in proportion to their
    remaining uses, so the pool is used up evenly. The bound is
    ``len(event_ids) <= pool size * max_reuse / mu``; because the event
    sizes fluctuate and the sub-events of one event must differ, about 97%
    of the bound is reached in practice (see the docs page for the measured
    numbers). The pool also needs at least as many events as the largest
    draw.

    The cap holds within one call. To produce a dataset in several calls
    from the same pool, draw one map here and pass slices of it as
    ``overlay_map``, or give each call its own part of the pool.

    Args:
        event_ids: ``event_id`` of the hard-scatter events (unique).
        pool_event_ids: ``event_id`` of the pool sub-events (unique).
        mu: Mean number of pile-up sub-events per event.
        max_reuse: Largest number of times one pool sub-event is used.
        seed: Seed of the random generator. The same seed and inputs give
            the same map.

    Returns:
        DataFrame with one row per hard-scatter event: ``event_id``,
        ``n_pileup`` and ``pileup_event_ids`` (pool ``event_id`` values, in
        sub-event order: the first one becomes sub-event 1).

    Raises:
        ValueError: If the pool is too small for the request, or if
            ``event_ids`` or ``pool_event_ids`` has duplicates.
    """
    if mu < 0:
        raise ValueError("mu must not be negative.")
    if max_reuse < 1:
        raise ValueError("max_reuse must be at least 1.")
    events = np.asarray(list(event_ids), dtype=np.int64)
    pool = np.asarray(list(pool_event_ids), dtype=np.int64)
    if np.unique(pool).shape[0] != pool.shape[0]:
        raise ValueError("pool_event_ids must be unique.")
    if np.unique(events).shape[0] != events.shape[0]:
        raise ValueError(_DUPLICATE_HS)
    rng = np.random.default_rng(seed)
    counts = rng.poisson(mu, size=events.shape[0]).astype(np.int64)
    total = int(counts.sum())
    largest = int(counts.max()) if counts.size else 0
    if total > pool.shape[0] * max_reuse or largest > pool.shape[0]:
        need = max(largest, -(-total // max_reuse))
        raise ValueError(
            f"Pile-up pool too small: {events.shape[0]} events at mu={mu:g} need {total} "
            f"sub-events, with up to {largest} different ones in one event. With max_reuse="
            f"{max_reuse} that takes at least {need} pool events (n_events * mu / max_reuse); "
            f"the pool has {pool.shape[0]}. In practice a pool supports about "
            f"{_PRACTICAL_FRACTION:.0%} of pool size * max_reuse / mu events."
        )
    usage = np.zeros(pool.shape[0], dtype=np.int32)
    slots = max(pool.shape[0] * max_reuse, 1)
    used = 0
    picks: List[np.ndarray] = []
    for n in counts:
        chosen = _draw(rng, usage, int(n), max_reuse, 1.0 - used / slots)
        usage[chosen] += 1
        used += int(n)
        picks.append(pool[chosen])
    return pl.DataFrame(
        {
            "event_id": pl.Series(events, dtype=pl.Int64),
            "n_pileup": pl.Series(counts, dtype=pl.UInt32),
            "pileup_event_ids": pl.Series([p.tolist() for p in picks], dtype=pl.List(pl.Int64)),
        }
    )


# ---------------------------------------------------------------------------
# Building the combined events
# ---------------------------------------------------------------------------


def _event_ids(table: PolarsTable) -> List[int]:
    return _as_lazy(table).select("event_id").collect().get_column("event_id").to_list()


_DUPLICATE_HS = (
    "The hard-scatter events have duplicate event_id values (for example two channels "
    "concatenated). Overlay one channel at a time, or make the event ids unique first."
)


def _take(table: PolarsTable, ids: Sequence[int], unique: Optional[str] = None) -> pl.DataFrame:
    """The rows of an event table for the given event ids, in memory.

    With ``unique`` (an error message), more than one row for an event id
    raises :class:`ValueError`.
    """
    dtype = _schema(table)["event_id"]
    wanted = pl.Series("event_id", list(ids), dtype=dtype).unique()
    out = _as_lazy(table).join(wanted.to_frame().lazy(), on="event_id", how="semi").collect()
    if unique is not None and out.get_column("event_id").n_unique() != out.height:
        raise ValueError(unique)
    return out


def _check_schema(name: str, table: PolarsTable, label: str) -> None:
    """Raise if a table does not have the Release 1 columns that the overlay relies on."""
    schema = _schema(table)
    lists = [c for c, dt in schema.items() if c != "event_id" and isinstance(dt, pl.List)]
    if name in ("particles", "tracker_hits"):
        if "particle_id" not in lists:
            hint = (
                " It has 'particle_ids' (several particles per hit, as in Release 2), which the overlay does not shift."
                if "particle_ids" in lists
                else ""
            )
            raise ValueError(
                f"{label}[{name!r}] has no 'particle_id' list column; the overlay supports the Release 1 schema.{hint}"
            )
        nested = [c for c in lists if isinstance(schema[c].inner, pl.List)]
        if nested:
            raise ValueError(
                f"{label}[{name!r}] has list-per-object columns {nested}; the overlay supports the Release 1 "
                "schema, where every column has one value per object."
            )
    elif name == "calo_hits":
        missing = [c for c in _CELL_KEYS + ("contrib_particle_ids",) if c not in lists]
        unknown = [c for c in lists if c not in _CELL_COLUMNS]
        if missing or unknown:
            raise ValueError(
                f"{label}['calo_hits'] does not have the Release 1 columns: missing {missing}, unknown per-cell "
                f"columns {unknown}. Cells are merged on {list(_CELL_KEYS)}; the overlay does not know how to "
                "combine other per-cell columns. Drop them first."
            )


def _id_span(table: pl.DataFrame) -> pl.DataFrame:
    """Per event: 1 + the largest particle id that the table uses.

    Looks at ``particle_id``, ``parent_id`` and ``contrib_particle_ids``, so
    an id that hits or cells refer to without a row in ``particles`` is
    covered too.
    """
    exprs = [pl.col(c).list.max().cast(pl.Int64) for c in ("particle_id", "parent_id") if c in table.columns]
    if "contrib_particle_ids" in table.columns:
        exprs.append(
            pl.col("contrib_particle_ids").list.eval(pl.element().list.max()).list.max().cast(pl.Int64)
        )
    if not exprs:
        return pl.DataFrame(schema={"event_id": pl.Int64, "_span": pl.Int64})
    span = pl.max_horizontal(exprs + [pl.lit(-1, dtype=pl.Int64)]).fill_null(-1) + 1
    return table.select(pl.col("event_id").cast(pl.Int64), span.cast(pl.Int64).alias("_span"))


def _spans(tables: Sequence[pl.DataFrame], ids: Sequence[int]) -> pl.DataFrame:
    """Per event id: the largest ``_id_span`` over the tables (0 if the event is in none)."""
    base = pl.DataFrame({"event_id": pl.Series(list(ids), dtype=pl.Int64).unique()})
    parts = [base.with_columns(pl.lit(0, dtype=pl.Int64).alias("_span"))] + [_id_span(t) for t in tables]
    return pl.concat(parts).group_by("event_id").agg(pl.col("_span").max())


def _stack(hs: pl.DataFrame, pool: pl.DataFrame, plan: pl.DataFrame, out_ids: pl.DataFrame) -> pl.DataFrame:
    """Flat rows of the hard scatter (sub-event 0) and of its pile-up sub-events.

    Adds ``_out`` (position of the output event), ``subevent``, ``_offset``
    and ``_row`` (row within the source event). ``plan`` has one row per
    (output event, pile-up sub-event): ``_out, event_id, subevent, _pool_id,
    _offset``.
    """
    cols = [c for c in _list_cols(hs) if c in pool.columns]
    missing = [c for c in _list_cols(hs) if c not in pool.columns]
    if missing:
        raise ValueError(f"The pile-up pool table lacks the columns {missing} of the hard-scatter table.")
    schema = {c: hs.schema[c].inner for c in cols}
    eid = hs.schema["event_id"]
    a = (
        flatten(hs.select(["event_id"] + cols), "_row")
        .join(out_ids, on="event_id", how="inner")
        .with_columns(pl.lit(0, dtype=_SUBEVENT_DTYPE).alias("subevent"), pl.lit(0, dtype=pl.Int64).alias("_offset"))
    )
    b = (
        flatten(pool.select(["event_id"] + cols), "_row")
        .rename({"event_id": "_pool_id"})
        .with_columns(pl.col("_pool_id").cast(pl.Int64))
        .join(plan, on="_pool_id", how="inner")
        .drop("_pool_id")
        .with_columns([pl.col(c).cast(schema[c]) for c in cols] + [pl.col("event_id").cast(eid)])
    )
    order = ["_out", "event_id", "subevent", "_offset", "_row"] + cols
    return pl.concat([a.select(order), b.select(order)]).sort(["_out", "subevent", "_row"])


def _shift_ids(flat: pl.DataFrame) -> pl.DataFrame:
    """Add the sub-event offset to ``particle_id`` and ``parent_id``; set ``vertex_primary``."""
    exprs = []
    if "particle_id" in flat.columns:
        dt = flat.schema["particle_id"]
        exprs.append((pl.col("particle_id") + pl.col("_offset").cast(dt)).alias("particle_id"))
    if "parent_id" in flat.columns:
        dt = flat.schema["parent_id"]
        exprs.append(
            pl.when(pl.col("parent_id") >= 0)
            .then(pl.col("parent_id") + pl.col("_offset").cast(dt))
            .otherwise(pl.col("parent_id"))
            .alias("parent_id")
        )
    if "vertex_primary" in flat.columns:
        exprs.append((pl.col("subevent") + 1).cast(flat.schema["vertex_primary"]).alias("vertex_primary"))
    return flat.with_columns(exprs) if exprs else flat


def _to_events(flat: pl.DataFrame, cols: Sequence[str]) -> pl.DataFrame:
    """Back to one row per event with list columns, in output order."""
    return (
        flat.group_by("_out", maintain_order=True)
        .agg([pl.col("event_id").first()] + [pl.col(c) for c in cols])
        .drop("_out")
    )


def _merge_cells(flat: pl.DataFrame, cols: Sequence[str]) -> pl.DataFrame:
    """Merge calorimeter cells that are the same cell in several sub-events.

    Cells are the same if ``detector, x, y, z`` are equal. A null or NaN
    position equals another null or NaN in the same place.
    """
    contrib = [c for c in _CONTRIB_COLS if c in cols]
    summed = [c for c in ("total_energy",) if c in cols]
    keys = ["_out"] + [c for c in cols if c not in contrib and c not in summed]
    # _cell: row number of the first row of the cell, so cells keep first-seen order.
    flat = flat.with_row_index("_cell").with_columns(pl.col("_cell").min().over(keys))
    cells = flat.group_by("_cell", maintain_order=True).agg(
        [pl.col("event_id").first()] + [pl.col(k).first() for k in keys] + [pl.col(c).sum() for c in summed]
    )
    if contrib:
        rows = flat.select(["_cell", "_offset"] + contrib).filter(pl.col(contrib[0]).list.len() > 0).explode(contrib)
        if "contrib_particle_ids" in contrib:
            dt = rows.schema["contrib_particle_ids"]
            rows = rows.with_columns(pl.col("contrib_particle_ids") + pl.col("_offset").cast(dt))
        lists = rows.group_by("_cell", maintain_order=True).agg([pl.col(c) for c in contrib])
        cells = cells.join(lists, on="_cell", how="left").sort("_cell")
        empty = [
            pl.col(c).fill_null(pl.Series([[]], dtype=cells.schema[c]).first()) for c in contrib
        ]
        cells = cells.with_columns(empty)
    return _to_events(cells, cols)


def _overlay_batch(
    hard_scatter: Mapping[str, PolarsTable],
    pileup_pool: Mapping[str, PolarsTable],
    batch: pl.DataFrame,
    tables: Sequence[str],
) -> Dict[str, pl.DataFrame]:
    ids = batch.get_column("event_id").to_list()
    out_ids = pl.DataFrame({"event_id": ids}).with_row_index("_out")
    plan = (
        out_ids.with_columns(batch.get_column("pileup_event_ids").alias("_pool_id"))
        .explode("_pool_id")
        .filter(pl.col("_pool_id").is_not_null())
        .with_columns(
            pl.col("_pool_id").cast(pl.Int64),
            pl.int_range(1, pl.len() + 1).over("_out").cast(_SUBEVENT_DTYPE).alias("subevent"),
        )
    )
    pool_ids = plan.get_column("_pool_id").unique().to_list()

    # All tables are read (not only those in ``tables``): the id offsets must also
    # clear ids that hits or cells use without a row in ``particles``.
    present = [t for t in OVERLAY_TABLES if t in hard_scatter and t in pileup_pool]
    hs_tables = {t: _take(hard_scatter[t], ids, unique=_DUPLICATE_HS) for t in present}
    pool_tables = {
        t: _take(pileup_pool[t], pool_ids, unique="The pile-up pool has duplicate event_id values.") for t in present
    }
    hs_particles, pool_particles = hs_tables["particles"], pool_tables["particles"]
    lost = set(ids) - set(hs_particles.get_column("event_id").to_list())
    if lost:
        raise KeyError(f"Hard-scatter events not found in 'particles': {sorted(lost)[:5]}")
    lost = set(pool_ids) - set(pool_particles.get_column("event_id").to_list())
    if lost:
        raise KeyError(f"Pile-up pool events not found in 'particles': {sorted(lost)[:5]}")

    # Offsets: sub-event k starts after the ids of the hard scatter and of sub-events 1..k-1.
    hs_span = _spans(list(hs_tables.values()), ids).rename({"_span": "_hs_span"})
    pool_span = _spans(list(pool_tables.values()), pool_ids).rename({"event_id": "_pool_id"})
    plan = (
        plan.join(pool_span, on="_pool_id", how="left")
        .join(hs_span, on="event_id", how="left")
        .sort(["_out", "subevent"])
        .with_columns(
            (pl.col("_hs_span") + pl.col("_span").cum_sum().over("_out") - pl.col("_span")).alias("_offset")
        )
        .select("_out", "event_id", "subevent", "_pool_id", "_offset")
    )
    eid = hs_particles.schema["event_id"]
    out_ids = out_ids.with_columns(pl.col("event_id").cast(eid))

    out: Dict[str, pl.DataFrame] = {}
    for name in tables:
        hs, pool = hs_tables[name], pool_tables[name]
        cols = _list_cols(hs)
        flat = _stack(hs, pool, plan, out_ids)
        if name == "calo_hits":
            out[name] = _merge_cells(flat, cols)
        else:
            out[name] = _to_events(_shift_ids(flat), cols + ["subevent"])
        del flat, hs, pool

    offsets = plan.group_by("_out", maintain_order=True).agg(pl.col("_offset").alias("particle_id_offsets"))
    out["overlay_map"] = (
        out_ids.join(offsets, on="_out", how="left")
        .sort("_out")
        .with_columns(
            batch.get_column("pileup_event_ids").alias("pileup_event_ids"),
            batch.get_column("pileup_event_ids").list.len().cast(pl.UInt32).alias("n_pileup"),
            pl.col("particle_id_offsets").fill_null(pl.Series([[]], dtype=pl.List(pl.Int64)).first()),
        )
        .select("event_id", "n_pileup", "pileup_event_ids", "particle_id_offsets")
    )
    return out


def iter_overlay_pileup(
    hard_scatter: Mapping[str, PolarsTable],
    pileup_pool: Mapping[str, PolarsTable],
    mu: float = RECOMMENDED_MU,
    max_reuse: int = RECOMMENDED_MAX_REUSE,
    seed: Optional[int] = None,
    *,
    overlay_map: Optional[pl.DataFrame] = None,
    batch_size: int = 1,
    tables: Optional[Sequence[str]] = None,
) -> Iterator[Dict[str, pl.DataFrame]]:
    """Like :func:`overlay_pileup`, but yield the result in batches of events.

    Each item is a dict of tables for ``batch_size`` combined events. The
    overlay map is drawn (and the pool size checked) before the first batch
    is built, so the reuse cap holds over all batches of one iterator.
    Arguments are those of :func:`overlay_pileup`.
    """
    for src, label in ((hard_scatter, "hard_scatter"), (pileup_pool, "pileup_pool")):
        if "particles" not in src:
            raise KeyError(f"{label} needs the 'particles' table: it holds the ids that the overlay keeps unique.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if tables is None:
        tables = [t for t in OVERLAY_TABLES if t in hard_scatter and t in pileup_pool]
    else:
        bad = [t for t in tables if t not in OVERLAY_TABLES or t not in hard_scatter or t not in pileup_pool]
        if bad:
            raise KeyError(f"Tables {bad} cannot be overlaid; choose from {list(OVERLAY_TABLES)} present in both inputs.")
        tables = list(tables)
    for src, label in ((hard_scatter, "hard_scatter"), (pileup_pool, "pileup_pool")):
        for name in ["particles"] + [t for t in tables if t != "particles"]:
            _check_schema(name, src[name], label)
    if max_reuse < 1:
        raise ValueError("max_reuse must be at least 1.")
    if overlay_map is not None:
        lacking = [c for c in ("event_id", "pileup_event_ids") if c not in overlay_map.columns]
        if lacking:
            raise ValueError(f"overlay_map lacks the columns {lacking}.")
        used = overlay_map.get_column("pileup_event_ids").explode().drop_nulls()
        most = int(used.value_counts().get_column("count").max()) if used.len() else 0
        if most > max_reuse:
            raise ValueError(
                f"overlay_map uses a pool sub-event {most} times, more than max_reuse={max_reuse}. "
                "Pass the max_reuse that the map was drawn with, or draw a new map."
            )
    if overlay_map is None:
        overlay_map = sample_overlay_map(
            _event_ids(hard_scatter["particles"]),
            _event_ids(pileup_pool["particles"]),
            mu=mu,
            max_reuse=max_reuse,
            seed=seed,
        )
    for start in range(0, overlay_map.height, batch_size):
        yield _overlay_batch(hard_scatter, pileup_pool, overlay_map.slice(start, batch_size), tables)


def overlay_pileup(
    hard_scatter: Mapping[str, PolarsTable],
    pileup_pool: Mapping[str, PolarsTable],
    mu: float = RECOMMENDED_MU,
    max_reuse: int = RECOMMENDED_MAX_REUSE,
    seed: Optional[int] = None,
    *,
    overlay_map: Optional[pl.DataFrame] = None,
    batch_size: int = 1,
    tables: Optional[Sequence[str]] = None,
) -> Dict[str, pl.DataFrame]:
    """Overlay pile-up sub-events from a pool on hard-scatter events, at truth level.

    For each hard-scatter event, ``N ~ Poisson(mu)`` different sub-events are
    drawn from the pool and added to it. No pool sub-event is used more than
    ``max_reuse`` times over the whole call. The recommended working point
    for Release 1 is ``mu=200, max_reuse=10``.

    The cap holds within one call (or one iterator). Separate calls on the
    same pool do not know about each other: share one overlay map from
    :func:`sample_overlay_map` between them (pass slices of it as
    ``overlay_map``), or give each call its own part of the pool.

    The result has the schema of the input tables:

    * ``particles`` and ``tracker_hits``: concatenated, hard scatter first,
      with a new ``subevent`` column (0 = hard scatter, 1..N = pile-up).
      ``vertex_primary`` is ``subevent + 1``, as in the released full
      pile-up files.
    * ``calo_hits``: cells with the same ``detector, x, y, z`` are merged
      (a null or NaN position equals another null or NaN).
      ``total_energy`` is summed, the contribution lists are concatenated.
    * ``overlay_map``: per event, the pool ``event_id`` of each sub-event
      (``pileup_event_ids``) and the offset added to its particle ids
      (``particle_id_offsets``). Passing this table back as ``overlay_map``
      rebuilds the same events.

    ``particle_id`` stays unique within a combined event: sub-event ``k``
    gets ``particle_id + particle_id_offsets[k-1]`` in ``particles``,
    ``tracker_hits`` and ``calo_hits.contrib_particle_ids``, and the same
    for ``parent_id`` (``-1`` stays ``-1``). Hard-scatter ids do not change.
    The offsets clear every id of the earlier sub-events, including ids that
    hits, cells or ``parent_id`` use without a row in ``particles``.
    :class:`colliderml.Event` and :mod:`colliderml.linked` work on the result.

    Limitations:

    * Truth-level sum, no digitisation. The calorimeter threshold was applied
      to each sub-event before the sum: a cell that is below threshold in
      every sub-event is absent even if the sum would pass, so merged cell
      energies are approximate near the threshold.
    * Tracker hits are not merged. This is exact for Release 1, which
      stores one measurement per simulated hit.
    * No ``tracks``: track reconstruction is not rerun. Hard-scatter hits
      keep their positions in ``tracker_hits``, so the ``hit_ids`` of the
      hard-scatter ``tracks`` table still point to the same hits.
    * No vertex smearing is applied: the Release 1 hard-scatter and
      ``pileup_only`` events each already have a vertex drawn from the beam
      spot (sigma_xy = 12.5 um, sigma_z = 55.5 mm, sigma_t = 185 ps), and
      their hit positions and times follow from it.
    * An event with no objects in a table has no row in that table.

    Args:
        hard_scatter: Tables of the hard-scatter events, as returned by
            :func:`colliderml.load` (``particles`` is required), with the
            Release 1 columns and unique ``event_id``: one channel at a time.
        pileup_pool: Tables of the pool, one row per sub-event, with unique
            ``event_id`` (``particles`` is required). Lazy frames are read
            once per batch.
        mu: Mean number of pile-up sub-events per event.
        max_reuse: Largest number of times one pool sub-event is used.
        seed: Seed of the random generator.
        overlay_map: A map from :func:`sample_overlay_map` or from an earlier
            call (columns ``event_id``, ``pileup_event_ids``). If given,
            ``mu`` and ``seed`` are not used, and the map is checked against
            ``max_reuse``: a map that uses a pool sub-event more often raises
            :class:`ValueError`.
        batch_size: Events built at a time. A PU200 event holds about 200
            sub-events in memory while it is built.
        tables: Tables to combine. Defaults to those of ``particles``,
            ``tracker_hits``, ``calo_hits`` present in both inputs.

    Returns:
        Dict of Polars DataFrames: the combined tables and ``overlay_map``.

    Raises:
        ValueError: If the pool is too small (it supports about 97% of
            ``pool size * max_reuse / mu`` events), if an ``event_id`` occurs
            twice in the hard scatter or the pool, if a table does not have
            the Release 1 columns, or if ``overlay_map`` exceeds ``max_reuse``.
    """
    batches = list(
        iter_overlay_pileup(
            hard_scatter,
            pileup_pool,
            mu=mu,
            max_reuse=max_reuse,
            seed=seed,
            overlay_map=overlay_map,
            batch_size=batch_size,
            tables=tables,
        )
    )
    if not batches:
        raise ValueError("No hard-scatter events to overlay on.")
    return {name: pl.concat([b[name] for b in batches]) for name in batches[0]}


__all__ = [
    "OVERLAY_TABLES",
    "RECOMMENDED_MU",
    "RECOMMENDED_MAX_REUSE",
    "sample_overlay_map",
    "overlay_pileup",
    "iter_overlay_pileup",
]
