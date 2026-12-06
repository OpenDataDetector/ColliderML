"""Anomaly detection benchmark: SM events versus a mix of BSM signals.

The eval set mixes the first :attr:`AnomalyDetectionTask.EVENTS_PER_CHANNEL`
events of three Standard Model channels (``ttbar``, ``ggf``, ``dihiggs`` at
``pu0``) and three BSM channels (``higgs_portal``, ``hidden_valley``,
``zprime`` at ``pu0``), all from ``CERN/ColliderML-Release-1``. Each event
gets a task-level ``event_id`` from a fixed shuffle, so the id does not give
away the channel. :meth:`AnomalyDetectionTask.eval_index` maps each
task-level ``event_id`` to its source channel and source event id, and the
label of an event (BSM or not) comes from that source channel.

Users submit one anomaly score per task-level ``event_id``; we compute
AUROC and signal efficiency at 1 % false positive rate. A ``channel``
column in the submission is ignored.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa

from colliderml.tasks import register
from colliderml.tasks._base import BenchmarkTask
from colliderml.tasks.jets.metrics import roc_auc


def _signal_eff_at_fpr(
    labels: np.ndarray, scores: np.ndarray, target_fpr: float
) -> float:
    """Signal efficiency at a fixed background false-positive rate."""
    bg_scores = np.sort(scores[labels == 0])[::-1]
    if len(bg_scores) == 0:
        return 0.0
    idx = int(len(bg_scores) * target_fpr)
    idx = min(idx, len(bg_scores) - 1)
    threshold = float(bg_scores[idx])
    sig_scores = scores[labels == 1]
    if len(sig_scores) == 0:
        return 0.0
    return round(float((sig_scores >= threshold).mean()), 6)


@register
class AnomalyDetectionTask(BenchmarkTask):
    """Flag BSM events against a background of SM processes."""

    name = "anomaly"
    # Virtual dataset: this task draws from several underlying datasets
    # instead of a single one.
    dataset = "mixed_sm_bsm"
    #: Source events ``[0, EVENTS_PER_CHANNEL)`` of every channel are eval
    #: events; later events are training data.
    EVENTS_PER_CHANNEL = 1000
    #: Range of task-level ``event_id`` values in the mixed eval set.
    eval_event_range: Tuple[int, int] = (0, 6 * EVENTS_PER_CHANNEL)
    inputs = ["tracks", "calo_hits"]
    metrics = ["auroc", "sig_eff_1fpr"]
    higher_is_better = {"auroc": True, "sig_eff_1fpr": True}

    #: PU0 channels of Release 1 used as background and as signal.
    SM_CHANNELS: List[str] = ["ttbar_pu0", "ggf_pu0", "dihiggs_pu0"]
    BSM_CHANNELS: List[str] = ["higgs_portal_pu0", "hidden_valley_pu0", "zprime_pu0"]
    #: Seed of the fixed shuffle that assigns task-level event ids.
    _SHUFFLE_SEED = 20260101

    def eval_index(self) -> pa.Table:
        """Map task-level ``event_id`` to source channel and source event id.

        Returns:
            Table with columns ``event_id``, ``channel``,
            ``source_event_id`` and ``is_anomaly`` (1 for BSM channels),
            sorted by ``event_id``.
        """
        channels = self.SM_CHANNELS + self.BSM_CHANNELS
        n = self.EVENTS_PER_CHANNEL
        src_channel = np.repeat(np.arange(len(channels)), n)
        src_event = np.tile(np.arange(n), len(channels))
        order = np.random.default_rng(self._SHUFFLE_SEED).permutation(len(src_channel))
        src_channel, src_event = src_channel[order], src_event[order]
        names = [channels[i] for i in src_channel]
        return pa.table({
            "event_id": np.arange(len(names), dtype=np.int64),
            "channel": names,
            "source_event_id": src_event.astype(np.int64),
            "is_anomaly": np.asarray(
                [1 if c in self.BSM_CHANNELS else 0 for c in names], dtype=np.int8
            ),
        })

    def load_eval_inputs(self) -> Dict[str, pa.Table]:
        """Return the eval ``tracks`` of every channel, keyed by task-level ``event_id``.

        Returns ``{"tracks": table}``: the tracks of all channels in one
        table, with the source ``event_id`` replaced by the task-level
        ``event_id`` of :meth:`eval_index` and rows sorted by it. Channels
        that cannot be loaded (for example offline, without a cache) are
        skipped.
        """
        index = self.eval_index().to_pydict()
        to_task_id = {
            (c, s): e
            for e, c, s in zip(index["event_id"], index["channel"], index["source_event_id"])
        }
        parts: List[pa.Table] = []
        for ch in self.SM_CHANNELS + self.BSM_CHANNELS:
            try:
                tracks = self.load(
                    dataset=ch, tables=["tracks"], event_range=(0, self.EVENTS_PER_CHANNEL)
                )["tracks"]
            except Exception:
                continue
            ids = [to_task_id[(ch, int(s))] for s in tracks.column("event_id").to_pylist()]
            col = tracks.schema.get_field_index("event_id")
            parts.append(tracks.set_column(col, "event_id", pa.array(ids, type=pa.int64())))
        if not parts:
            return {}
        merged = pa.concat_tables(parts, promote_options="permissive")
        return {"tracks": merged.sort_by("event_id")}

    def validate_predictions(self, preds: pa.Table) -> None:
        required = {"event_id", "anomaly_score"}
        have = set(preds.column_names)
        if not required.issubset(have):
            raise ValueError(
                f"Anomaly predictions must have columns {sorted(required)}; "
                f"got {sorted(have)}"
            )
        ids = [int(e) for e in preds.column("event_id").to_pylist()]
        if len(set(ids)) != len(ids):
            raise ValueError("Anomaly predictions have duplicate event_id rows.")
        lo, hi = self.eval_event_range
        outside = [e for e in ids if not lo <= e < hi]
        if outside:
            raise ValueError(
                f"{len(outside)} event_id values are not in the eval set "
                f"[{lo}, {hi}), e.g. {outside[0]}."
            )

    def score(self, preds: pa.Table) -> Dict[str, float]:
        """Score by task-level ``event_id``; labels come from :meth:`eval_index`."""
        is_anomaly = np.asarray(self.eval_index().column("is_anomaly").to_pylist(), dtype=int)
        ids = np.asarray(preds.column("event_id").to_pylist(), dtype=np.int64)
        labels = is_anomaly[ids - self.eval_event_range[0]]
        scores = np.asarray(preds.column("anomaly_score").to_pylist(), dtype=float)
        return {
            "auroc": roc_auc(labels, scores),
            "sig_eff_1fpr": _signal_eff_at_fpr(labels, scores, target_fpr=0.01),
        }
