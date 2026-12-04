"""Jet-flavour classification benchmark task.

.. note::
    Release 1 (``CERN/ColliderML-Release-1``) has no jet table and no
    jet flavour truth, so this task cannot be scored yet: :meth:`load_truth`
    raises :class:`NotImplementedError` until a release ships jet truth
    (planned for Release 2). The scoring logic itself is complete: it joins
    predictions to truth on ``(event_id, jet_id)`` and is tested with a
    truth table supplied directly to :meth:`score`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pyarrow as pa

from colliderml.tasks import register
from colliderml.tasks._base import BenchmarkTask
from colliderml.tasks.jets.metrics import rejection_at_efficiency, roc_auc

#: Columns that identify one jet. Predictions and truth are joined on these.
JET_KEY = ("event_id", "jet_id")
#: Allowed values of the truth ``flavour`` column.
FLAVOURS = ("b", "c", "light")


@register
class JetClassificationTask(BenchmarkTask):
    """Classify each jet as ``b``, ``c``, or ``light``."""

    name = "jets"
    dataset = "ttbar_pu0"
    eval_event_range: Tuple[int, int] = (90_000, 100_000)
    inputs = ["tracks", "calo_hits"]
    metrics = ["btag_auc", "light_rej_70", "c_rej_70"]
    higher_is_better = {
        "btag_auc": True,
        "light_rej_70": True,
        "c_rej_70": True,
    }
    #: ``False`` while no released dataset has jet flavour truth.
    available = False

    def load_eval_inputs(self) -> Dict[str, pa.Table]:
        return self.load(
            tables=["tracks", "calo_hits"],
            event_range=self.eval_event_range,
        )

    def load_truth(self) -> pa.Table:
        """Return the jet truth table: ``event_id, jet_id, flavour``.

        Raises:
            NotImplementedError: Always for now. Release 1 has no jet table
                and no jet flavour labels, and this task does not make
                labels up.
        """
        raise NotImplementedError(
            "The 'jets' task needs jet flavour truth, which Release 1 "
            "(CERN/ColliderML-Release-1) does not have. It will be scorable "
            "once a release ships a jet truth table (planned for Release 2)."
        )

    def validate_predictions(self, preds: pa.Table) -> None:
        required = {*JET_KEY, "prob_b", "prob_c", "prob_light"}
        have = set(preds.column_names)
        if not required.issubset(have):
            raise ValueError(
                f"Jet predictions must have columns {sorted(required)}; "
                f"got {sorted(have)}"
            )
        prob_b = np.asarray(preds.column("prob_b").to_pylist(), dtype=float)
        prob_c = np.asarray(preds.column("prob_c").to_pylist(), dtype=float)
        prob_light = np.asarray(preds.column("prob_light").to_pylist(), dtype=float)
        sums = prob_b + prob_c + prob_light
        if not np.allclose(sums, 1.0, atol=0.02):
            raise ValueError(
                "prob_b + prob_c + prob_light must sum to 1 (±0.02) per row."
            )
        keys = list(zip(*(preds.column(k).to_pylist() for k in JET_KEY)))
        if len(set(keys)) != len(keys):
            raise ValueError("Jet predictions have duplicate (event_id, jet_id) rows.")

    def score(self, preds: pa.Table, truth: Optional[pa.Table] = None) -> Dict[str, float]:
        """Score ``preds`` against jet truth joined on ``(event_id, jet_id)``.

        Args:
            preds: Validated predictions.
            truth: Table with ``event_id, jet_id, flavour``. Defaults to
                :meth:`load_truth`.

        Raises:
            ValueError: If a prediction has no matching truth jet.
        """
        if truth is None:
            truth = self.load_truth()
        truth_flavour = {
            (int(e), int(j)): str(f)
            for e, j, f in zip(
                truth.column("event_id").to_pylist(),
                truth.column("jet_id").to_pylist(),
                truth.column("flavour").to_pylist(),
            )
        }
        bad = set(truth_flavour.values()) - set(FLAVOURS)
        if bad:
            raise ValueError(f"Unknown truth flavours {sorted(bad)}; expected {FLAVOURS}.")

        cols = preds.to_pydict()
        keys = [(int(e), int(j)) for e, j in zip(cols["event_id"], cols["jet_id"])]
        missing = [k for k in keys if k not in truth_flavour]
        if missing:
            raise ValueError(
                f"{len(missing)} predicted jets have no truth jet, e.g. "
                f"(event_id, jet_id) = {missing[0]}."
            )
        flavour = np.asarray([truth_flavour[k] for k in keys])
        is_b = (flavour == "b").astype(int)
        is_c = (flavour == "c").astype(int)
        not_light = is_b + is_c

        prob_b = np.asarray(cols["prob_b"], dtype=float)
        prob_c = np.asarray(cols["prob_c"], dtype=float)
        # light rejection: b jets against light jets only; c rejection:
        # b jets against c jets only.
        b_vs_light = (is_b == 1) | (not_light == 0)
        b_vs_c = (is_b == 1) | (is_c == 1)

        return {
            "btag_auc": roc_auc(is_b, prob_b),
            "light_rej_70": rejection_at_efficiency(is_b[b_vs_light], prob_b[b_vs_light], 0.70),
            "c_rej_70": rejection_at_efficiency(is_b[b_vs_c], prob_b[b_vs_c], 0.70),
        }
