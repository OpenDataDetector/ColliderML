"""Pipeline stage: tasks evaluate (local preview scoring).

Contract: registry + schema validation + metric dict, and scores that come
from the task's own truth. Jets joins predictions to truth on
(event_id, jet_id); Release 1 has no jet truth, so these tests supply a truth
table and check that scoring without one raises. Anomaly labels come from the
source channel of each task-level event_id, never from the submission.

These tests need no network or backend, and the gating tests.yml runs this
file explicitly (it excludes the ``pipeline`` marker otherwise).
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import colliderml

pytestmark = pytest.mark.pipeline


EXPECTED_TASKS = {"tracking", "jets", "anomaly", "tracking_latency", "tracking_small", "data_loading"}


def test_registry_lists_all_tasks():
    assert set(colliderml.tasks.list_tasks()) == EXPECTED_TASKS


def test_evaluate_rejects_bad_schema():
    bad = pa.table({"event_id": [1, 2], "jet_id": [0, 1]})  # missing prob_* columns
    with pytest.raises(ValueError):
        colliderml.tasks.evaluate("jets", bad)


@pytest.fixture
def jets_truth(monkeypatch):
    """Jet truth for event_ids 0..19, jet_id = event_id, set as the task's truth."""
    from colliderml.tasks.jets.task import JetClassificationTask

    flavours = ["b", "c", "light", "light", "b"] * 4
    truth = pa.table({"event_id": list(range(20)), "jet_id": list(range(20)),
                      "flavour": flavours})
    monkeypatch.setattr(JetClassificationTask, "load_truth", lambda self: truth)
    return truth


def test_evaluate_returns_metric_dict(jets_truth):
    preds = _jets_table(event_ids=list(range(20)))
    scores = colliderml.tasks.evaluate("jets", preds)
    assert set(scores) == {"btag_auc", "light_rej_70", "c_rej_70"}
    assert all(isinstance(v, float) for v in scores.values())


def test_jets_score_is_by_identity_not_row_order(jets_truth):
    """Scoring joins predictions to truth by (event_id, jet_id), so shuffling
    the prediction rows must not change the score.
    """
    preds = _jets_table(event_ids=list(range(20)))
    shuffled = preds.take(list(range(19, -1, -1)))  # reverse row order
    a = colliderml.tasks.evaluate("jets", preds)["btag_auc"]
    b = colliderml.tasks.evaluate("jets", shuffled)["btag_auc"]
    assert a == pytest.approx(b), (
        "jets score changed when prediction rows were reordered — it is paired "
        "to truth positionally (fixed RNG) instead of joined by event_id/jet_id "
        "against canonical truth (colliderml/tasks/jets/task.py)."
    )


def test_jets_score_uses_truth_flavour(jets_truth):
    """A perfect b-tagger built from the truth table scores AUC 1."""
    is_b = [f == "b" for f in jets_truth.column("flavour").to_pylist()]
    prob_b = [0.9 if b else 0.05 for b in is_b]
    preds = pa.table({
        "event_id": list(range(20)), "jet_id": list(range(20)),
        "prob_b": prob_b, "prob_c": [0.05] * 20,
        "prob_light": [1.0 - p - 0.05 for p in prob_b],
    })
    assert colliderml.tasks.evaluate("jets", preds)["btag_auc"] == pytest.approx(1.0)


def test_jets_rejects_predictions_without_truth_jet(jets_truth):
    preds = _jets_table(event_ids=list(range(100, 120)))
    with pytest.raises(ValueError, match="no truth jet"):
        colliderml.tasks.evaluate("jets", preds)


def test_jets_unavailable_without_jet_truth():
    """Release 1 has no jet truth: scoring must fail loudly, not make labels up."""
    with pytest.raises(NotImplementedError, match="Release 2"):
        colliderml.tasks.evaluate("jets", _jets_table(event_ids=list(range(20))))


def test_anomaly_score_ignores_self_supplied_labels():
    """AUROC uses the task's truth (which events are really BSM), not the
    submitter's own ``channel`` column, so relabeling channels must not move it.
    """
    scores = [0.9 - 0.04 * i for i in range(20)]
    eids = list(range(20))
    bsm, sm = "zprime_pu0", "ttbar_pu0"
    # t1: high scores labeled BSM (cheats to AUROC~1); t2: labels reversed (~0)
    t1 = pa.table({"event_id": eids, "anomaly_score": scores,
                   "channel": [bsm] * 10 + [sm] * 10})
    t2 = pa.table({"event_id": eids, "anomaly_score": scores,
                   "channel": [sm] * 10 + [bsm] * 10})
    a = colliderml.tasks.evaluate("anomaly", t1)["auroc"]
    b = colliderml.tasks.evaluate("anomaly", t2)["auroc"]
    assert a == pytest.approx(b), (
        "anomaly AUROC changed when the submitter relabeled the 'channel' column — "
        "truth is taken from user input instead of canonical labels "
        "(colliderml/tasks/anomaly/task.py)."
    )


def test_anomaly_labels_come_from_eval_index():
    """Scores equal to the true label give AUROC 1; reversed give 0."""
    task = colliderml.tasks.get("anomaly")
    index = task.eval_index()
    labels = index.column("is_anomaly").to_pylist()
    eids = index.column("event_id").to_pylist()
    assert set(index.column("channel").to_pylist()) == set(
        task.SM_CHANNELS + task.BSM_CHANNELS
    )
    good = pa.table({"event_id": eids, "anomaly_score": [float(x) for x in labels]})
    bad = pa.table({"event_id": eids, "anomaly_score": [1.0 - x for x in labels]})
    assert colliderml.tasks.evaluate("anomaly", good)["auroc"] == pytest.approx(1.0)
    assert colliderml.tasks.evaluate("anomaly", bad)["auroc"] == pytest.approx(0.0)


def test_anomaly_channels_exist_in_release_1():
    """Every anomaly channel is a Release 1 channel/pileup pair."""
    release_1 = {
        "dihiggs_pu0", "dihiggs_pu200", "ggf_pu0", "ggf_pu200", "hidden_valley_pu0",
        "higgs_portal_pu0", "pileup_only_pu0", "ttbar_pu0", "ttbar_pu200",
        "zee_pu200", "zmumu_pu200", "zprime_pu0",
    }
    task = colliderml.tasks.get("anomaly")
    assert set(task.SM_CHANNELS + task.BSM_CHANNELS) <= release_1


def test_anomaly_rejects_unknown_or_duplicate_event_ids():
    task = colliderml.tasks.get("anomaly")
    hi = task.eval_event_range[1]
    with pytest.raises(ValueError, match="not in the eval set"):
        colliderml.tasks.evaluate("anomaly", pa.table({"event_id": [hi], "anomaly_score": [0.5]}))
    with pytest.raises(ValueError, match="duplicate"):
        colliderml.tasks.evaluate("anomaly", pa.table({"event_id": [1, 1], "anomaly_score": [0.5, 0.6]}))


def test_anomaly_eval_inputs_use_task_event_ids(monkeypatch):
    """load_eval_inputs maps each channel's source event ids to task-level ids."""
    from colliderml.tasks.anomaly.task import AnomalyDetectionTask

    task = AnomalyDetectionTask()
    monkeypatch.setattr(AnomalyDetectionTask, "EVENTS_PER_CHANNEL", 3)

    def fake_load(self, *, dataset=None, tables, max_events=None, event_range=None):
        assert event_range == (0, 3)
        return {"tracks": pa.table({"event_id": [0, 1, 2], "src": [dataset] * 3})}

    monkeypatch.setattr(AnomalyDetectionTask, "load", fake_load)
    tracks = task.load_eval_inputs()["tracks"].to_pydict()
    index = task.eval_index().to_pydict()
    assert tracks["event_id"] == list(range(18))
    assert tracks["src"] == index["channel"]


def _jets_table(event_ids):
    n = len(event_ids)
    prob_b = [0.05 + 0.9 * (i / max(n - 1, 1)) for i in range(n)]
    prob_c = [(1.0 - p) * 0.4 for p in prob_b]
    prob_light = [1.0 - b - c for b, c in zip(prob_b, prob_c)]
    return pa.table({
        "event_id": list(event_ids),
        "jet_id": list(range(n)),
        "prob_b": prob_b,
        "prob_c": prob_c,
        "prob_light": prob_light,
    })
