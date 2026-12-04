"""Pipeline stage: tasks submit (remote scoring + leaderboard write).

GREEN (mock): submit() posts the parquet + local scores to
``/v1/benchmark/<task>/submit`` with a bearer token, and surfaces backend
errors. Hermetic: a real round-trip against the compose backend.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import colliderml

pytestmark = pytest.mark.pipeline


# The anomaly task is used here because it scores locally without
# downloads; jets cannot be scored until a release has jet flavour truth.
# The `channel` column is ignored by the scorer.
def _anomaly_table(n: int = 12) -> pa.Table:
    return pa.table({
        "event_id": list(range(n)),
        "channel": ["ttbar_pu0"] * n,
        "anomaly_score": [i / n for i in range(n)],
    })


def test_submit_posts_multipart(fake_requests):
    fake_requests.post_response = type(fake_requests.post_response)(
        200, {"submission_id": "s-1", "scores": {"auroc": 0.9}, "credits_earned": 0.0}
    )
    body = colliderml.tasks.submit("anomaly", _anomaly_table(), backend_url="http://test")
    assert body["submission_id"] == "s-1"
    call = fake_requests.post_calls[-1]
    assert call["url"].endswith("/v1/benchmark/anomaly/submit")
    assert "predictions" in (call["files"] or {})
    assert "local_scores" in (call["data"] or {})
    assert "Authorization" in (call["headers"] or {})


def test_submit_raises_on_backend_error(fake_requests):
    fake_requests.post_response = type(fake_requests.post_response)(500, {}, text="boom")
    with pytest.raises(RuntimeError):
        colliderml.tasks.submit("anomaly", _anomaly_table(), backend_url="http://test")


@pytest.mark.hermetic
def test_submit_hermetic_roundtrip(hermetic_backend, hf_token, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", hf_token)
    body = colliderml.tasks.submit("anomaly", _anomaly_table(), backend_url=hermetic_backend)
    assert "submission_id" in body and "scores" in body
