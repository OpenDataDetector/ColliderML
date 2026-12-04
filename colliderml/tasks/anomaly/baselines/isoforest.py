"""IsolationForest baseline for the anomaly detection task.

Trains on per-event kinematic features from SM channel events after the
eval events, then scores the task's mixed eval set of SM and BSM events. Higher scores are more
anomalous (the script flips sklearn's sign convention to match the
task's ``higher_is_better`` contract).

Usage::

    python -m colliderml.tasks.anomaly.baselines.isoforest \\
        --output iso_preds.parquet --max-events 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

FEATURE_COLUMNS = ["total_pt", "n_tracks", "met", "leading_pt"]


def _event_features(tracks_table) -> "pd.DataFrame":  # type: ignore[name-defined]
    import numpy as np
    import pandas as pd

    df = tracks_table.to_pandas() if hasattr(tracks_table, "to_pandas") else tracks_table
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    px = df.get("px", pd.Series(0.0, index=df.index))
    py = df.get("py", pd.Series(0.0, index=df.index))
    df["pt"] = np.sqrt(px.pow(2) + py.pow(2))
    grouped = df.groupby("event_id")
    out = grouped.agg(
        total_pt=("pt", "sum"),
        n_tracks=("pt", "count"),
        met_x=("px" if "px" in df.columns else "pt", "sum"),
        met_y=("py" if "py" in df.columns else "pt", "sum"),
        leading_pt=("pt", "max"),
    ).reset_index()
    out["met"] = np.sqrt(out["met_x"].pow(2) + out["met_y"].pow(2))
    return out[["event_id", *FEATURE_COLUMNS]]


def run_baseline(output: Path, max_events: int = 500) -> int:
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:  # pragma: no cover
        print(
            "scikit-learn is not installed. Run: pip install scikit-learn",
            file=sys.stderr,
        )
        return 1

    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from colliderml.tasks._loading import load_task_data
    from colliderml.tasks.anomaly.task import AnomalyDetectionTask

    task = AnomalyDetectionTask()
    # Training events start after the eval events of each channel.
    train_range = (task.EVENTS_PER_CHANNEL, task.EVENTS_PER_CHANNEL + max_events)

    print("Loading SM channels for training ...")
    train_feats: List[pd.DataFrame] = []
    for channel in task.SM_CHANNELS:
        try:
            data = load_task_data(channel, tables=["tracks"], event_range=train_range)
        except Exception as exc:  # pragma: no cover - per-channel network/cache miss
            print(f"  skipping {channel}: {exc}", file=sys.stderr)
            continue
        feats = _event_features(data["tracks"])
        if not feats.empty:
            train_feats.append(feats)
    if not train_feats:
        print("No SM training data available.", file=sys.stderr)
        return 1

    x_train = pd.concat(train_feats, ignore_index=True)
    print(f"Training IsolationForest on {len(x_train)} SM events ...")
    iso = IsolationForest(contamination="auto", random_state=42)
    iso.fit(x_train[FEATURE_COLUMNS].values)

    print("Scoring the task's mixed eval set ...")
    eval_tracks = task.load_eval_inputs().get("tracks")
    feats = _event_features(eval_tracks) if eval_tracks is not None else pd.DataFrame()
    if feats.empty:
        print("No eval events scored.", file=sys.stderr)
        return 1
    scores = -iso.score_samples(feats[FEATURE_COLUMNS].values)
    table = pa.table(
        {
            "event_id": [int(e) for e in feats["event_id"]],
            "anomaly_score": [float(x) for x in scores],
        }
    )
    pq.write_table(table, output)
    print(f"Wrote {table.num_rows} anomaly predictions to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IsolationForest anomaly baseline")
    parser.add_argument("--output", type=Path, default=Path("iso_preds.parquet"))
    parser.add_argument("--max-events", type=int, default=500)
    args = parser.parse_args(argv)
    return run_baseline(args.output, args.max_events)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
