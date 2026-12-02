# Leaderboard

**Live:** [huggingface.co/spaces/murnanedaniel/colliderml-leaderboard](https://huggingface.co/spaces/murnanedaniel/colliderml-leaderboard)
**Source:** [`spaces/leaderboard/`](https://github.com/OpenDataDetector/ColliderML/tree/main/spaces/leaderboard)

Public scoreboard for the six benchmark tasks in
[`colliderml.tasks`](../library/tasks.md). Browse rankings, submit
predictions, or reproduce existing submissions to earn credits.

## Layout

Each task has one tab containing:

1. A sortable, read-only table of the top 100 submissions: submitter HF
   username, task metrics, credits earned, and whether the entry is a
   shipped baseline.
2. A "Submit predictions" accordion: upload a Parquet file for backend
   scoring against held-out truth. Any metric beating the current best
   earns credits.
3. A "Reproduce a submission" accordion: enter a submission ID and
   upload predictions. Matching every metric within 2% of the original
   earns 20 credits.

## Task discovery

The task list is loaded from
[`colliderml.tasks`](../library/tasks.md) at startup:

```python
import colliderml.tasks as _tasks
TASKS = _tasks.list_tasks()
```

Adding a task to `colliderml` exposes it in the UI once the `colliderml`
pin in `requirements.txt` is bumped.

If importing `colliderml` fails (for example during a partial first boot),
the Space falls back to a hardcoded task list.

## Authentication

Submission and reproduction require HuggingFace OAuth sign-in. The token
is forwarded as a bearer credential to `/v1/benchmark/<task>/submit` and
`/v1/benchmark/<task>/reproduce/<id>`. Browsing rankings does not require
sign-in.

## Credit economics

| Action | Reward |
| :-- | :-- |
| Submit a new best on any metric | 30–50 credits (task-dependent) |
| Add a new baseline that becomes the bar to beat | 100 credits |
| Reproduce a submission within 2% tolerance on every metric | 20 credits |
| Contribute a new task or channel | 200 credits |

Credit balances share a single backend ledger across the pip package, the
Simulation Form Space, and this Space.

## Required Space secrets

| Secret | Purpose |
| :-- | :-- |
| `COLLIDERML_BACKEND` | Backend URL; defaults to `https://api.colliderml.com` |

## Running it locally

```bash
cd spaces/leaderboard
pip install -r requirements.txt
export COLLIDERML_BACKEND=http://localhost:8000
python app.py
```

## See also

- [Benchmark Tasks guide](../guide/tasks.md)
- [`colliderml.tasks`](../library/tasks.md): task registry backing the tabs
- [Simulation Form](./simulation-form.md): generating training data
