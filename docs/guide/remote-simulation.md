# Remote Simulation

The ColliderML SaaS backend runs the same pipeline as
[Local Simulation](./simulation.md) on NERSC Perlmutter via a FastAPI
service. Submit a job, get a request ID, and collect results from a
per-request HuggingFace dataset when the run finishes. No local container
runtime is required.

For the API reference (signatures, error types, env vars), see
[`colliderml.remote`](../library/remote.md).

## When to use remote simulation

| Remote | Local |
| :-- | :-- |
| More than a few hundred events | Tight iteration cycles |
| Realistic pileup (mu ≥ 10) | Docker/Podman already available |
| Laptop or CI runner without Docker | Offline reproducibility |
| Automatic HuggingFace hosting of outputs | Debugging pipeline scripts |
| Earning credits via benchmark submissions | |

Remote runs are idempotent and deduplicated: if an identical request has
already succeeded, the backend reuses the existing dataset and charges
zero credits.

## Prerequisites

1. Python 3.10 or newer.
2. The `remote` extra:
   ```bash
   pip install "colliderml[remote]"
   ```
   Installs `requests`; `huggingface_hub` and `pyyaml` are in the base install.
3. A HuggingFace account and token with *read* permissions:
   ```bash
   huggingface-cli login     # interactive
   # or
   export HF_TOKEN=hf_xxxxxxxx
   ```
   Used both to authenticate with the backend and to pull the output dataset.

## Credits

- 1 credit ≈ 1 node-hour ≈ 100 events at `pu0` (approximate; priced from the pipeline stages run).
- New users receive a 10-credit seed grant on first login.
- Benchmark wins and model zoo PRs earn additional credits; see [Benchmark Tasks](./tasks.md).

Check your balance in Python:

```python
import colliderml
print(colliderml.balance(), "credits")
```

Or via CLI:

```bash
colliderml balance
```

## Submitting a job

### `colliderml.simulate(remote=True)`

Drop-in counterpart to [local simulation](./simulation.md). Returns a
`SimulationResult` with `remote_request_id` set for polling.

```python
import colliderml

result = colliderml.simulate(
    preset="higgs-portal-quick",
    remote=True,
)
print(result.remote_request_id)
```

`simulate()` returns immediately after the backend accepts the request.
Track progress with `colliderml.remote.wait_for()` or `colliderml status`.

### `colliderml.remote.submit(...)`

Lower-level interface returning the full `RemoteSubmission` object
(credits charged, estimated node-hours, initial state) for direct
control over the submit, poll, and download loop.

```python
from colliderml.remote import submit, wait_for

submission = submit(channel="ttbar", events=1000, pileup=200)
print(submission.request_id, submission.credits_charged, "credits charged")

final = wait_for(
    submission.request_id,
    poll_interval=30,
    on_poll=lambda s: print(f"  state={s.state}"),
)
print("done:", final.output_hf_repo)
```

## Polling, status, cancellation

```python
from colliderml.remote import status, wait_for

# One-shot status check
snap = status("req-abc123")
print(snap.state, snap.output_hf_repo)

# Block until done, with progress callback
final = wait_for("req-abc123", poll_interval=60)
```

Terminal states are `completed`, `failed`, and `cancelled`. `wait_for`
raises `RuntimeError` on `failed` / `cancelled` and `TimeoutError` when
a supplied `timeout` elapses.

No user-facing cancellation endpoint exists yet (planned); contact the
backend admin (see [admin](../internal/admin.md)).

## Collecting outputs

Completed requests publish their dataset at:

```
hf.co/datasets/ColliderML/req-<request_id>
```

Download and load it locally:

```python
import colliderml
from colliderml.core.hf_download import DownloadSpec, download_config
from colliderml.core.loader import load_tables
from colliderml.core.data.loader_config import LoaderConfig

# Pull outputs for the completed request into the local cache
download_config(DownloadSpec(
    dataset_id="ColliderML/req-abc123",
    config="ttbar_pu200_tracker_hits",
))

# Then load locally
tables = load_tables(LoaderConfig(
    dataset_id="ColliderML/req-abc123",
    channels="ttbar",
    pileup="pu200",
    objects=["tracker_hits"],
    split="train",
    lazy=False,
))
```

`colliderml.load("ttbar_pu200", tables=["tracker_hits"], dataset_id="ColliderML/req-abc123")`
does both steps in one call.

## Configuration

| Env var | Meaning | Default |
| :-- | :-- | :-- |
| `COLLIDERML_BACKEND` | Backend base URL | `https://colliderml-backend.onrender.com` |
| `HF_TOKEN` | Explicit HuggingFace token (overrides hub login) | - |
| `HUGGING_FACE_HUB_TOKEN` | Fallback env var | - |

Pass `backend_url=` to any client function to override per-call.

## Troubleshooting

- `RuntimeError: Authentication failed`: backend rejected the token. Re-run `huggingface-cli login` and check that the token has at least *read* permissions.
- `RuntimeError: Insufficient credits`: request cost exceeds balance. Reduce `events` or `pileup`, or earn credits via benchmark submissions. Check balance with `colliderml balance`.
- `RuntimeError: Duplicate request`: an identical request already ran. Use the existing dataset URL from the error detail instead of resubmitting.
- `Could not reach ColliderML backend`: network, DNS, or backend outage. `curl https://colliderml-backend.onrender.com/v1/leaderboard/tracking` returns `[]` or a list of entries while the backend is up.
- `ImportError: The colliderml.remote client requires the 'remote' extra`: run `pip install 'colliderml[remote]'`.

## See also

- [Remote API reference](../library/remote.md)
- [Local simulation guide](./simulation.md): running locally
- [Benchmark tasks](./tasks.md): earning credits
