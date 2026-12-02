# Simulation Form

**Live:** [huggingface.co/spaces/murnanedaniel/colliderml-simulation-form](https://huggingface.co/spaces/murnanedaniel/colliderml-simulation-form)
**Source:** [`spaces/simulation-form/`](https://github.com/OpenDataDetector/ColliderML/tree/main/spaces/simulation-form)

Web interface for the SaaS simulation backend, sharing the same queue as
[`colliderml.simulate(remote=True)`](../library/simulate.md).

| Tab | Purpose |
| :-- | :-- |
| Simulate | Form with dropdowns for channel, events, and pileup. Submitting returns a request ID; click **Refresh status** to poll until completion. |
| Chat | Natural-language interface backed by Claude to estimate compute costs, check credit balance, and submit jobs after confirmation. |

## Authentication

Sign in via HuggingFace OAuth (**Sign in with HuggingFace**). The Space
forwards the scoped token as a bearer credential to the backend, which
verifies the token, checks quotas, and deducts credits.

New accounts start with 10 credits. See
[Remote Simulation](../guide/remote-simulation.md#credits) for credit
pricing.

## Form tab

| Field | Meaning |
| :-- | :-- |
| Physics channel | `ttbar`, `higgs_portal`, `zmumu`, `zee`, `diphoton`, `jets`, `susy_gmsb`, `hidden_valley`, `zprime`, `single_muon` |
| Events | Number of events to simulate (1–100 000) |
| Pileup | Pileup level in steps of 10, up to 200 (HL-LHC) |
| Seed | Random seed forwarded to every stage (default 42) |

After submission, the UI displays:

- the assigned request ID
- estimated cost in credits
- estimated wall-clock completion time
- whether the request was deduplicated against an existing run (zero credits)

## Chat tab

Uses Claude (`claude-sonnet-4-6`) with three tools:

- `check_balance`: queries `/v1/me` and reports remaining credits.
- `estimate_compute`: dry-runs the capacity estimate and returns credits
  and estimated minutes.
- `submit_simulation`: posts to `/v1/simulate`. The system prompt requires
  confirming cost and parameters with the user before calling this tool.

Requires `ANTHROPIC_API_KEY` as a Space-level secret. Without it, the Chat
tab shows a "not configured" message while the Simulate tab continues to
work.

## Required Space secrets

| Secret | Purpose |
| :-- | :-- |
| `COLLIDERML_BACKEND` | Backend URL; defaults to `https://api.colliderml.com` |
| `ANTHROPIC_API_KEY` | Required for the Chat tab; omitting it disables only that tab |

Set these in the HuggingFace Space settings after the first automated
sync (see [Deployment workflow](./overview.md#deployment-workflow)).

## Running locally

```bash
cd spaces/simulation-form
pip install -r requirements.txt
export COLLIDERML_BACKEND=http://localhost:8000   # point at your local backend
export ANTHROPIC_API_KEY=sk-ant-...               # optional, only for the Chat tab
python app.py
```

For local testing, use a HuggingFace token instead of OAuth; see
`fetch_me` in `app.py` for where to inject it.

## See also

- [Remote Simulation guide](../guide/remote-simulation.md): CLI equivalent
- [`colliderml.simulate`](../library/simulate.md): Python API
- [`colliderml.remote`](../library/remote.md): backend client library
