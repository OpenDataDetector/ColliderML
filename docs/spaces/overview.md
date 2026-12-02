# HuggingFace Spaces

ColliderML provides four public Gradio Spaces under
[`spaces/`](https://github.com/OpenDataDetector/ColliderML/tree/main/spaces).
The `sync-spaces.yml` workflow syncs them to HuggingFace on pushes to `main`,
and staging previews on pushes to `staging`.

## The four Spaces

| Space | Purpose | Login |
| :-- | :-- | :-- |
| [Event Display](./event-display.md) | Interactive 3D viewer for single events | No |
| [Simulation Form](./simulation-form.md) | Submit custom simulations via form or chat agent | HuggingFace OAuth |
| [Leaderboard](./leaderboard.md) | Browse and submit to benchmark task leaderboards | HuggingFace OAuth for submission |
| [Model Zoo](./model-zoo.md) | Browse HF models tagged `colliderml` | No |

A fifth, private Space (`colliderml-admin`) lives in
[`colliderml-production`](https://github.com/OpenDataDetector/colliderml-production).
It provides operator controls (credit grants, user bans, kill switch) behind a
separate admin token.

## Architecture

```
┌──────────────────────┐         ┌──────────────────────┐
│  colliderml pip pkg  │         │  HuggingFace Spaces  │
│  (this repo)         │         │  (this repo, synced) │
└──────────┬───────────┘         └──────────┬───────────┘
           │                                │
           │                                │  HF OAuth → bearer token
           │                                │
           ▼                                ▼
       ┌──────────────────────────────────────┐
       │   ColliderML Backend (FastAPI)       │
       │   (colliderml-production repo)       │
       │                                      │
       │   POST /v1/simulate                  │
       │   GET  /v1/me, /v1/requests/{id}     │
       │   POST /v1/benchmark/{task}/submit   │
       │   GET  /v1/leaderboard/{task}        │
       └──────────────────┬───────────────────┘
                          │
                          ▼
                ┌─────────────────┐
                │  NERSC SFAPI    │
                │  Perlmutter     │
                └─────────────────┘
```

Spaces never contact NERSC directly; every action calls a backend HTTP
endpoint. The backend performs authentication, quota enforcement, credit
accounting, and SFAPI dispatch.

The pip package and Spaces call the same endpoints: `colliderml simulate --remote`
and the Simulation Form Space both POST to `/v1/simulate`;
`colliderml.tasks.submit` and the Leaderboard Space both POST to
`/v1/benchmark/<task>/submit`.

## Embedding a Space

Embed a Space with an iframe:

```html
<iframe
    src="https://huggingface.co/spaces/murnanedaniel/colliderml-event-display"
    frameborder="0"
    width="850"
    height="450">
</iframe>
```

The four public Spaces set `hf_oauth: true` where needed and use the
Apache-2.0 license, so they can be embedded in papers, blog posts, or
lab pages. Keep the attribution link visible.

## Running a Space locally

Each Space is a standalone Gradio app:

```bash
cd spaces/event-display
pip install -r requirements.txt
python app.py
# Open http://localhost:7860
```

For Spaces requiring backend auth (`simulation-form`, `leaderboard`), set
`COLLIDERML_BACKEND=http://localhost:8000` for a local backend checkout
and pass a HuggingFace token via env var instead of OAuth.

## Deployment workflow

`.github/workflows/sync-spaces.yml` (landing in commit B7 of the v0.4.0
migration) matrix-builds every directory under `spaces/` and uploads it
via `huggingface_hub.upload_folder`. Pushes to `staging` sync to
`-staging` suffixed Spaces to preview changes without overwriting
production.
