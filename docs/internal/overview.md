---
search: false
---

# Internal Documentation

::: warning Audience
These pages document the backend service, SFAPI runner, admin tooling, and deployment infrastructure in
[`colliderml-production`](https://github.com/OpenDataDetector/colliderml-production), for platform operators and contributors rather than `colliderml` package users.
:::

## Repositories

| Concern | Repository |
| :-- | :-- |
| pip package (`colliderml`), benchmark tasks, HF Spaces, docs site | `OpenDataDetector/ColliderML` (this repo) |
| FastAPI backend, SFAPI runner, pipeline scripts, container image workflow, admin dashboard | `OpenDataDetector/colliderml-production` |

## Contents

- [Backend](./backend.md): FastAPI service architecture, routes, database schema, auth flow, credit ledger
- [SFAPI Runner](./sfapi.md): NERSC Superfacility API integration, sbatch templates, multi-node submission
- [Admin Dashboard](./admin.md): Gradio admin Space, freeze/grant/ban/usage operations, kill switch
- [Deployment](./deployment.md): Render deploy, Docker Compose local dev, environment variables, database migrations
- [Container Image](./container-image.md): `OpenDataDetector/sw` image contents, build checklist, known issues
- [Running production stages](./run-stage.md): `run_stage.py` and podman-hpc container execution (interactive and SLURM)

These pages are excluded from site navigation and search, and are reachable only by direct URL.
