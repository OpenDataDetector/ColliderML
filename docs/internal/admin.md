---
search: false
---

# Admin Dashboard

The **colliderml-admin** Space (`colliderml-production/spaces/colliderml-admin/`)
is a private Gradio app for backend administration, gated by a shared
admin token.

## Authentication

Enter `ADMIN_TOKEN` (matching the backend env var) in the login box.
Subsequent API requests send `X-Admin-Token: <token>`.

The backend URL comes from `COLLIDERML_BACKEND` (default:
`https://api.colliderml.com`).

## Tabs

### Usage

Clicking **Refresh** fetches `GET /admin/usage?limit=50` and plots a bar
chart of the top 50 users by node-hours consumed this calendar month,
with a summary of total node-hours and total requests.

### Analytics

Three visualisations from the `/admin/analytics/*` endpoints:

| Chart | Endpoint | Description |
| :-- | :-- | :-- |
| Requests per channel | `/admin/analytics/channels` | Bar chart of count + node-hours per physics channel |
| Daily node-hours | `/admin/analytics/daily?days=30` | Line chart over the last 30 days |
| Failure rate | `/admin/analytics/failures` | Single percentage for the current month |

### User management

| Control | Endpoint | Notes |
| :-- | :-- | :-- |
| **Grant** | `POST /admin/grant` | Fields: `hf_username`, `delta` (positive or negative), `reason` |
| **Ban** | `POST /admin/ban` | Sets `banned=true`; user gets 403 on next request |
| **Unban** | `POST /admin/ban` | Sets `banned=false` |

Grants are recorded in `credit_transactions` with `reason=admin_grant`.

### Kill switch

| Button | Effect |
| :-- | :-- |
| **FREEZE** | `POST /admin/freeze?frozen=true`: new simulation submissions return 503 |
| **UNFREEZE** | `POST /admin/freeze?frozen=false`: resumes normal operation |

The freeze flag is stored in `global_config.submissions_frozen`. It
rejects new submissions without cancelling jobs in flight.

## Kill switch procedure

During an incident (runaway costs, NERSC outage, security incident):

1. Click **FREEZE** (or run `curl -X POST /admin/freeze?frozen=true -H "X-Admin-Token: ..."`).
2. Investigate the issue.
3. **Ban** specific users if needed.
4. Fix the root cause.
5. Click **UNFREEZE** to resume.
6. Optionally **Grant** refunds to affected users.

## Deployment

The admin Space is synced by `colliderml-production/.github/workflows/sync-spaces.yml`
(matrix entry: `colliderml-admin`). It is **not** part of the public
repo's `sync-spaces.yml` workflow.

Required HuggingFace Space secrets (set manually via Space Settings):

| Secret | Purpose |
| :-- | :-- |
| `COLLIDERML_BACKEND` | Backend URL |
| `ADMIN_TOKEN` | Shared admin secret |
