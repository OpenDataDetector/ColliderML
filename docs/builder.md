---
title: Workflow Builder
---

# Simulation Workflow Builder

Assemble a ColliderML pipeline (geometry → generation → simulation →
digitization → reconstruction), validate it, and submit it to the SaaS backend.
Add or remove stages as needed.

The **Copilot** (bottom-right, on every page) can read and edit this pipeline,
e.g. *"build a ttbar pu200 workflow and validate it"*. On other pages it answers
documentation questions.

<WorkflowBuilder />

::: tip How submission works
**Submit** sends `{channel, events, pileup, seed}` to `POST /v1/simulate` on the
backend (`COLLIDERML_BACKEND`, default `http://localhost:8000`). The endpoint
verifies your HuggingFace token and dispatches to Perlmutter via the
Superfacility API, or completes in mock mode (~2s) when SFAPI credentials are
unset. Outputs are written to a HuggingFace dataset loadable with
`colliderml.load(...)`.
:::
