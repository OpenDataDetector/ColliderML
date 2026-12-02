# Model Zoo

**Live:** [huggingface.co/spaces/murnanedaniel/colliderml-model-zoo](https://huggingface.co/spaces/murnanedaniel/colliderml-model-zoo)
**Source:** [`spaces/model-zoo/`](https://github.com/OpenDataDetector/ColliderML/tree/main/spaces/model-zoo)

Lists HuggingFace models tagged `colliderml` in a sortable table by
calling `huggingface_hub.list_models(filter="colliderml", limit=500, full=True)`.

## Getting your model listed

Add `colliderml` and, optionally, a task tag to the model card:

```yaml
---
tags:
- colliderml
- tracking        # or jets, anomaly, or omit for "general"
task_category: object-detection
---
```

Push the updated model card. The model appears on the next Space refresh
via the HuggingFace API; no Space re-deploy is required.

## Columns

| Column | Source |
| :-- | :-- |
| `model` | `m.modelId` (repo name) |
| `task` | First of `tracking` / `jets` / `anomaly` in the tag list, else `general` |
| `downloads` | HuggingFace download count |
| `likes` | HuggingFace like count |
| `pipeline` | `m.pipeline_tag` |
| `url` | Direct link to the model card |

Rows sort by descending download count by default. The **Filter by
task** dropdown filters by one of the three physics tasks or `general`
(all other tags).

## Authentication

Public models only; no HuggingFace sign-in is required.

## Running locally

```bash
cd spaces/model-zoo
pip install -r requirements.txt
python app.py
```

## Limitations

- Queries are capped at 500 models per refresh. Above 500 `colliderml`
  models, increase the `limit=` argument in `fetch_models()`.
- Task classification uses literal tag matching: tags such as
  `track-reco` instead of `tracking` fall under `general`.

## See also

- [Benchmark Tasks guide](../guide/tasks.md): tasks for model evaluation
- [Leaderboard](./leaderboard.md): submitted benchmark scores
