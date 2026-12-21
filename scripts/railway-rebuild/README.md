# Railway rebuild runbook

Recovery kit for the `leepi` Railway project after the production services were
deleted on 2026-11-06. Surviving at time of writing: the `qdrant` service (Online,
with `qdrant-volume`), plus orphaned `postgres-volume` and `redis-volume`.

Deleting a Railway service deletes its environment variables. None of the
production secrets exist anywhere in this repo, so every `__FILL_*__` placeholder
below has to be re-issued from the provider that owns it.

## 0. Before rebuilding — try to recover

A restore returns the data *and* the env vars; a rebuild returns neither.

1. **Contact Railway support** and ask for a restore of the deleted services in
   project `leepi` / `production`. Do this first — restore windows are short.
2. **Do not delete `postgres-volume` or `redis-volume`.** The Postgres volume holds
   users, orgs, documents, billing and chat history. Ask support whether it can be
   reattached to a new Postgres service; that is the only path that keeps the data.
3. Leave the `qdrant` service alone. It still holds the embedded vectors.

Only continue if a restore is off the table.

## 1. Re-issue credentials

| Placeholder | Where to get it | Breaks without it |
|---|---|---|
| `SECRET_KEY` | Generate: `openssl rand -hex 32` | Auth. A new value logs every user out and voids pending invitation links — no data loss |
| `OPENAI_API_KEY` | platform.openai.com | Embeddings, vision, Whisper |
| `GROQ_API_KEY` | console.groq.com | All RAG synthesis |
| `QDRANT_API_KEY` | Read off the **surviving `qdrant` service**'s variables | Vector search (silent 403) |
| `NEO4J_URI`, `NEO4J_PASSWORD` | Neo4j Aura console | Knowledge graph + GraphRAG |
| `S3_ENDPOINT_URL`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET` | Cloudflare R2 | File storage and uploads |
| `HF_TOKEN` | huggingface.co settings | Worker build — model download |
| `GEMINI_API_KEY` | aistudio.google.com | Agent service video understanding |
| `LLAMAPARSE_API_KEY` | cloud.llamaindex.ai | PDF extraction fallback tier |
| `STRIPE_SECRET_KEY`, `STRIPE_WEBHOOK_SECRET` | Stripe dashboard | Billing + webhooks |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse project settings | Tracing only |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | modal.com | ColPali visual retrieval |
| `SENTRY_DSN` | Sentry project settings | Error reporting only |

Existing R2 objects and Qdrant vectors survive regardless — those are separate
services. Only the Railway-hosted Postgres and Redis data is at risk.

## 2. Recreate services

Create these in the `production` environment. Build config comes from the
`railway.toml` already in the repo; set root directory and Dockerfile per service.

| Service | Root dir | Dockerfile | Healthcheck |
|---|---|---|---|
| `Postgres` | — | Railway Postgres template | — |
| `Redis` | — | Railway Redis template | — |
| `llm` | `/` | `backend/Dockerfile` | `/health/ready` |
| `celery-worker` | `backend` | `Dockerfile.worker` | none |
| `reranker-worker` | `backend/reranker_service` | `Dockerfile` | `/health` |
| `agent-service` | `backend/agent_service` | `Dockerfile` | `/health` |

Notes:
- `HF_TOKEN` must be set as a **build arg**, not just a runtime variable, on `llm`
  and `celery-worker`.
- `agent-service` needs its own `agent_db` database on the shared Postgres.
- Deploy order: Postgres and Redis → `qdrant` (already up) → `reranker-worker` and
  `agent-service` → `llm` → `celery-worker`.

## 3. Push environment variables

`env/*.env` is generated from `docker-compose.yml` with local hostnames rewritten
to Railway internal ones. `${{Postgres.DATABASE_URL}}` style values are Railway
reference variables — paste them literally, Railway resolves them.

```bash
railway login
railway link                      # select leepi / production

# fill in every __FILL_*__ first
$EDITOR scripts/railway-rebuild/env/llm.env

./scripts/railway-rebuild/push-env.sh llm
./scripts/railway-rebuild/push-env.sh celery-worker
./scripts/railway-rebuild/push-env.sh reranker-worker
./scripts/railway-rebuild/push-env.sh agent-service
```

The script refuses to push while any placeholder is unfilled.

**`celery-worker` needs its own independent copy** of `QDRANT_API_KEY`, `NEO4J_*`,
`OPENAI_API_KEY`, `GROQ_API_KEY` and `SECRET_KEY`. Setting them on `llm` does not
set them on the worker. A missing `QDRANT_API_KEY` there fails silently with a 403
during Qdrant payload merge.

## 4. Reconnect everything downstream

The new `llm` service gets a **new public URL**. Update each of these:

- **Vercel** — `NEXT_PUBLIC_BACKEND_URL` on the frontend project, then redeploy.
  `frontend/.env.production` also pins it for local production builds.
- **Stripe** — webhook endpoint to `<new-url>/api/v1/billing/webhook`, then copy the
  new signing secret into `STRIPE_WEBHOOK_SECRET`.
- **Nango** — OAuth callback URLs, if connectors are re-enabled.
- **GitHub Variables** — only `RAILWAY_AGENT_SERVICE_ID` survived. Recreate
  `RAILWAY_API_SERVICE_ID`, `RAILWAY_WORKER_SERVICE_ID`,
  `RAILWAY_RERANKER_SERVICE_ID`, `RAILWAY_PROJECT_ID` and `PRODUCTION_URL`, and
  update `RAILWAY_AGENT_SERVICE_ID` to the new id. CI deploys stay broken until
  these are right:
  ```bash
  gh variable set RAILWAY_API_SERVICE_ID --body "<new-id>"
  ```
- **GitHub Secrets** — confirm `RAILWAY_TOKEN`, `HF_TOKEN`, `GROQ_API_KEY` and
  `OPENAI_API_KEY` are still present and valid.

## 5. Verify

```bash
curl -fsS https://<new-url>/health/ready

python3 backend/scripts/verify_pipeline.py --env prod
python3 backend/scripts/testing_agent.py --env prod
```

If Postgres came back empty, the first signup recreates the schema via
`scripts/init_db.py` (`create_all()` + `alembic stamp head`). Existing databases
run `alembic upgrade head` instead.
