# Leepi.ai — CI/CD Developer Targets
#
# Local development:
#   make dev-up          Build and start all services locally
#   make dev-down        Stop and remove volumes
#
# Staging (GHCR images):
#   make staging-up      Pull and start GHCR images (set IMAGE_TAG)
#   make staging-test    Pull, start, and run pipeline verification
#   make staging-down    Stop staging stack
#
# Testing:
#   make lint            Run ruff + mypy
#   make test            Run backend unit tests
#   make test-frontend   Run frontend vitest

IMAGE_TAG ?= latest
COMPOSE_STAGING = docker compose -f docker-compose.yml -f docker-compose.staging.yml

# ─── Local Development ───

.PHONY: dev-up dev-down dev-logs

dev-up:
	docker compose up --build -d

dev-down:
	docker compose down -v

dev-logs:
	docker compose logs -f

# ─── Staging (GHCR Images) ───

.PHONY: staging-pull staging-up staging-test staging-down staging-logs

staging-pull:
	IMAGE_TAG=$(IMAGE_TAG) $(COMPOSE_STAGING) pull backend celery-worker reranker-worker

staging-up: staging-pull
	IMAGE_TAG=$(IMAGE_TAG) $(COMPOSE_STAGING) up -d

staging-test: staging-up
	@echo "Waiting for backend healthcheck..."
	@for i in $$(seq 1 60); do \
		STATUS=$$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8001/health 2>/dev/null || echo "000"); \
		if [ "$$STATUS" = "200" ]; then echo "Backend healthy!"; break; fi; \
		sleep 5; \
	done
	python backend/scripts/verify_pipeline.py --env docker

staging-down:
	$(COMPOSE_STAGING) down -v

staging-logs:
	IMAGE_TAG=$(IMAGE_TAG) $(COMPOSE_STAGING) logs -f

# ─── Testing ───

.PHONY: lint test test-frontend

lint:
	cd backend && ruff check app/ && ruff format --check app/ && mypy app/ --ignore-missing-imports --no-error-summary

test:
	cd backend && python -m pytest -m "not slow and not e2e and not deep and not pipeline" -x --tb=short -q

test-frontend:
	cd frontend && npm run test -- --run
