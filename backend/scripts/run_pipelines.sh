#!/usr/bin/env bash

# Auto-restart wrapper for ingestion pipelines
# Monitors and restarts failed pipelines automatically

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
source ../venv/bin/activate

# Configuration
RESTART_DELAY=10        # Seconds to wait before restarting
MAX_RESTARTS=100        # Max restarts per pipeline
API_URL="http://localhost:8000"

# Track restart counts and PIDs (compatible with older bash)
gutenberg_restarts=0
arxiv_restarts=0
wikipedia_restarts=0

gutenberg_pid=""
arxiv_pid=""
wikipedia_pid=""

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

wait_for_api() {
    log "Waiting for API to be ready..."
    for i in {1..60}; do
        if curl -s "$API_URL/health" > /dev/null 2>&1; then
            log "API is ready!"
            return 0
        fi
        sleep 1
    done
    log "ERROR: API not available after 60 seconds"
    return 1
}

start_gutenberg() {
    if [ $gutenberg_restarts -ge $MAX_RESTARTS ]; then
        log "[gutenberg] Max restarts reached. Stopping."
        return 1
    fi
    log "[gutenberg] Starting pipeline..."
    python ingest_gutenberg_bulk.py --limit 10000000 --resume >> gutenberg.log 2>&1 &
    gutenberg_pid=$!
    log "[gutenberg] Started with PID $gutenberg_pid"
}

start_arxiv() {
    if [ $arxiv_restarts -ge $MAX_RESTARTS ]; then
        log "[arxiv] Max restarts reached. Stopping."
        return 1
    fi
    log "[arxiv] Starting pipeline..."
    python ingest_arxiv_bulk.py --limit 10000000 --resume >> arxiv.log 2>&1 &
    arxiv_pid=$!
    log "[arxiv] Started with PID $arxiv_pid"
}

start_wikipedia() {
    if [ $wikipedia_restarts -ge $MAX_RESTARTS ]; then
        log "[wikipedia] Max restarts reached. Stopping."
        return 1
    fi
    log "[wikipedia] Starting pipeline..."
    python ingest_wikipedia_bulk.py --limit 10000000 --resume >> wikipedia.log 2>&1 &
    wikipedia_pid=$!
    log "[wikipedia] Started with PID $wikipedia_pid"
}

check_gutenberg() {
    if [ -n "$gutenberg_pid" ]; then
        if ! kill -0 $gutenberg_pid 2>/dev/null; then
            wait $gutenberg_pid 2>/dev/null
            exit_code=$?
            if [ $exit_code -eq 0 ]; then
                log "[gutenberg] Completed successfully!"
                gutenberg_pid=""
            else
                log "[gutenberg] Crashed (exit code: $exit_code). Restarting in ${RESTART_DELAY}s..."
                gutenberg_restarts=$((gutenberg_restarts + 1))
                sleep $RESTART_DELAY
                start_gutenberg
            fi
        fi
    fi
}

check_arxiv() {
    if [ -n "$arxiv_pid" ]; then
        if ! kill -0 $arxiv_pid 2>/dev/null; then
            wait $arxiv_pid 2>/dev/null
            exit_code=$?
            if [ $exit_code -eq 0 ]; then
                log "[arxiv] Completed successfully!"
                arxiv_pid=""
            else
                log "[arxiv] Crashed (exit code: $exit_code). Restarting in ${RESTART_DELAY}s..."
                arxiv_restarts=$((arxiv_restarts + 1))
                sleep $RESTART_DELAY
                start_arxiv
            fi
        fi
    fi
}

check_wikipedia() {
    if [ -n "$wikipedia_pid" ]; then
        if ! kill -0 $wikipedia_pid 2>/dev/null; then
            wait $wikipedia_pid 2>/dev/null
            exit_code=$?
            if [ $exit_code -eq 0 ]; then
                log "[wikipedia] Completed successfully!"
                wikipedia_pid=""
            else
                log "[wikipedia] Crashed (exit code: $exit_code). Restarting in ${RESTART_DELAY}s..."
                wikipedia_restarts=$((wikipedia_restarts + 1))
                sleep $RESTART_DELAY
                start_wikipedia
            fi
        fi
    fi
}

cleanup() {
    log "Shutting down all pipelines..."
    [ -n "$gutenberg_pid" ] && kill $gutenberg_pid 2>/dev/null
    [ -n "$arxiv_pid" ] && kill $arxiv_pid 2>/dev/null
    [ -n "$wikipedia_pid" ] && kill $wikipedia_pid 2>/dev/null
    log "All pipelines stopped."
    exit 0
}

trap cleanup SIGINT SIGTERM

# Main
log "=== Ingestion Pipeline Manager ==="

# Wait for API
wait_for_api || exit 1

# Start all pipelines
start_gutenberg
sleep 2
start_arxiv
sleep 2
start_wikipedia

log "All pipelines started. Monitoring..."
log "Press Ctrl+C to stop all pipelines"
log "Logs: gutenberg.log, arxiv.log, wikipedia.log"
echo ""

# Monitor loop
while true; do
    check_gutenberg
    check_arxiv
    check_wikipedia

    # Check if all pipelines completed
    active=0
    [ -n "$gutenberg_pid" ] && active=$((active + 1))
    [ -n "$arxiv_pid" ] && active=$((active + 1))
    [ -n "$wikipedia_pid" ] && active=$((active + 1))

    if [ $active -eq 0 ]; then
        log "All pipelines completed!"
        break
    fi

    sleep 5
done

log "Pipeline manager finished."
