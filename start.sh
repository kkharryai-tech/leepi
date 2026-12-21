#!/bin/bash

# Leepi.ai - Unified Startup Script
# Starts all required services: Docker, Qdrant, Ollama, Backend, Frontend

set -e

echo "============================================"
echo "🚀 Starting Leepi.ai..."
echo "============================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Track PIDs for cleanup
BACKEND_PID=""
FRONTEND_PID=""

# Cleanup function
cleanup() {
    echo ""
    echo -e "${YELLOW}🛑 Shutting down services...${NC}"

    # Kill backend and frontend
    [ -n "$BACKEND_PID" ] && kill $BACKEND_PID 2>/dev/null && echo "  ✓ Backend stopped"
    [ -n "$FRONTEND_PID" ] && kill $FRONTEND_PID 2>/dev/null && echo "  ✓ Frontend stopped"

    # Note: We don't stop Docker/Qdrant/Ollama as they may be used by other processes
    echo ""
    echo -e "${GREEN}👋 Leepi.ai stopped. Goodbye!${NC}"
    exit 0
}

trap cleanup SIGINT SIGTERM

# ============================================
# 1. Check and Start Docker
# ============================================
echo -e "${BLUE}[1/5] Checking Docker...${NC}"

if docker info > /dev/null 2>&1; then
    echo -e "  ${GREEN}✓ Docker is already running${NC}"
else
    echo -e "  ${YELLOW}⏳ Starting Docker Desktop...${NC}"
    open -a Docker

    # Wait for Docker to be ready (max 60 seconds)
    for i in {1..30}; do
        if docker info > /dev/null 2>&1; then
            echo -e "  ${GREEN}✓ Docker is ready${NC}"
            break
        fi
        if [ $i -eq 30 ]; then
            echo -e "  ${RED}✗ Docker failed to start. Please start Docker Desktop manually.${NC}"
            exit 1
        fi
        sleep 2
    done
fi

# ============================================
# 2. Check and Start Qdrant
# ============================================
echo -e "${BLUE}[2/5] Checking Qdrant...${NC}"

if curl -s http://localhost:6333/ > /dev/null 2>&1; then
    echo -e "  ${GREEN}✓ Qdrant is already running${NC}"
else
    # Check if container exists
    if docker ps -a --format '{{.Names}}' | grep -q '^qdrant$'; then
        echo -e "  ${YELLOW}⏳ Starting existing Qdrant container...${NC}"
        docker start qdrant > /dev/null 2>&1
    else
        echo -e "  ${YELLOW}⏳ Creating and starting Qdrant container...${NC}"
        docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant > /dev/null 2>&1
    fi

    # Wait for Qdrant to be ready
    for i in {1..15}; do
        if curl -s http://localhost:6333/ > /dev/null 2>&1; then
            echo -e "  ${GREEN}✓ Qdrant is ready${NC}"
            break
        fi
        if [ $i -eq 15 ]; then
            echo -e "  ${RED}✗ Qdrant failed to start${NC}"
            exit 1
        fi
        sleep 1
    done
fi

# ============================================
# 3. Check and Start Ollama
# ============================================
echo -e "${BLUE}[3/5] Checking Ollama...${NC}"

if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "  ${GREEN}✓ Ollama is already running${NC}"
else
    echo -e "  ${YELLOW}⏳ Starting Ollama...${NC}"

    # Try brew services first, then direct start
    if command -v brew &> /dev/null; then
        brew services start ollama > /dev/null 2>&1 || ollama serve > /dev/null 2>&1 &
    else
        ollama serve > /dev/null 2>&1 &
    fi

    # Wait for Ollama to be ready
    for i in {1..15}; do
        if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo -e "  ${GREEN}✓ Ollama is ready${NC}"
            break
        fi
        if [ $i -eq 15 ]; then
            echo -e "  ${YELLOW}⚠ Ollama may not be ready (continuing anyway)${NC}"
            break
        fi
        sleep 1
    done
fi

# ============================================
# 4. Start Backend
# ============================================
echo -e "${BLUE}[4/5] Starting Backend...${NC}"

# Kill any existing process on port 8000
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
sleep 1

cd /Users/harrykk/LLM/backend
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload > /tmp/leepi_backend.log 2>&1 &
BACKEND_PID=$!

# Wait for backend to be ready
for i in {1..20}; do
    if curl -s http://127.0.0.1:8000/health > /dev/null 2>&1; then
        echo -e "  ${GREEN}✓ Backend is ready (PID: $BACKEND_PID)${NC}"
        break
    fi
    if [ $i -eq 20 ]; then
        echo -e "  ${RED}✗ Backend failed to start. Check /tmp/leepi_backend.log${NC}"
        exit 1
    fi
    sleep 1
done

# ============================================
# 5. Start Frontend
# ============================================
echo -e "${BLUE}[5/5] Starting Frontend...${NC}"

# Kill any existing process on port 5173
lsof -ti:5173 | xargs kill -9 2>/dev/null || true
sleep 1

cd /Users/harrykk/LLM/frontend
npm run dev > /tmp/leepi_frontend.log 2>&1 &
FRONTEND_PID=$!

# Wait for frontend to be ready
sleep 3
echo -e "  ${GREEN}✓ Frontend is ready (PID: $FRONTEND_PID)${NC}"

# ============================================
# Done!
# ============================================
echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}✅ Leepi.ai is running!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo -e "  ${BLUE}Frontend:${NC}  http://127.0.0.1:5173"
echo -e "  ${BLUE}Backend:${NC}   http://127.0.0.1:8000"
echo -e "  ${BLUE}API Docs:${NC}  http://localhost:8000/docs"
echo -e "  ${BLUE}Qdrant:${NC}    http://localhost:6333/dashboard"
echo ""
echo -e "  ${YELLOW}Logs:${NC}"
echo -e "    Backend:  /tmp/leepi_backend.log"
echo -e "    Frontend: /tmp/leepi_frontend.log"
echo ""
echo -e "  Press ${RED}Ctrl+C${NC} to stop all services"
echo -e "${GREEN}============================================${NC}"
echo ""

# Keep script running and wait for interrupt
wait
