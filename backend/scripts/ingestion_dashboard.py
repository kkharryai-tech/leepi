#!/usr/bin/env python3
"""
Data Ingestion Status Dashboard

A web-based dashboard that shows real-time progress of data downloads and uploads
for all sources (Gutenberg, arXiv, Wikipedia, TechDocs).

Features:
- Progress bars for download and upload status
- Auto-refresh every 5 minutes (configurable)
- Document and chunk counts from the API
- Start/stop controls for each source
- AUTO-RESTART on failure
- Retry mechanism for failed uploads

Usage:
    python ingestion_dashboard.py
    # Then open http://localhost:5000 in your browser
"""

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List
import sys

try:
    from flask import Flask, render_template_string, jsonify, request
    import requests
except ImportError:
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "flask", "requests", "-q"])
    from flask import Flask, render_template_string, jsonify, request
    import requests

app = Flask(__name__)

# Configuration
SCRIPTS_DIR = Path(__file__).parent
DOWNLOADS_DIR = SCRIPTS_DIR / "downloads"
API_URL = "http://localhost:8000"
REFRESH_INTERVAL = 300  # 5 minutes in seconds
MAX_RETRIES = 3
AUTO_RESTART_DELAY = 10  # seconds

@dataclass
class SourceStatus:
    """Status for a data source."""
    name: str
    display_name: str
    download_total: int = 0
    download_completed: int = 0
    upload_total: int = 0
    upload_completed: int = 0
    failed_count: int = 0
    retry_count: int = 0
    status: str = "idle"  # idle, downloading, uploading, completed, error, restarting
    error_message: str = ""
    last_updated: str = ""
    process_pid: Optional[int] = None
    auto_restart: bool = True  # Enable auto-restart by default

    def to_dict(self):
        return {
            "name": self.name,
            "display_name": self.display_name,
            "download_total": self.download_total,
            "download_completed": self.download_completed,
            "download_percent": round(self.download_completed / max(self.download_total, 1) * 100, 1) if self.download_total > 0 else 0,
            "upload_total": self.upload_total,
            "upload_completed": self.upload_completed,
            "upload_percent": round(self.upload_completed / max(self.upload_total, 1) * 100, 1) if self.upload_total > 0 else 0,
            "failed_count": self.failed_count,
            "retry_count": self.retry_count,
            "status": self.status,
            "error_message": self.error_message,
            "last_updated": self.last_updated,
            "is_running": self.process_pid is not None,
            "auto_restart": self.auto_restart,
        }


class IngestionManager:
    """Manages data ingestion processes and tracks status."""

    def __init__(self):
        self.sources: Dict[str, SourceStatus] = {
            "gutenberg": SourceStatus("gutenberg", "Project Gutenberg"),
            "arxiv": SourceStatus("arxiv", "arXiv Papers"),
            "wikipedia": SourceStatus("wikipedia", "Wikipedia"),
            "techdocs": SourceStatus("techdocs", "Technical Docs"),
        }
        self.processes: Dict[str, subprocess.Popen] = {}
        self.api_stats = {"documents": 0, "chunks": 0, "by_source": {}}
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = False

        # Start background monitor for auto-restart
        self._start_monitor()

    def _start_monitor(self):
        """Start background thread to monitor processes and auto-restart."""
        self._stop_monitor = False
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def _monitor_loop(self):
        """Background loop to check processes and auto-restart if needed."""
        while not self._stop_monitor:
            time.sleep(10)  # Check every 10 seconds
            self._check_and_restart()

    def _check_and_restart(self):
        """Check for failed processes and restart if auto_restart is enabled."""
        with self._lock:
            for source_name, status in self.sources.items():
                if source_name in self.processes:
                    proc = self.processes[source_name]
                    if proc.poll() is not None:
                        # Process has exited
                        exit_code = proc.returncode
                        del self.processes[source_name]
                        status.process_pid = None

                        if exit_code != 0 and status.auto_restart and status.retry_count < MAX_RETRIES:
                            # Process failed, auto-restart
                            status.retry_count += 1
                            status.status = "restarting"
                            status.error_message = f"Restarting (attempt {status.retry_count}/{MAX_RETRIES})"

                            # Schedule restart
                            threading.Thread(
                                target=self._delayed_restart,
                                args=(source_name, status.download_total),
                                daemon=True
                            ).start()
                        elif exit_code == 0:
                            status.status = "completed"
                            status.error_message = ""
                        else:
                            status.status = "error"
                            status.error_message = f"Failed after {status.retry_count} retries (exit code: {exit_code})"

    def _delayed_restart(self, source: str, limit: int):
        """Restart a source after a delay."""
        time.sleep(AUTO_RESTART_DELAY)
        self.start_ingestion(source, limit, is_restart=True)

    def get_api_stats(self) -> Dict:
        """Get document stats from the API."""
        try:
            response = requests.get(f"{API_URL}/api/documents/list", timeout=30)
            if response.status_code == 200:
                data = response.json()
                documents = data.get("documents", [])

                # Count by source
                by_source = {"gutenberg": 0, "arxiv": 0, "wikipedia": 0, "techdocs": 0, "other": 0}
                for doc in documents:
                    doc_lower = doc.lower()
                    if doc_lower.startswith("gutenberg_"):
                        by_source["gutenberg"] += 1
                    elif doc_lower.startswith("arxiv_"):
                        by_source["arxiv"] += 1
                    elif doc_lower.startswith("wikipedia_"):
                        by_source["wikipedia"] += 1
                    elif any(doc_lower.startswith(p) for p in ["github_", "python_", "readthedocs_"]):
                        by_source["techdocs"] += 1
                    else:
                        by_source["other"] += 1

                self.api_stats = {
                    "documents": len(documents),
                    "chunks": data.get("total_chunks", 0),
                    "by_source": by_source,
                    "api_healthy": True,
                }
        except Exception as e:
            self.api_stats["api_healthy"] = False
            self.api_stats["error"] = str(e)

        return self.api_stats

    def count_downloaded_files(self, source: str) -> int:
        """Count downloaded files for a source."""
        patterns = {
            "gutenberg": "gutenberg_*.txt",
            "arxiv": "arxiv_*.pdf",
            "wikipedia": "wikipedia_*.txt",
            "techdocs": "github_*.txt",
        }
        pattern = patterns.get(source, "")
        if pattern:
            return len(list(DOWNLOADS_DIR.glob(pattern)))
        return 0

    def update_source_status(self, source: str):
        """Update status for a specific source."""
        with self._lock:
            status = self.sources[source]
            status.download_completed = self.count_downloaded_files(source)
            status.upload_completed = self.api_stats.get("by_source", {}).get(source, 0)
            status.last_updated = datetime.now().strftime("%H:%M:%S")

            # Check if process is still running
            if source in self.processes:
                proc = self.processes[source]
                if proc.poll() is not None:
                    # Process finished - handled by monitor thread
                    pass

    def update_all_statuses(self):
        """Update status for all sources."""
        self.get_api_stats()
        for source in self.sources:
            self.update_source_status(source)

    def start_ingestion(self, source: str, limit: int = 100, is_restart: bool = False) -> bool:
        """Start ingestion for a source."""
        if source in self.processes:
            return False  # Already running

        # Use --resume flag to continue from where we left off
        # limit=0 means no limit (download all)
        if limit == 0:
            # Use a very large number for "unlimited" since base_ingester defaults to 10
            large_limit = 10000000
            scripts = {
                "gutenberg": f"python3 ingest_gutenberg_bulk.py --method wget --limit {large_limit} --resume",
                "arxiv": f"python3 ingest_arxiv_bulk.py --limit {large_limit} --resume",
                "wikipedia": f"python3 ingest_wikipedia_bulk.py --limit {large_limit} --resume",
                "techdocs": "python3 ingest_techdocs.py --source fastapi",
            }
        else:
            scripts = {
                "gutenberg": f"python3 ingest_gutenberg_bulk.py --method wget --limit {limit} --resume",
                "arxiv": f"python3 ingest_arxiv_bulk.py --limit {limit} --resume",
                "wikipedia": f"python3 ingest_wikipedia_bulk.py --limit {limit} --resume",
                "techdocs": f"python3 ingest_techdocs.py --source fastapi --limit {limit}",
            }

        cmd = scripts.get(source)
        if not cmd:
            return False

        log_file = SCRIPTS_DIR / f"{source}_ingestion.log"

        with open(log_file, "a" if is_restart else "w") as log:
            if is_restart:
                log.write(f"\n\n=== RESTART at {datetime.now().isoformat()} ===\n\n")
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=SCRIPTS_DIR,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        with self._lock:
            self.processes[source] = proc
            self.sources[source].process_pid = proc.pid
            self.sources[source].status = "downloading"
            # Set realistic totals for progress bars if downloading all
            if limit == 0:
                totals = {
                    "gutenberg": 62000,
                    "arxiv": 50000,
                    "wikipedia": 6900000,
                    "techdocs": 1000
                }
                self.sources[source].download_total = totals.get(source, 0)
            else:
                self.sources[source].download_total = limit
            self.sources[source].upload_total = self.sources[source].download_total
            if not is_restart:
                self.sources[source].retry_count = 0
            self.sources[source].error_message = ""

        return True

    def stop_ingestion(self, source: str) -> bool:
        """Stop ingestion for a source."""
        if source not in self.processes:
            return False

        proc = self.processes[source]
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

        with self._lock:
            del self.processes[source]
            self.sources[source].process_pid = None
            self.sources[source].status = "idle"
            self.sources[source].auto_restart = False  # Disable auto-restart when manually stopped

        return True

    def toggle_auto_restart(self, source: str) -> bool:
        """Toggle auto-restart for a source."""
        with self._lock:
            if source in self.sources:
                self.sources[source].auto_restart = not self.sources[source].auto_restart
                return self.sources[source].auto_restart
        return False

    def get_log(self, source: str, lines: int = 100) -> str:
        """Get recent log lines for a source."""
        log_file = SCRIPTS_DIR / f"{source}_ingestion.log"
        if not log_file.exists():
            return "No log file found."

        try:
            with open(log_file, "r") as f:
                all_lines = f.readlines()
                return "".join(all_lines[-lines:])
        except Exception as e:
            return f"Error reading log: {e}"


# Global manager instance
manager = IngestionManager()

# HTML Template
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Data Ingestion Dashboard</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            padding: 20px;
            min-height: 100vh;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 {
            text-align: center;
            margin-bottom: 10px;
            color: #00d4ff;
        }
        .subtitle {
            text-align: center;
            color: #888;
            margin-bottom: 30px;
        }
        .stats-bar {
            display: flex;
            justify-content: center;
            gap: 40px;
            margin-bottom: 30px;
            padding: 15px;
            background: #16213e;
            border-radius: 10px;
        }
        .stat {
            text-align: center;
        }
        .stat-value {
            font-size: 2em;
            font-weight: bold;
            color: #00d4ff;
        }
        .stat-label {
            color: #888;
            font-size: 0.9em;
        }
        .api-status {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.85em;
        }
        .api-healthy { background: #0f5132; color: #75b798; }
        .api-unhealthy { background: #842029; color: #f5c2c7; }

        .sources-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
        }
        .source-card {
            background: #16213e;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #0f3460;
        }
        .source-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }
        .source-name {
            font-size: 1.2em;
            font-weight: bold;
        }
        .source-status {
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 0.8em;
            text-transform: uppercase;
        }
        .status-idle { background: #495057; }
        .status-downloading { background: #0d6efd; animation: pulse 2s infinite; }
        .status-uploading { background: #6f42c1; animation: pulse 2s infinite; }
        .status-completed { background: #198754; }
        .status-error { background: #dc3545; }
        .status-restarting { background: #fd7e14; animation: pulse 1s infinite; }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.7; }
        }

        .progress-section {
            margin-bottom: 15px;
        }
        .progress-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 5px;
            font-size: 0.9em;
            color: #aaa;
        }
        .progress-bar {
            height: 8px;
            background: #0f3460;
            border-radius: 4px;
            overflow: hidden;
        }
        .progress-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }
        .progress-download { background: linear-gradient(90deg, #0d6efd, #00d4ff); }
        .progress-upload { background: linear-gradient(90deg, #6f42c1, #e040fb); }

        .source-actions {
            display: flex;
            gap: 10px;
            margin-top: 15px;
        }
        .btn {
            flex: 1;
            padding: 8px 16px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.9em;
            transition: all 0.2s;
        }
        .btn-start {
            background: #198754;
            color: white;
        }
        .btn-start:hover { background: #157347; }
        .btn-stop {
            background: #dc3545;
            color: white;
        }
        .btn-stop:hover { background: #bb2d3b; }
        .btn-log {
            background: #6c757d;
            color: white;
        }
        .btn-log:hover { background: #5c636a; }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .auto-restart-toggle {
            display: flex;
            align-items: center;
            gap: 8px;
            margin-top: 10px;
            font-size: 0.85em;
            color: #aaa;
        }
        .toggle-switch {
            position: relative;
            width: 40px;
            height: 20px;
        }
        .toggle-switch input {
            opacity: 0;
            width: 0;
            height: 0;
        }
        .toggle-slider {
            position: absolute;
            cursor: pointer;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background-color: #495057;
            transition: 0.3s;
            border-radius: 20px;
        }
        .toggle-slider:before {
            position: absolute;
            content: "";
            height: 14px;
            width: 14px;
            left: 3px;
            bottom: 3px;
            background-color: white;
            transition: 0.3s;
            border-radius: 50%;
        }
        input:checked + .toggle-slider {
            background-color: #198754;
        }
        input:checked + .toggle-slider:before {
            transform: translateX(20px);
        }

        .error-message {
            color: #f5c2c7;
            font-size: 0.8em;
            margin-top: 8px;
            padding: 5px 10px;
            background: rgba(220, 53, 69, 0.2);
            border-radius: 4px;
        }
        .retry-info {
            color: #fd7e14;
            font-size: 0.8em;
            margin-top: 5px;
        }

        .last-updated {
            text-align: center;
            color: #666;
            margin-top: 20px;
            font-size: 0.85em;
        }
        .refresh-info {
            text-align: center;
            color: #888;
            margin-top: 10px;
        }

        .modal {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.8);
            justify-content: center;
            align-items: center;
            z-index: 1000;
        }
        .modal.active { display: flex; }
        .modal-content {
            background: #16213e;
            padding: 20px;
            border-radius: 12px;
            width: 90%;
            max-width: 800px;
            max-height: 80vh;
        }
        .modal-header {
            display: flex;
            justify-content: space-between;
            margin-bottom: 15px;
        }
        .modal-close {
            background: none;
            border: none;
            color: #aaa;
            font-size: 1.5em;
            cursor: pointer;
        }
        .log-content {
            background: #0a0a1a;
            padding: 15px;
            border-radius: 8px;
            font-family: monospace;
            font-size: 0.85em;
            white-space: pre-wrap;
            overflow-y: auto;
            max-height: 60vh;
            color: #0f0;
        }

        .limit-input {
            width: 80px;
            padding: 5px;
            border: 1px solid #0f3460;
            border-radius: 4px;
            background: #0a0a1a;
            color: #eee;
            text-align: center;
        }
        .limit-label {
            font-size: 0.8em;
            color: #888;
            margin-bottom: 10px;
        }

        .failed-count {
            color: #dc3545;
            font-size: 0.85em;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Data Ingestion Dashboard</h1>
        <p class="subtitle">RAG Chatbot Data Pipeline Status (with Auto-Restart)</p>

        <div class="stats-bar">
            <div class="stat">
                <div class="stat-value" id="total-docs">-</div>
                <div class="stat-label">Total Documents</div>
            </div>
            <div class="stat">
                <div class="stat-value" id="total-chunks">-</div>
                <div class="stat-label">Total Chunks</div>
            </div>
            <div class="stat">
                <span class="api-status" id="api-status">Checking...</span>
            </div>
        </div>

        <div class="sources-grid" id="sources-grid">
            <!-- Source cards will be inserted here -->
        </div>

        <p class="last-updated">Last updated: <span id="last-updated">-</span></p>
        <p class="refresh-info">Auto-refresh every 10 seconds | <a href="#" onclick="refreshData()" style="color: #00d4ff;">Refresh now</a></p>
    </div>

    <div class="modal" id="log-modal">
        <div class="modal-content">
            <div class="modal-header">
                <h3 id="log-title">Log</h3>
                <button class="modal-close" onclick="closeLogModal()">&times;</button>
            </div>
            <pre class="log-content" id="log-content">Loading...</pre>
        </div>
    </div>

    <script>
        let refreshTimer;

        function createSourceCard(source) {
            const errorHtml = source.error_message ?
                `<div class="error-message">${source.error_message}</div>` : '';
            const retryHtml = source.retry_count > 0 ?
                `<div class="retry-info">Retries: ${source.retry_count}/3</div>` : '';
            const failedHtml = source.failed_count > 0 ?
                `<span class="failed-count">(${source.failed_count} failed)</span>` : '';

            return `
                <div class="source-card" id="card-${source.name}">
                    <div class="source-header">
                        <span class="source-name">${source.display_name}</span>
                        <span class="source-status status-${source.status}">${source.status}</span>
                    </div>

                    <div class="progress-section">
                        <div class="progress-label">
                            <span>Download</span>
                            <span>${source.download_completed} / ${source.download_total || '?'} (${source.download_percent}%)</span>
                        </div>
                        <div class="progress-bar">
                            <div class="progress-fill progress-download" style="width: ${source.download_percent}%"></div>
                        </div>
                    </div>

                    <div class="progress-section">
                        <div class="progress-label">
                            <span>Uploaded to API ${failedHtml}</span>
                            <span>${source.upload_completed} documents</span>
                        </div>
                        <div class="progress-bar">
                            <div class="progress-fill progress-upload" style="width: ${Math.min(source.upload_percent, 100)}%"></div>
                        </div>
                    </div>

                    ${errorHtml}
                    ${retryHtml}

                    <div class="limit-label">
                        Limit: <input type="number" class="limit-input" id="limit-${source.name}" value="0" min="0" max="100000">
                        <span style="margin-left: 10px; color: #888;">(0 = download all)</span>
                    </div>

                    <div class="auto-restart-toggle">
                        <label class="toggle-switch">
                            <input type="checkbox" ${source.auto_restart ? 'checked' : ''} onchange="toggleAutoRestart('${source.name}')">
                            <span class="toggle-slider"></span>
                        </label>
                        <span>Auto-restart on failure</span>
                    </div>

                    <div class="source-actions">
                        <button class="btn btn-start" onclick="startIngestion('${source.name}')" ${source.is_running ? 'disabled' : ''}>
                            ${source.status === 'error' ? 'Retry' : 'Start'}
                        </button>
                        <button class="btn btn-stop" onclick="stopIngestion('${source.name}')" ${!source.is_running ? 'disabled' : ''}>
                            Stop
                        </button>
                        <button class="btn btn-log" onclick="showLog('${source.name}')">
                            Log
                        </button>
                    </div>
                </div>
            `;
        }

        async function refreshData() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();

                // Update stats
                document.getElementById('total-docs').textContent = data.api_stats.documents.toLocaleString();
                document.getElementById('total-chunks').textContent = data.api_stats.chunks.toLocaleString();

                const apiStatus = document.getElementById('api-status');
                if (data.api_stats.api_healthy) {
                    apiStatus.textContent = 'API Healthy';
                    apiStatus.className = 'api-status api-healthy';
                } else {
                    apiStatus.textContent = 'API Offline';
                    apiStatus.className = 'api-status api-unhealthy';
                }

                // Update source cards
                const grid = document.getElementById('sources-grid');
                grid.innerHTML = data.sources.map(createSourceCard).join('');

                // Update timestamp
                document.getElementById('last-updated').textContent = new Date().toLocaleTimeString();

            } catch (error) {
                console.error('Error refreshing data:', error);
            }
        }

        async function startIngestion(source) {
            const limit = document.getElementById(`limit-${source}`).value || 100;
            try {
                await fetch(`/api/start/${source}?limit=${limit}`, { method: 'POST' });
                setTimeout(refreshData, 1000);
            } catch (error) {
                alert('Error starting ingestion: ' + error);
            }
        }

        async function stopIngestion(source) {
            try {
                await fetch(`/api/stop/${source}`, { method: 'POST' });
                setTimeout(refreshData, 1000);
            } catch (error) {
                alert('Error stopping ingestion: ' + error);
            }
        }

        async function toggleAutoRestart(source) {
            try {
                await fetch(`/api/toggle-auto-restart/${source}`, { method: 'POST' });
            } catch (error) {
                console.error('Error toggling auto-restart:', error);
            }
        }

        async function showLog(source) {
            document.getElementById('log-title').textContent = `${source} Log`;
            document.getElementById('log-modal').classList.add('active');

            try {
                const response = await fetch(`/api/log/${source}`);
                const data = await response.json();
                document.getElementById('log-content').textContent = data.log || 'No log content.';
            } catch (error) {
                document.getElementById('log-content').textContent = 'Error loading log: ' + error;
            }
        }

        function closeLogModal() {
            document.getElementById('log-modal').classList.remove('active');
        }

        // Initial load
        refreshData();

        // Auto-refresh every 10 seconds (more frequent for better monitoring)
        refreshTimer = setInterval(refreshData, 10000);

        // Close modal on escape
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') closeLogModal();
        });
    </script>
</body>
</html>
"""


@app.route('/')
def dashboard():
    return render_template_string(DASHBOARD_HTML)


@app.route('/api/status')
def get_status():
    manager.update_all_statuses()
    return jsonify({
        "sources": [s.to_dict() for s in manager.sources.values()],
        "api_stats": manager.api_stats,
    })


@app.route('/api/start/<source>', methods=['POST'])
def start_source(source):
    limit = request.args.get('limit', 100, type=int)
    if source not in manager.sources:
        return jsonify({"error": "Unknown source"}), 400

    success = manager.start_ingestion(source, limit)
    return jsonify({"success": success})


@app.route('/api/stop/<source>', methods=['POST'])
def stop_source(source):
    if source not in manager.sources:
        return jsonify({"error": "Unknown source"}), 400

    success = manager.stop_ingestion(source)
    return jsonify({"success": success})


@app.route('/api/toggle-auto-restart/<source>', methods=['POST'])
def toggle_auto_restart(source):
    if source not in manager.sources:
        return jsonify({"error": "Unknown source"}), 400

    enabled = manager.toggle_auto_restart(source)
    return jsonify({"auto_restart": enabled})


@app.route('/api/log/<source>')
def get_log(source):
    if source not in manager.sources:
        return jsonify({"error": "Unknown source"}), 400

    log = manager.get_log(source)
    return jsonify({"log": log})


def main():
    print("=" * 50)
    print("  Data Ingestion Dashboard")
    print("  (with Auto-Restart & Retry)")
    print("=" * 50)
    print(f"\n  Open in browser: http://localhost:5050\n")
    print(f"  API URL: {API_URL}")
    print(f"  Downloads dir: {DOWNLOADS_DIR}")
    print(f"  Auto-refresh: every 10 seconds")
    print(f"  Max retries: {MAX_RETRIES}")
    print("\n  Press Ctrl+C to stop\n")
    print("=" * 50)

    # Ensure downloads directory exists
    DOWNLOADS_DIR.mkdir(exist_ok=True)

    app.run(host='127.0.0.1', port=5050, debug=False)


if __name__ == "__main__":
    main()
