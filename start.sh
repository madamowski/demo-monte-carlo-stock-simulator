#!/bin/bash

# Start script for Monte Carlo Stock Simulator

set -e  # Exit on error

# Set default port
APP_PORT=${APP_PORT:-3000}

echo "📈 Starting Monte Carlo Stock Simulator..."

# Activate virtual environment
if [ -d ".venv" ]; then
    echo "🐍 Activating virtual environment..."
    source .venv/bin/activate
else
    echo "⚠️  Virtual environment not found. Creating one..."
    uv venv
    source .venv/bin/activate
    echo "📦 Installing dependencies..."
    export UV_CACHE_DIR=/tmp/uv-cache
    uv pip install yfinance numpy pandas streamlit matplotlib ipykernel
fi

# Start Streamlit app
echo "✨ Starting Streamlit app on http://0.0.0.0:${APP_PORT}"
echo "📊 Configure parameters in sidebar and click 'Run Simulation'"
echo ""
streamlit run app.py \
    --server.port=${APP_PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
