#!/usr/bin/env bash
# =============================================================================
# Setup script for MedGemma + Ollama project
# Installs Ollama, pulls models, and sets up Python environment
# =============================================================================
set -euo pipefail

echo "=== MedGemma / Kaggle Challenge Setup ==="

# --- 1. Check / Install Ollama ---
if ! command -v ollama &>/dev/null; then
    echo "[1/4] Installing Ollama..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        brew install ollama
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        curl -fsSL https://ollama.com/install.sh | sh
    else
        echo "ERROR: Unsupported OS. Install Ollama manually: https://ollama.com/download"
        exit 1
    fi
else
    echo "[1/4] Ollama already installed: $(ollama --version)"
fi

# --- 2. Start Ollama server (if not running) ---
if ! curl -sf http://localhost:11434/api/tags &>/dev/null; then
    echo "[2/4] Starting Ollama server..."
    ollama serve &
    sleep 3
else
    echo "[2/4] Ollama server already running."
fi

# --- 3. Pull MedGemma models ---
# HF_TOKEN is required for gated models from HuggingFace
if [ -z "${HF_TOKEN:-}" ]; then
    echo ""
    echo "WARNING: HF_TOKEN is not set."
    echo "  Some models may require a Hugging Face token."
    echo "  Get one at: https://huggingface.co/settings/tokens"
    echo "  Then: export HF_TOKEN=hf_your_token_here"
    echo ""
fi

echo "[3/4] Pulling MedGemma models (this may take a while)..."

echo "  -> Pulling MedGemma 27B (Q4_K_M, ~17GB)..."
ollama pull "hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M" || {
    echo "  WARNING: 27B pull failed. You may need HF_TOKEN set."
}

echo "  -> Pulling MedGemma 1.5 4B (F16, ~8GB)..."
ollama pull "MedAIBase/MedGemma1.5:4b" || {
    echo "  WARNING: 4B pull failed."
}

# --- 4. Python environment ---
echo "[4/4] Setting up Python environment..."
cd ollama_model_tests

if command -v uv &>/dev/null; then
    echo "  Using uv..."
    uv sync
else
    echo "  uv not found, installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    uv sync
fi

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Verify models are available:"
echo "  curl http://localhost:11434/api/tags | python3 -m json.tool"
echo ""
echo "Quick test (27B):"
echo '  curl http://localhost:11434/api/chat -d '"'"'{"model":"hf.co/unsloth/medgemma-27b-it-GGUF:Q4_K_M","messages":[{"role":"user","content":"Hello"}],"stream":false}'"'"''
echo ""
echo "Quick test (4B):"
echo '  curl http://localhost:11434/api/chat -d '"'"'{"model":"MedAIBase/MedGemma1.5:4b","messages":[{"role":"user","content":"Hello"}],"stream":false}'"'"''
