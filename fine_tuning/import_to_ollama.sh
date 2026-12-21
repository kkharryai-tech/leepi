#!/bin/bash
#
# Import fine-tuned model to Ollama
#
# Usage:
#   1. Place your GGUF file in this directory
#   2. Run: ./import_to_ollama.sh
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================"
echo "  Import Fine-tuned Model to Ollama"
echo "================================"
echo ""

# Find GGUF file
GGUF_FILE=$(ls *.gguf 2>/dev/null | head -1)

if [ -z "$GGUF_FILE" ]; then
    echo "ERROR: No .gguf file found in this directory."
    echo ""
    echo "Please download your fine-tuned model from Google Colab"
    echo "and place the .gguf file in: $SCRIPT_DIR"
    exit 1
fi

echo "Found GGUF file: $GGUF_FILE"
echo ""

# Update Modelfile with correct filename
if [ -f "Modelfile" ]; then
    # Replace the FROM line with the actual filename
    sed -i.bak "s|FROM ./.*\.gguf|FROM ./$GGUF_FILE|g" Modelfile
    rm -f Modelfile.bak
    echo "Updated Modelfile to use: $GGUF_FILE"
else
    echo "ERROR: Modelfile not found."
    exit 1
fi

echo ""
echo "Creating Ollama model 'llama3-finetuned'..."
echo ""

# Create the model
ollama create llama3-finetuned -f Modelfile

echo ""
echo "================================"
echo "  Model imported successfully!"
echo "================================"
echo ""
echo "Test your model:"
echo "  ollama run llama3-finetuned \"Your test question here\""
echo ""
echo "To use in your RAG chatbot:"
echo "  1. Set USE_FINETUNED_MODEL=true in backend/.env"
echo "  2. Restart the backend"
echo ""
