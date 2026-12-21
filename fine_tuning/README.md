# Fine-Tuning Pipeline for RAG Chatbot

This guide walks you through fine-tuning Llama 3 8B on your documents using **free** resources (Google Colab).

## Overview

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────┐
│  Your Documents │ ──► │ Generate Q&A │ ──► │ Export JSONL│
└─────────────────┘     └──────────────┘     └──────────────┘
                                                    │
                                                    ▼
┌─────────────────┐     ┌──────────────┐     ┌─────────────┐
│  Use in Chatbot │ ◄── │ Import GGUF  │ ◄── │ Train Colab │
└─────────────────┘     └──────────────┘     └─────────────┘
```

**Total Cost: $0** (uses free Google Colab T4 GPU)

---

## Step 1: Generate Training Data

First, generate Q&A pairs from your documents:

```bash
# Check available training data sources
curl http://localhost:8000/api/training/stats

# Generate training data (runs in background)
curl -X POST http://localhost:8000/api/training/generate \
  -H "Content-Type: application/json" \
  -d '{"max_chunks": 50, "include_chat_history": true, "include_positive_feedback": true}'

# Check progress
curl http://localhost:8000/api/training/progress

# Preview generated data
curl http://localhost:8000/api/training/preview

# Export to JSONL
curl -X POST http://localhost:8000/api/training/export

# Download the file
curl http://localhost:8000/api/training/download -o training_data.jsonl
```

### Training Data Sources

| Source | Quality | Description |
|--------|---------|-------------|
| Chat History | ⭐⭐⭐ Highest | Real user interactions |
| Positive Feedback | ⭐⭐⭐ Highest | User-approved answers |
| Generated Q&A | ⭐⭐ Good | LLM-generated from documents |

**Tip**: Use the app for a while to build up chat history before fine-tuning.

---

## Step 2: Fine-tune on Google Colab

1. **Open the notebook**: [finetune_llama.ipynb](./finetune_llama.ipynb) in Google Colab

2. **Enable GPU**: Runtime → Change runtime type → T4 GPU

3. **Run all cells** in order:
   - Install Unsloth (~2 min)
   - Load Llama 3 8B 4-bit (~1 min)
   - Add LoRA adapters
   - Upload your `training_data.jsonl`
   - Train (~30 min)
   - Export to GGUF (~5 min)
   - Download the model (~5 min)

4. **Download the GGUF file** (about 4-5 GB)

---

## Step 3: Import to Ollama

1. **Place the GGUF file** in this directory (`fine_tuning/`)

2. **Run the import script**:
   ```bash
   cd fine_tuning
   ./import_to_ollama.sh
   ```

   Or manually:
   ```bash
   ollama create llama3-finetuned -f Modelfile
   ```

3. **Test the model**:
   ```bash
   ollama run llama3-finetuned "What topics are covered in the documents?"
   ```

---

## Step 4: Switch Your Chatbot to Use Fine-tuned Model

1. **Update environment**:
   ```bash
   # In backend/.env
   USE_FINETUNED_MODEL=true
   ```

2. **Restart the backend**:
   ```bash
   cd backend
   uvicorn app.main:app --reload
   ```

3. **Verify it's using the new model**:
   The chatbot will now use `llama3-finetuned` instead of `llama3:8b`

---

## Step 5: Measure Improvement

### Run Evaluation

```bash
# Add test cases (do this before fine-tuning as baseline)
curl -X POST http://localhost:8000/api/evaluation/test-cases \
  -H "Content-Type: application/json" \
  -d '{"question": "What is X?", "expected_answer": "X is...", "category": "domain"}'

# Run evaluation
curl -X POST http://localhost:8000/api/evaluation/run

# View history (compare before/after fine-tuning)
curl http://localhost:8000/api/evaluation/history

# Compare two runs
curl "http://localhost:8000/api/evaluation/compare?run_id_1=<before>&run_id_2=<after>"
```

### Track User Feedback

```bash
# View feedback stats
curl http://localhost:8000/api/feedback/stats

# Get positively rated Q&A (use for next training round)
curl http://localhost:8000/api/feedback/positive-examples
```

---

## Training Data Guidelines

| Training Pairs | Expected Improvement |
|----------------|---------------------|
| 100-500 | Noticeable |
| 500-1000 | Good |
| 1000-5000 | Significant |
| 5000+ | Strong specialization |

### Tips for Better Results

1. **Quality over quantity** - 500 good pairs beat 2000 poor ones
2. **Real interactions are best** - Use the app, build chat history
3. **Iterate** - Fine-tune → Use → Collect feedback → Fine-tune again
4. **Diverse questions** - Cover different types and topics

---

## Continuous Improvement Cycle

```
       ┌────────────────────────────────────────┐
       │                                        │
       ▼                                        │
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│ Use Chatbot │ ─► │ Get Feedback│ ─► │ Fine-tune   │
│             │    │ 👍/👎       │    │ Again       │
└─────────────┘    └─────────────┘    └─────────────┘
```

1. Users interact with the chatbot
2. Thumbs up/down collects feedback
3. Positive examples become training data
4. Re-run fine-tuning with new data
5. Model gets smarter each cycle

---

## Files in This Directory

| File | Description |
|------|-------------|
| `finetune_llama.ipynb` | Google Colab notebook |
| `Modelfile` | Ollama model definition |
| `import_to_ollama.sh` | Script to import model |
| `README.md` | This file |
| `*.gguf` | Your fine-tuned model (after download) |

---

## Troubleshooting

### Colab ran out of memory
- Reduce `max_steps` in training config
- Use a smaller dataset
- Make sure you're using a T4 GPU

### Model not found in Ollama
- Check that the GGUF file is in this directory
- Run `ollama list` to see available models
- Re-run `./import_to_ollama.sh`

### Fine-tuned model worse than original
- Need more training data (aim for 500+)
- Training data quality issues
- Try different training parameters

### No training data generated
- Make sure documents are uploaded first
- Check that the backend is running
- Try with chat history and feedback included

---

## API Reference

### Training Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/training/stats` | GET | Training data sources |
| `/api/training/generate` | POST | Start generation |
| `/api/training/progress` | GET | Check progress |
| `/api/training/preview` | GET | Preview data |
| `/api/training/export` | POST | Export to JSONL |
| `/api/training/download` | GET | Download file |
| `/api/training/clear` | DELETE | Clear memory |

### Evaluation Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/evaluation/test-cases` | GET/POST | Manage test cases |
| `/api/evaluation/run` | POST | Run evaluation |
| `/api/evaluation/history` | GET | Evaluation history |
| `/api/evaluation/compare` | GET | Compare runs |

### Feedback Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/feedback` | POST | Submit feedback |
| `/api/feedback/stats` | GET | Feedback statistics |
| `/api/feedback/positive-examples` | GET | Get good Q&A pairs |
