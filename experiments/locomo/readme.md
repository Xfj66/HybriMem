# HybriMem Evaluation Scripts

Evaluation scripts for building and searching memory collections on the LoCoMo dataset.

> **Note.** The code paths in this repository were developed on an AutoDL remote
> environment; edit the `/root/autodl-tmp/...` paths below to match your own machine.

## Overview

This repository contains two main scripts:

- **`add_locomo.py`**: Build memory collections from conversation data
- **`search_locomo.py`**: Retrieve memories and evaluate QA performance

## Quick Start

### Step 1: Build Memory Collections

Process conversations and build memory collections with vector embeddings:

```bash
CUDA_VISIBLE_DEVICES=0 nohup python add_locomo.py \
    > build_memory.log 2>&1 &
```

**StructMem Mode**: To enable StructMem, using the following command:
```bash
CUDA_VISIBLE_DEVICES=0 nohup python add_locomo.py \
    --extraction_mode event \
    --enable_summary \
    --summary_time_window 3600 \
    --summary_top_k 15 \
    > build_memory.log 2>&1 &
```

**Configuration**: Edit the configuration section in `add_locomo.py` before running:
- API keys and models
- Model paths (LLMlingua, embedding models)
- Dataset path
- Output directories
- Number of parallel workers

**Output**: 
- `./qdrant_pre_update/` - Memory state before updates
- `./qdrant_post_update/` - Memory state after updates
- `./logs/` - Detailed logs for each sample

### Step 2: Evaluate with Vector Retrieval

Retrieve relevant memories and evaluate QA performance:

**HybriMem Mode** (without summaries):
```bash
CUDA_VISIBLE_DEVICES=0 nohup python search_locomo.py \
    --dataset /path/to/locomo10.json \
    --qdrant-dir ./qdrant_post_update \
    --output-dir ./results/evaluation_combined_60 \
    --total-limit 60 \
    --retrieval-mode combined \
    --embedder huggingface \
    --embedding-model-path /path/to/all-MiniLM-L6-v2 \
    --llm-api-key sk-xxx \
    --llm-base-url xxx \
    --llm-model gpt-4o-mini \
    --judge-api-key sk-xxx \
    --judge-base-url xxx \
    --judge-model gpt-4o-mini \
    > evaluation.log 2>&1 &
```

**StructMem Mode** (with summaries):
```bash
CUDA_VISIBLE_DEVICES=0 nohup python search_locomo.py \
    --dataset /path/to/locomo10.json \
    --qdrant-dir ./qdrant_post_update \
    --output-dir ./results/evaluation_structmem \
    --total-limit 60 \
    --retrieval-mode combined \
    --enable-summary \
    --summary-limit 5 \
    --embedder huggingface \
    --embedding-model-path /path/to/all-MiniLM-L6-v2 \
    --llm-api-key sk-xxx \
    --llm-base-url xxx \
    --llm-model gpt-4o-mini \
    --judge-api-key sk-xxx \
    --judge-base-url xxx \
    --judge-model gpt-4o-mini \
    > evaluation.log 2>&1 &
```

**Key Arguments**:
- `--retrieval-mode`: `combined` (top-k across speakers) or `per-speaker` (top-k per speaker)
- `--total-limit`: Number of memories to retrieve (for `combined` mode)
- `--limit-per-speaker`: Number of memories per speaker (for `per-speaker` mode)
- `--enable-summary`: Enable summary retrieval (StructMem mode)
- `--summary-limit`: Number of summaries to retrieve (only used with `--enable-summary`)
- `--embedder`: `huggingface` or `openai`

**Note**: We use `--retrieval-mode combined` with `--total-limit 60` for our reported results.

**Output**:
- `./results/sample_*.json` - Per-sample results
- `./results/summary.json` - Aggregate metrics and statistics

## Utilities

- **`retrievers.py`**: Vector retrieval utilities (QdrantEntryLoader, VectorRetriever)
- **`llm_judge.py`**: LLM-based answer evaluation.
- **`prompt.py`**: Prompt templates for answer generation.

These modules are imported by `search_locomo.py` and can be reused in other evaluation scripts.

<span id='results'/>

## 📊 Results on LoCoMo

Evaluation uses the 10 long dialogues of LoCoMo with GPT-4o-mini and
Qwen3-30B-A3B-Instruct-2507 as generation models and GPT-4o-mini as the judge. Each question
is answered from at most 60 recalled memories obtained by topic-guided two-level retrieval
plus graph-assisted recall under the `combined` retrieval mode.

The full comparison with baselines, per-task BLEU/F1, and ablation tables is maintained in
one place: see [**Experimental Results**](../../README.md#-experimental-results) in the main
README.

The scripts above reproduce the HybriMem rows of those tables:

| Setting | Retrieval mode | Total limit | Summary retrieval |
| :--- | :--- | :--- | :--- |
| HybriMem | `combined` | 60 | disabled |
| Knowledge-graph ablation | `combined` | 60 (graph) | disabled |
| Two-level retrieval ablation | `combined` | 60 | disabled |
| Dynamic-compression ablation | `combined` | 60 | disabled |
