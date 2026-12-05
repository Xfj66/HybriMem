<div align="center">
  <img src="./figs/framework.png" width="95%" alt="HybriMem architecture" />
</div>
<h1 align="center"> HybriMem: Hybrid Memory-Augmented Generation </h1>

<p align="center">
  <a href="https://github.com/Xfj66/HybriMem/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
  </a>
  <img src="https://img.shields.io/badge/PRs-Welcome-red" alt="PRs Welcome">
  <img src="https://img.shields.io/badge/Python-3.10--3.12-blue" alt="Python">
</p>

---

**HybriMem** is a lightweight and efficient memory management framework designed for Large
Language Models and AI Agents. It provides a simple yet powerful memory storage, retrieval,
and update mechanism to help you quickly build intelligent applications with long-term
memory capabilities.

* 🚀 **Lightweight & Efficient**
  <br> Minimalist design with minimal resource consumption and fast response times

* 🎯 **Easy to Use**
  <br> Simple API design - integrate into your application with just a few lines of code

* 🔌 **Flexible & Extensible**
  <br> Modular architecture supporting custom storage engines and retrieval strategies

* 🌐 **Broad Compatibility**
  <br> Support for cloud APIs (OpenAI, DeepSeek) and local models (Ollama, vLLM, etc.)

<span id='contents'/>

## 📑 Table of Contents

* <a href='#news'>📢 News</a>
* <a href='#reproduction'>🧪 Reproduction Scripts</a>
* <a href='#demo'>🎥 Tutorials</a>
* <a href='#installation'>🔧 Installation</a>
* <a href='#quickstart'>⚡ Quick Start</a>
* <a href='#architecture'>🏗️ Architecture</a>
* <a href='#examples'>💡 Examples</a>
* <a href='#experimental-results'>📁 Experimental Results</a>
* <a href='#configuration'>⚙️ Configuration</a>

<span id='news'/>

## 📢 News

- **[2026-12-05]**: 🚀 **HybriMem** is released. The framework combines a two-level
  chunk retrieval pipeline with topic-aware memory construction and offline consolidation
  for long-term conversational memory.

<span id='reproduction'/>

## 🧪 Reproduction Scripts for LoCoMo & LongMemEval

We provide lightweight, ready-to-run scripts for reproducing results on **LoCoMo**,
**LongMemEval**, and their combined baselines.

| Dataset                  | Description                                                                  | Script                                                                                    |
| :----------------------- | :--------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------- |
| **LongMemEval**          | Run HybriMem on LongMemEval, including evaluation and offline memory update. | [experiments/longmemeval/readme.md](./experiments/longmemeval/readme.md)                  |
| **LoCoMo**               | Scripts for reproducing HybriMem results on LoCoMo.                          | [experiments/locomo/readme.md](./experiments/locomo/readme.md)                            |
| **LongMemEval & LoCoMo** | Unified baseline scripts for running both datasets.                          | [src/hybrimem/memory_toolkits/readme.md](./src/hybrimem/memory_toolkits/readme.md)        |

<span id='demo'/>

## 🎥 Tutorials

Ready-to-use Jupyter notebooks for common scenarios are in the
[`tutorial-notebooks`](./tutorial-notebooks/) directory.

| Scenario | Description | Notebook Link |
| :--- | :--- | :--- |
| **Travel Planning** | A complete guide to building a travel agent with memory. | [HybriMem_Example_travel.ipynb](./tutorial-notebooks/HybriMem_Example_travel.ipynb) |
| **Code Assistant** | A complete guide to building a code agent with memory. | [HybriMem_Example_code.ipynb](./tutorial-notebooks/HybriMem_Example_code.ipynb) |
| **LongMemEval** | A tutorial on how to run evaluations on LongMemEval benchmarks using HybriMem. | [HybriMem_Example_longmemeval.ipynb](./tutorial-notebooks/HybriMem_Example_longmemeval.ipynb) |

<span id='installation'/>

## 🔧 Installation

### Installation Steps

#### Option 1: Install from Source
```bash
# Clone the repository
git clone https://github.com/Xfj66/HybriMem.git
cd HybriMem

# Create virtual environment
conda create -n hybrimem python=3.11 -y
conda activate hybrimem

# Install dependencies
pip install -e .
```

<span id='quickstart'/>

## ⚡ Quick Start

1. Modify the `JUDGE_MODEL`, `LLM_MODEL`, and their respective `API_KEY` and `BASE_URL` in
   the API configuration of your chosen script.
2. Download `LLMLINGUA_MODEL` from
   [microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank](https://huggingface.co/microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank)
   and `EMBEDDING_MODEL` from
   [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
   then update their paths in the script (`Model Paths`).
3. Download the dataset from
   [longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) and
   set its path in the script.

```python
cd experiments/longmemeval
python run_hybrimem_qwen.py
```

<span id='architecture'/>

## 🏗️ Architecture

HybriMem adopts a modular design, breaking down the memory management process into several
pluggable components. The core directory structure exposed to users is:

```text
HybriMem/
├── src/hybrimem/            # Main package
│   ├── __init__.py          # Package initialization
│   ├── configs/             # Configuration files
│   ├── factory/             # Factory methods
│   ├── memory/              # Core memory management
│   └── memory_toolkits/     # Memory toolkits
├── mcp/                     # HybriMem MCP server
├── experiments/             # Experiment scripts
├── dataset/                 # Dataset files
└── examples/                # Examples
```

### 🧩 Supported Backends per Module

| Module (config)                 | Supported backends |
| :---                            | :--- |
| `PreCompressorConfig`           | `llmlingua-2`, `entropy_compress` |
| `TopicSegmenterConfig`          | `llmlingua-2` |
| `MemoryManagerConfig`           | `openai`, `deepseek`, `ollama`, `vllm`, etc. |
| `TextEmbedderConfig`            | `huggingface` |
| `MMEmbedderConfig`              | `huggingface` |
| `RetrieverConfig`               | `qdrant`, `FAISS`, `BM25` |

<span id='examples'/>

## 💡 Examples

### Initialize HybriMem
```python
import os
from datetime import datetime
from hybrimem.memory.hybrimem import HybriMemory

LOGS_ROOT = "./logs"
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_DIR = os.path.join(LOGS_ROOT, RUN_TIMESTAMP)
os.makedirs(RUN_LOG_DIR, exist_ok=True)

API_KEY = 'your_api_key'
API_BASE_URL = 'your_api_base_url'
LLM_MODEL = 'your_model_name'  # e.g. 'gpt-4o-mini' (API) or 'gemma3:latest' (Ollama)
EMBEDDING_MODEL_PATH = '/your/path/to/models/all-MiniLM-L6-v2'
LLMLINGUA_MODEL_PATH = '/your/path/to/models/llmlingua-2-bert-base-multilingual-cased-meetingbank'

config_dict = {
    "pre_compress": True,
    "pre_compressor": {
        "model_name": "llmlingua-2",
        "configs": {
            "llmlingua_config": {
                "model_name": LLMLINGUA_MODEL_PATH,
                "device_map": "cuda",
                "use_llmlingua2": True,
            },
        }
    },
    "topic_segment": True,
    "precomp_topic_shared": True,
    "topic_segmenter": {
        "model_name": "llmlingua-2",
    },
    "messages_use": "user_only",
    "metadata_generate": True,
    "text_summary": True,
    "memory_manager": {
        "model_name": 'openai',  # 'openai' / 'ollama' / ...
        "configs": {
            "model": LLM_MODEL,
            "api_key": API_KEY,
            "max_tokens": 16000,
            "openai_base_url": API_BASE_URL,
        }
    },
    "extract_threshold": 0.1,
    "index_strategy": "embedding",
    "text_embedder": {
        "model_name": "huggingface",
        "configs": {
            "model": EMBEDDING_MODEL_PATH,
            "embedding_dims": 384,
            "model_kwargs": {"device": "cuda"},
        },
    },
    "retrieve_strategy": "embedding",
    "embedding_retriever": {
        "model_name": "qdrant",
        "configs": {
            "collection_name": "my_long_term_chat",
            "embedding_model_dims": 384,
            "path": "./my_long_term_chat",
        }
    },
    "summary_retriever": {
        "model_name": "qdrant",
        "configs": {
            "collection_name": "my_chat_summaries",
            "embedding_model_dims": 384,
            "path": "./my_chat_summaries",
        }
    },
    "update": "offline",
    "logging": {
        "level": "DEBUG",
        "file_enabled": True,
        "log_dir": RUN_LOG_DIR,
    }
}

hybrimem = HybriMemory.from_config(config_dict)
```

### Add Memory
```python
session = {
    "timestamp": "2025-01-10",
    "turns": [
        [
            {"role": "user", "content": "My favorite ice cream flavor is pistachio, and my dog's name is Rex."},
            {"role": "assistant", "content": "Got it. Pistachio is a great choice."}
        ],
    ]
}

for turn_messages in session["turns"]:
    timestamp = session["timestamp"]
    for msg in turn_messages:
        msg["time_stamp"] = timestamp

    store_result = hybrimem.add_memory(
        messages=turn_messages,
        force_segment=True,
        force_extract=True
    )
```

### Offline Update
```python
hybrimem.construct_update_queue_all_entries()
hybrimem.offline_update_all_entries(score_threshold=0.8)
```

### Generate Summaries
```python
summary_result = hybrimem.summarize()
```

### Retrieve Memory
```python
question = "What is the name of my dog?"
related_memories = hybrimem.retrieve(question, limit=5)
print(related_memories)
```

### MCP Server

HybriMem also supports the Model Context Protocol
([MCP](https://modelcontextprotocol.io/docs/getting-started/intro)) server:

```bash
# Running at Root Directory
cd HybriMem

# Environment
pip install '.[mcp]'

# MCP Inspector [Optional]
npx @modelcontextprotocol/inspector python mcp/server.py

# Start API by HTTP (http://127.0.0.1:8000/mcp)
fastmcp run mcp/server.py:mcp --transport http --port 8000
```

The MCP config `json` file of your local client may look like:

```json
{
  "yourMcpServers": {
    "HybriMem": {
      "url": "http://127.0.0.1:8000/mcp",
      "otherParameters": "..."
    }
  }
}
```

<span id='experimental-results'/>

## 📁 Experimental Results

All results below are produced by HybriMem on the LoCoMo benchmark, with two backbone LLMs
and two judge models, reporting both QA accuracy and token/runtime cost.

### Case Study: Flat Retrieval vs. Two-Level Retrieval

HybriMem scores a block summary first and only drills down inside the winning block. With
the same fixed recall quota, the block-filter stage removes topical noise and promotes the
single decisive chunk to rank 1.

<div align=center><img src="./figs/case_study.png" width="85%" /></div>

<p align="center"><sub><b>Case study.</b> Flat top-<i>K</i> retrieval misses the answer chunk (rank 18) under a fixed quota; two-level block filtering recovers it at rank 1 with no additional quota.</sub></p>

### Efficiency: Online Cost vs. Accuracy

<div align=center><img src="./figs/online_cost.png" width="85%" /></div>

<p align="center"><sub><b>Online QA cost.</b> HybriMem keeps accuracy (75.52% / 71.88%) while using roughly half of the online QA tokens of dynamic compression (402 → 196, 911 → 567).</sub></p>

### LoCoMo

#### Overview

backbone: `gpt-4o-mini`, judge model: `gpt-4o-mini` & `qwen2.5-32b-instruct`

| Method             | ACC(%) gpt-4o-mini | ACC(%) qwen2.5-32b-instruct | Memory-Con Tokens(k) Total | QA Tokens(k) total | Total(k)     | Calls  | Runtime(s) total |
|-------------------|--------------------|------------------------------|-----------------------------|---------------------|--------------|--------|------------------|
| FullText          | 73.83              | 73.18                        | –                           | 54,884.479          | 54,884.479   | –      | 6,971           |
| NaiveRAG          | 63.64              | 63.12                        | –                           | 3,870.187           | 3,870.187    | –      | 1,884           |
| A-MEM             | 64.16              | 60.71                        | 11,494.344                  | 10,170.567          | 21,664.907   | 11,754 | 67,084          |
| MemoryOS(eval)    | 58.25              | 61.04                        | 2,870.036                   | 7,649.343           | 10,519.379   | 5,534  | 26,129          |
| MemoryOS(pypi)    | 54.87              | 55.91                        | 5,264.801                   | 6,126.111           | 11,390.004   | 10,160 | 37,912          |
| Mem0              | 36.49              | 37.01                        | 24,304.872                  | 1,488.618           | 25,793.490   | 19,070 | 120,175         |
| Mem0(api)         | 61.69              | 61.69                        | 68,347.720                  | 4,169.909           | 72,517.629   | 6,022  | 10,445          |
| Mem0-g(api)       | 60.32              | 59.48                        | 69,684.818                  | 4,389.147           | 74,073.965   | 6,022  | 10,926          |

backbone: `qwen3-30b-a3b-instruct-2507`, judge model: `gpt-4o-mini` & `qwen2.5-32b-instruct`

| Method             | ACC(%) gpt-4o-mini | ACC(%) qwen2.5-32b-instruct | Memory-Con Tokens(k) Total | QA Tokens(k) total | Total(k)     | Calls  | Runtime(s) total |
|-------------------|--------------------|------------------------------|-----------------------------|---------------------|--------------|--------|------------------|
| FullText          | 74.87              | 74.35                        | –                           | 60,873.076          | 60,873.076   | –      | 10,555           |
| NaiveRAG          | 66.95              | 64.68                        | –                           | 4,271.052           | 4,271.052    | –      | 1,252            |
| A-MEM             | 56.10              | 54.81                        | 16,267.997                  | 17,340.881          | 33,608.878   | 11,754 | 69,339           |
| MemoryOS(eval)    | 61.04              | 59.81                        | 3,615.087                   | 9,703.169           | 11,946.442   | 4,147  | 13,710           |
| MemoryOS(pypi)    | 51.30              | 51.95                        | 6,663.527                   | 7,764.991           | 14,428.518   | 10,046 | 20,830           |
| Mem0              | 43.31              | 43.25                        | 17,994.035                  | 1,765.570           | 19,759.605   | 16,145 | 46,500           |

#### Performance metrics

backbone: `gpt-4o-mini`, judge model: `gpt-4o-mini`

| Method | Overall ↑ | Multi | Open | Single | Temp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FullText         | 73.83 | 68.79 | 56.25 | 86.56 | 50.16 |
| NaiveRAG         | 63.64 | 55.32 | 47.92 | 70.99 | 56.39 |
| A-MEM            | 64.16 | 56.03 | 31.25 | 72.06 | 60.44 |
| MemoryOS(eval)   | 58.25 | 56.74 | 45.83 | 67.06 | 40.19 |
| MemoryOS(pypi)   | 54.87 | 52.13 | 43.75 | 63.97 | 36.76 |
| Mem0             | 36.49 | 30.85 | 34.38 | 38.41 | 37.07 |
| Mem0(api)        | 61.69 | 56.38 | 43.75 | 66.47 | 59.19 |
| Mem0-g(api)      | 60.32 | 54.26 | 39.58 | 65.99 | 57.01 |

backbone: `qwen3-30b-a3b-instruct-2507`, judge model: `gpt-4o-mini`

| Method | Overall ↑ | Multi | Open | Single | Temp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FullText         | 74.87 | 69.86 | 57.29 | 87.40 | 51.71 |
| NaiveRAG         | 66.95 | 62.41 | 57.29 | 76.81 | 47.98 |
| A-MEM            | 56.10 | 57.45 | 43.75 | 67.90 | 27.73 |
| MemoryOS(eval)   | 61.04 | 62.77 | 51.04 | 72.29 | 33.02 |
| MemoryOS(pypi)   | 51.30 | 52.48 | 40.62 | 61.59 | 26.48 |
| Mem0             | 43.31 | 42.91 | 46.88 | 46.37 | 34.58 |
| Mem0(api)        | 61.69 | 54.26 | 46.88 | 67.66 | 57.01 |
| Mem0-g(api)      | 59.48 | 55.32 | 42.71 | 65.04 | 53.58 |

<span id='configuration'/>

## ⚙️ Configuration

All behaviors of HybriMem are controlled via the `BaseMemoryConfigs` configuration class.
Users can customize pre-processing, memory extraction, retrieval strategy, and update
mechanisms through a custom configuration. Key options include `pre_compress`,
`topic_segment`, `messages_use`, `metadata_generate`, `text_summary`, `memory_manager`,
`extract_threshold`, `index_strategy`, `retrieve_strategy`, `update`, and `logging`.
