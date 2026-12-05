<div align="center">
  <img src="./figs/framework.png" width="95%" alt="HybriMem architecture" />
</div>
<h1 align="center"> HybriMem: Adaptive Compression and Hybrid Retrieval of Agent Memory for Long-Term Conversations </h1>

<p align="center">
  <a href="https://github.com/Xfj66/HybriMem/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
  </a>
  <img src="https://img.shields.io/badge/PRs-Welcome-red" alt="PRs Welcome">
  <img src="https://img.shields.io/badge/Python-3.10--3.12-blue" alt="Python">
</p>

---

**HybriMem** is a long-term conversational memory method for Large Language Model agents. It
keeps the facts accumulated across sessions and retrieves the evidence needed by later
questions, while keeping the model input small. The method combines **adaptive compression**,
**topic-guided two-level retrieval** and **knowledge-graph-assisted recall**, and moves memory
consolidation and graph construction offline so they stay out of the per-query path.

* 🗜️ **Adaptive Compression**
  <br> The retention rate is adjusted per message by length and entity-related cues, so key
  facts such as dates and names survive compression

* 🔍 **Two-Level Retrieval**
  <br> Topic summaries are matched first and specific memories are selected inside the matched
  blocks, preventing near-duplicate records from exhausting the recall budget

* 🕸️ **Graph-Assisted Recall**
  <br> A knowledge graph links facts scattered across memories through shared entities and
  supplies cross-session evidence over a bounded number of hops

* ⚙️ **Offline Maintenance**
  <br> Memory consolidation and graph construction run offline and are reused across queries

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

- **[2026-12-05]**: 🚀 **HybriMem** is released. It combines adaptive compression,
  topic-guided two-level retrieval and knowledge-graph-assisted recall, with offline memory
  consolidation, for long-term conversational memory.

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

We evaluate on the 10 long dialogues of the **LoCoMo** benchmark (1,540 questions covering
single-hop, multi-hop, temporal and open-domain QA). **GPT-4o-mini** and
**Qwen3-30B-A3B-Instruct-2507** are used as generation models, and **GPT-4o-mini** as the
judge. Semantic vectors are produced by all-MiniLM-L6-v2 (384 dimensions). Compared methods
are FullContext, NaiveRAG, LangMem, A-MEM, Mem0, Mem0Graph and LightMem. The short-term
memory buffer is 512 / 768 tokens under the two generation models; online querying selects
5 topic blocks, recalls at most 60 memories in total, and adds graph-assisted recall.

### Overall performance and construction cost

Table 1 reports overall accuracy and regular memory construction cost; Table 2 reports the
token and call overhead of the question-answering stage.

#### Table 1 · Overall accuracy and regular memory construction cost

| Model | Method | ACC(%) | Summ.In(k) | Summ.Out(k) | Upd.In(k) | Upd.Out(k) | Total(k) | API calls | Runtime(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | FullContext | <b>77.92</b> | – | – | – | – | – | – | – |
|  | NaiveRAG | 67.01 | – | – | – | – | – | – | 881.88 |
|  | LangMem | 55.65 | – | – | 3,267.02 | 89.38 | 3,356.40 | 591.20 | 2,265.04 |
|  | A-MEM | 74.35 | 150.66 | 37.99 | 675.99 | 188.62 | 1,053.26 | 1,175.40 | 4,292.32 |
|  | Mem0 | 59.61 | 493.52 | <b>8.88</b> | 470.66 | 95.98 | 1,069.03 | 816.00 | 1,974.30 |
|  | Mem0Graph | 56.56 | 535.71 | <u>9.60</u> | 502.62 | 103.21 | 1,151.14 | 882.67 | 2,415.86 |
|  | LightMem | 70.52 | <u>98.54</u> | 22.31 | <u>6.66</u> | <u>0.46</u> | <u>127.97</u> | <u>58.04</u> | <b>321.36</b> |
|  | HybriMem (Ours) | <u>75.52</u> | <b>64.68</b> | 9.62 | <b>4.90</b> | <b>0.35</b> | <b>79.56</b> | <b>35.00</b> | <u>373.33</u> |
| Qwen3-30B-A3B-Instruct-2507 | FullContext | 66.45 | – | – | – | – | – | – | – |
|  | NaiveRAG | 50.91 | – | – | – | – | – | – | 658.46 |
|  | LangMem | 28.95 | – | – | 1,481.94 | 486.20 | 1,968.15 | 989.00 | 4,932.28 |
|  | A-MEM | 48.68 | 139.74 | 54.80 | 670.86 | 279.70 | 1,145.09 | 1,051.00 | 3,561.73 |
|  | Mem0 | 49.34 | 526.94 | 63.33 | 1,075.62 | 383.39 | 2,049.27 | 1,702.00 | 5,032.71 |
|  | Mem0Graph | 40.13 | 914.14 | 71.83 | 1,481.94 | 486.20 | 2,954.11 | 2,354.00 | 6,487.76 |
|  | LightMem | <u>68.44</u> | <u>83.97</u> | <u>10.14</u> | <b>7.40</b> | <b>0.62</b> | <b>102.14</b> | <b>31.90</b> | <b>158.86</b> |
|  | HybriMem (Ours) | <b>71.88</b> | <b>83.33</b> | <b>9.91</b> | <u>8.42</u> | <u>0.71</u> | <u>102.36</u> | <u>33.50</u> | <u>188.35</u> |

Comparisons are made column by column within the same generation model; <b>bold</b> marks the best and <u>underline</u> the second-best. Higher ACC is better, lower cost is better. Graph construction cost is reported separately in Table 5.

#### Table 2 · Tokens and calls in the question-answering stage

| Model | Method | Total prompt(k) | Total comp.(k) | Avg prompt/call | Avg comp./call | Total token(k) | API calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | FullContext | 41,726.75 | 9.41 | 27,095.29 | 6.11 | 41,736.16 | 1,540 |
|  | NaiveRAG | 2,963.47 | 10.01 | 1,924.33 | 6.50 | 2,973.48 | 1,540 |
|  | LangMem | 6,871.50 | 9.58 | 4,462.01 | 6.22 | 6,881.08 | 1,540 |
|  | A-MEM | 12,338.18 | 9.05 | 8,011.81 | 5.88 | 12,347.24 | 1,540 |
|  | Mem0 | 2,648.06 | <b>8.71</b> | 1,719.52 | <b>5.66</b> | 2,656.78 | 1,540 |
|  | Mem0Graph | <u>2,646.65</u> | <u>8.78</u> | <u>1,718.60</u> | <u>5.70</u> | <u>2,655.43</u> | 1,540 |
|  | LightMem | 3,991.26 | 10.30 | 2,591.73 | 6.69 | 4,001.57 | 1,540 |
|  | HybriMem (Ours) | <b>1,934.02</b> | 30.74 | <b>627.93</b> | 9.98 | <b>1,964.76</b> | 3,080 |
| Qwen3-30B-A3B-Instruct-2507 | FullContext | 30,944.50 | 31.77 | 20,093.83 | 20.63 | 30,976.27 | 1,540 |
|  | NaiveRAG | 2,963.64 | 36.61 | 1,924.44 | 23.77 | 3,000.25 | 1,540 |
|  | LangMem | 32,069.78 | <u>25.19</u> | 20,824.53 | 16.36 | 32,094.96 | 1,540 |
|  | A-MEM | 14,080.97 | 29.69 | 9,143.49 | 19.28 | 14,110.65 | 1,540 |
|  | Mem0 | <b>2,478.18</b> | 57.57 | <b>1,609.21</b> | 37.38 | <b>2,535.75</b> | 1,540 |
|  | Mem0Graph | <u>2,516.75</u> | 29.89 | <u>1,634.25</u> | 19.41 | <u>2,546.64</u> | 1,540 |
|  | LightMem | 9,169.71 | <b>14.32</b> | 5,954.36 | <b>9.30</b> | 9,184.04 | 1,540 |
|  | HybriMem (Ours) | 5,634.58 | 31.60 | 1,829.41 | <u>10.26</u> | 5,666.18 | 3,080 |

Lower is better for every cost column within the same generation model; <b>bold</b> marks the best and <u>underline</u> the second-best. Per-call averages include entity-extraction and answer-generation calls, excluding the judge.

#### Table 3 · Per-task BLEU, F1 and average input tokens per call

| Model | Method | Multi-hop BLEU | Multi-hop F1 | Temporal BLEU | Temporal F1 | Open-domain BLEU | Open-domain F1 | Single-hop BLEU | Single-hop F1 | Average BLEU | Average F1 | Prompt/call |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | FullContext | <b>9.26</b> | <b>40.82</b> | 5.78 | 21.39 | <b>6.53</b> | <b>30.03</b> | <b>23.16</b> | <b>58.48</b> | <u>15.96</u> | <b>45.74</b> | 27,095 |
|  | NaiveRAG | 6.30 | 28.13 | 3.22 | 13.54 | 4.45 | 20.06 | 21.47 | 52.15 | 13.97 | 37.70 | 1,924 |
|  | LangMem | 5.89 | 27.91 | 5.19 | 23.55 | 4.75 | 19.35 | 14.89 | 38.43 | 10.64 | 32.21 | 4,462 |
|  | A-MEM | <u>7.69</u> | <u>35.49</u> | 9.72 | 37.60 | 5.53 | <u>23.85</u> | <u>22.39</u> | <u>54.52</u> | <b>16.01</b> | <u>45.60</u> | 8,012 |
|  | Mem0 | 7.02 | 32.02 | 6.36 | 25.36 | 4.20 | 18.76 | 16.90 | 43.16 | 12.10 | 35.89 | 1,720 |
|  | Mem0Graph | 6.57 | 28.19 | 6.28 | 23.99 | 3.95 | 16.66 | 16.17 | 41.47 | 11.59 | 33.85 | <u>1,719</u> |
|  | LightMem | 7.19 | 30.41 | <u>11.48</u> | <u>43.09</u> | 5.43 | 19.33 | 15.73 | 47.65 | 12.64 | 41.77 | 2,592 |
|  | HybriMem (Ours) | 7.62 | 32.57 | <b>14.50</b> | <b>49.92</b> | <u>5.56</u> | 23.38 | 19.68 | 50.15 | 15.52 | 45.21 | <b>628</b> |
| Qwen3-30B-A3B-Instruct-2507 | FullContext | 6.02 | <u>32.48</u> | 4.12 | 15.51 | 2.85 | 17.09 | 15.96 | 46.53 | 9.86 | 32.75 | 20,094 |
|  | NaiveRAG | 6.13 | 28.46 | 2.24 | 11.90 | 4.63 | 19.94 | <b>17.47</b> | 46.53 | 11.42 | 34.35 | 1,924 |
|  | LangMem | 1.69 | 7.97 | 1.56 | 9.04 | 2.20 | 19.91 | 8.11 | 23.58 | 4.66 | 16.44 | 20,825 |
|  | A-MEM | 3.85 | 21.74 | 2.72 | 12.40 | 3.17 | 20.61 | 8.07 | 29.30 | 5.46 | 22.85 | 9,143 |
|  | Mem0 | 3.39 | 20.21 | 1.90 | 10.10 | 4.06 | <b>24.98</b> | 11.50 | 32.74 | 6.82 | 23.92 | <b>1,609</b> |
|  | Mem0Graph | 4.07 | 21.41 | 1.98 | 7.24 | 3.83 | 21.81 | 10.30 | 26.34 | 6.41 | 20.26 | <u>1,634</u> |
|  | LightMem | <u>7.90</u> | 31.38 | <u>10.02</u> | <u>31.44</u> | <u>4.84</u> | 21.46 | 15.31 | 46.05 | <u>12.20</u> | <u>38.78</u> | 5,954 |
|  | HybriMem (Ours) | <b>8.02</b> | <b>36.90</b> | <b>13.60</b> | <b>48.70</b> | <b>5.38</b> | <u>22.00</u> | <u>17.11</u> | <b>51.20</b> | <b>13.98</b> | <b>46.24</b> | 1,829 |

Comparisons are made column by column within the same generation model; <b>bold</b> marks the best and <u>underline</u> the second-best. Higher BLEU and F1 are better, and lower Prompt/call is better.

#### Table 4 · Accuracy and regular memory construction cost of different configurations

| Model | Configuration | ACC(%) | Summ.In(k) | Summ.Out(k) | Upd.In(k) | Upd.Out(k) | Total(k) | API calls | Runtime(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | Dynamic compression | <u>75.13</u> | 64.85 | <u>8.63</u> | 5.91 | 0.38 | 79.77 | 36.8 | 460.98 |
|  | Hybrid retrieval | 70.45 | 68.82 | 9.32 | 7.02 | 0.47 | 85.63 | 38.4 | <u>204.58</u> |
|  | Knowledge graph | 67.14 | <b>64.23</b> | <b>8.41</b> | <u>5.43</u> | 0.38 | <b>78.45</b> | <u>36.0</u> | <b>147.01</b> |
|  | HybriMem (Ours) | <b>75.52</b> | <u>64.68</u> | 9.62 | <b>4.90</b> | <b>0.35</b> | <u>79.56</u> | <b>35.0</b> | 373.33 |
| Qwen3-30B-A3B-Instruct-2507 | Dynamic compression | <b>74.16</b> | 88.93 | <b>9.85</b> | <b>5.31</b> | <b>0.43</b> | 104.53 | <b>28.70</b> | 164.13 |
|  | Hybrid retrieval | 70.06 | 83.37 | 10.13 | <u>6.29</u> | <u>0.50</u> | <u>100.30</u> | <u>30.30</u> | <u>157.76</u> |
|  | Knowledge graph | 67.27 | <b>82.11</b> | 10.05 | 6.73 | 0.52 | <b>99.41</b> | 31.00 | <b>148.20</b> |
|  | HybriMem (Ours) | <u>71.88</u> | <u>83.33</u> | <u>9.91</u> | 8.42 | 0.71 | 102.36 | 33.50 | 188.35 |

Higher ACC is better and lower cost is better. <b>Bold</b> marks the best and <u>underline</u> the second-best within the same generation model. Graph extraction cost is excluded here and reported in Table 5.

#### Table 5 · Offline graph extraction cost of different configurations

| Model | Configuration | KG Summ.In(k) | KG Summ.Out(k) | KG triples | KG Total(k) | KG API calls | KG Runtime(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | Knowledge graph | <b>98.67</b> | <b>22.98</b> | 956.60 | <b>121.66</b> | <b>455.10</b> | <u>457.21</u> |
|  | HybriMem (Ours) | <u>107.74</u> | <u>33.12</u> | 1,098.80 | <u>140.86</u> | <u>470.20</u> | <b>401.43</b> |
| Qwen3-30B-A3B-Instruct-2507 | Knowledge graph | <b>294.40</b> | <b>127.29</b> | 5,291.60 | <b>421.69</b> | <b>1,145.20</b> | <u>224.26</u> |
|  | HybriMem (Ours) | <u>296.64</u> | <u>129.51</u> | 5,356.30 | <u>426.15</u> | <u>1,150.50</u> | <b>205.27</b> |

Lower is better for the cost columns within the same generation model; the number of triples reflects only the graph size and is not ranked.

#### Table 6 · Question-answering stage cost of different configurations

| Model | Configuration | Total prompt(k) | Total comp.(k) | Avg prompt/call | Avg comp./call | Avg total/call | Total token(k) | API calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4o-mini | Dynamic compression | 4,009.01 | <u>10.33</u> | 2,603.25 | <u>6.71</u> | 2,609.95 | 4,019.34 | 1,540 |
|  | Hybrid retrieval | 4,067.66 | <b>9.87</b> | 2,641.34 | <b>6.41</b> | 2,647.75 | 4,077.53 | 1,540 |
|  | Knowledge graph | <b>1,879.32</b> | 31.42 | <b>610.17</b> | 10.20 | <b>620.38</b> | <b>1,910.74</b> | 3,080 |
|  | HybriMem (Ours) | <u>1,934.02</u> | 30.74 | <u>627.93</u> | 9.98 | <u>637.91</u> | <u>1,964.76</u> | 3,080 |
| Qwen3-30B-A3B-Instruct-2507 | Dynamic compression | 9,111.29 | <b>13.88</b> | 5,916.42 | <b>9.01</b> | 5,925.44 | 9,125.17 | 1,540 |
|  | Hybrid retrieval | 9,045.81 | <u>14.65</u> | 5,873.90 | <u>9.51</u> | 5,883.41 | 9,060.45 | 1,540 |
|  | Knowledge graph | <b>5,538.86</b> | 32.56 | <b>1,798.33</b> | 10.57 | <b>1,808.91</b> | <b>5,571.41</b> | 3,080 |
|  | HybriMem (Ours) | <u>5,634.58</u> | 31.60 | <u>1,829.41</u> | 10.26 | <u>1,839.66</u> | <u>5,666.18</u> | 3,080 |

Lower is better for every cost column within the same generation model; <b>bold</b> marks the best and <u>underline</u> the second-best.

### Quantitative summary

- With GPT-4o-mini, HybriMem reaches **75.52%** accuracy, 1.17 points above the strongest
  memory baseline A-MEM (74.35%); with Qwen3-30B-A3B-Instruct-2507 it reaches **71.88%**,
  3.44 points above the strongest baseline LightMem (68.44%).
- Regular memory construction consumes **79.56k** and **102.36k** tokens, 37.83% below
  LightMem under GPT-4o-mini and on par under Qwen3.
- Question answering consumes **1,964.76k** and **5,666.18k** tokens, 26.01% below Mem0Graph
  under GPT-4o-mini, with higher accuracy in both settings.
- HybriMem attains the highest temporal F1 under both backbones (**49.92** and **48.70**),
  improving on the best baseline by 6.83 and 17.26 points.

<span id='configuration'/>

## ⚙️ Configuration

All behaviors of HybriMem are controlled via the `BaseMemoryConfigs` configuration class.
Users can customize pre-processing, memory extraction, retrieval strategy, and update
mechanisms through a custom configuration. Key options include `pre_compress`,
`topic_segment`, `messages_use`, `metadata_generate`, `text_summary`, `memory_manager`,
`extract_threshold`, `index_strategy`, `retrieve_strategy`, `update`, and `logging`.
