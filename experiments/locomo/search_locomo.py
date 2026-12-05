from openai import OpenAI
import json
from tqdm import tqdm
import datetime
import time
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src"))
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import argparse
import sqlite3
import pickle

from hybrimem.factory.text_embedder.huggingface import TextEmbedderHuggingface
from hybrimem.factory.text_embedder.openai import TextEmbedderOpenAI
from hybrimem.configs.text_embedder.base_config import BaseTextEmbedderConfig

from prompts import ANSWER_PROMPT, ANSWER_PROMPT_StructMem, KG_ENTITY_EXTRACT_PROMPT
from retrievers import QdrantEntryLoader, VectorRetriever, format_related_memories
from llm_judge import evaluate_llm_judge

# ============ Configuration ============
LOGS_ROOT = "./logs"
RUN_TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LOG_DIR = os.path.join(LOGS_ROOT, f"hybrimem_locomo_{RUN_TIMESTAMP}")
os.makedirs(RUN_LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(RUN_LOG_DIR, 'evaluation.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ultimate_eval")

# Default paths
DEFAULT_DATA_PATH = '/path/to/data/locomo10.json'
DEFAULT_QDRANT_DIR = './qdrant_post_update'
DEFAULT_EMBEDDING_MODEL_PATH = '/path/to/models/all-MiniLM-L6-v2'
DEFAULT_RESULTS_DIR = './results/evaluation'
DEFAULT_RETRIEVAL_LIMIT = 15


# ============ Dataset Parsing ============
def parse_locomo_dataset(data_path: str) -> List[Dict]:
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    samples = []
    for item in data:
        sample = {'sample_id': item['sample_id'], 'conversation': item['conversation'], 'qa': []}
        for qa_item in item.get('qa', []):
            answer = qa_item.get('answer') or qa_item.get('adversarial_answer', '')
            sample['qa'].append({'question': qa_item['question'], 'answer': answer, 'category': qa_item['category']})
        samples.append(sample)
    return samples


# ============ Base Retrieval Strategies ============
def retrieve_combined(entries: List[Dict], retriever: VectorRetriever, question: str, total_limit: int) -> List[Dict]:
    combined = retriever.retrieve(entries, question, limit=total_limit)
    for entry in combined:
        payload = entry.get('payload', {})
        entry['_retrieved_speaker'] = payload.get('speaker_name', 'Unknown')
    return combined


def retrieve_summaries(summaries: List[Dict], retriever: VectorRetriever, question: str, limit: int) -> List[Dict]:
    if not summaries:
        return []
    return retriever.retrieve(summaries, question, limit=limit)


# ============ Knowledge graph (KG) multi-hop augmentation ============
def extract_entities_from_query(query_text: str, client: OpenAI, model_name: str) -> Tuple[List[str], Dict]:
    token_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'api_calls': 0}
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": KG_ENTITY_EXTRACT_PROMPT.format(question=query_text)}],
            temperature=0.0,
            response_format={"type": "json_object"}
        )
        if hasattr(response, 'usage') and response.usage:
            token_usage['prompt_tokens'] = response.usage.prompt_tokens
            token_usage['completion_tokens'] = response.usage.completion_tokens
            token_usage['total_tokens'] = response.usage.total_tokens
            token_usage['api_calls'] = 1

        data = json.loads(response.choices[0].message.content)
        entities = data.get("entities", []) if isinstance(data, dict) else data
        if isinstance(data, list):
            entities = data
        return [str(e).strip() for e in entities if str(e).strip()], token_usage
    except Exception:
        return [], token_usage


def retrieve_multihop_kg_relations(qdrant_dir: str, sample_id: str, query_entities: List[str]) -> Tuple[
    List[str], List[str]]:
    kg_db_path = os.path.join(qdrant_dir, sample_id, "kg_relations.sqlite")
    if not os.path.exists(kg_db_path):
        return [], []

    conn = sqlite3.connect(kg_db_path)
    cursor = conn.cursor()
    trace_paths = []
    linked_mem_ids = set()

    for entity in query_entities:  # First hop: find all triples mentioning the query entity
        cursor.execute("SELECT id, subject, relation, object, memory_id FROM kg WHERE subject LIKE ? OR object LIKE ?",
                       (f"%{entity}%", f"%{entity}%"))
        hop1_triples = cursor.fetchall()
        neighbors = set()
        for _, sub, rel, obj, mem_id in hop1_triples:
            path_str = f"[{sub}] -> ({rel}) -> [{obj}]"
            if path_str not in trace_paths: trace_paths.append(path_str)
            if mem_id: linked_mem_ids.add(mem_id)
            if entity.lower() in sub.lower():
                neighbors.add(obj)
            else:
                neighbors.add(sub)

        for nb in list(neighbors)[:3]:  # Second hop: expand up to three neighbors of the first-hop entity
            cursor.execute(
                "SELECT id, subject, relation, object, memory_id FROM kg WHERE (subject = ? OR object = ?) AND (subject != ? AND object != ?)",
                (nb, nb, entity, entity))
            hop2_triples = cursor.fetchall()
            for _, sub, rel, obj, mem_id in hop2_triples:
                path_str = f"[{nb}] -> ({rel}) -> [{obj}]"
                if path_str not in trace_paths: trace_paths.append(path_str)
                if mem_id: linked_mem_ids.add(mem_id)
    conn.close()
    return trace_paths, list(linked_mem_ids)


def get_memories_by_ids(qdrant_dir: str, sample_id: str, memory_ids: List[str]) -> List[Dict]:
    storage_sqlite = os.path.join(qdrant_dir, sample_id, 'collection', sample_id, 'storage.sqlite')
    if not os.path.exists(storage_sqlite) or not memory_ids: return []
    points = []
    try:
        conn = sqlite3.connect(storage_sqlite)
        placeholders = ','.join('?' for _ in memory_ids)
        cur = conn.execute(f"SELECT point FROM points WHERE id IN ({placeholders})", memory_ids)
        for row in cur:
            blob = row[0]
            obj = pickle.loads(blob)
            item = obj if isinstance(obj, dict) else getattr(obj, '__dict__', {})
            if 'payload' not in item and 'point' in item: item['payload'] = item['point'].get('payload', {})
            item['_retrieved_speaker'] = item.get('payload', {}).get('speaker_name', 'Unknown')
            points.append(item)
        conn.close()
    except Exception:
        pass
    return points


def retrieve_kg_augmented(         # Hybrid vector + graph retrieval
        entries: List[Dict], retriever: VectorRetriever, question: str,
        total_limit: int, qdrant_dir: str, sample_id: str,
        llm_client: OpenAI, llm_model: str
) -> Tuple[List[Dict], List[str], Dict]:
    entities, token_usage = extract_entities_from_query(question, llm_client, llm_model)
    kg_memories = []
    trace_paths = []

    if entities:
        trace_paths, linked_ids = retrieve_multihop_kg_relations(qdrant_dir, sample_id, entities)
        if linked_ids:
            kg_memories = get_memories_by_ids(qdrant_dir, sample_id, linked_ids)

    vector_retrieved = retrieve_combined(entries, retriever, question, total_limit)
    final_retrieved = []
    seen_ids = set()

    # Vector similarity quota (~70% of the budget)
    vec_limit = max(1, int(total_limit * 0.7))
    for entry in vector_retrieved[:vec_limit]:
        eid = str(entry.get('id'))
        if eid not in seen_ids:    # Prevent the same memory from appearing twice
            seen_ids.add(eid)
            final_retrieved.append(entry)

    # Graph-linked quota (~30% of the budget)
    for entry in kg_memories:
        if len(final_retrieved) >= total_limit: break
        eid = str(entry.get('id'))
        if eid not in seen_ids:
            seen_ids.add(eid)
            final_retrieved.append(entry)

    # If the graph has no entries, fill the remaining slots with vector results
    for entry in vector_retrieved[vec_limit:]:
        if len(final_retrieved) >= total_limit: break
        eid = str(entry.get('id'))
        if eid not in seen_ids:
            seen_ids.add(eid)
            final_retrieved.append(entry)

    return final_retrieved[:total_limit], trace_paths, token_usage


# ============ Prompt Construction ============
def format_summaries(summaries: List[Dict]) -> str:
    if not summaries: return "No session summaries available."
    lines = []
    for summary in summaries:
        payload = summary.get('payload', {})
        summary_text = payload.get('summary', payload.get('memory', ''))
        lines.append(f"{summary_text}")
    return "\n".join(lines)


def build_prompt_with_speaker_memories(question: str, retrieved_entries: List[Dict], enable_summary: bool = False,
                                       summaries: Optional[List[Dict]] = None) -> str:
    speaker_groups = {}
    for entry in retrieved_entries:
        speaker_name = entry.get('_retrieved_speaker', entry.get('payload', {}).get('speaker_name', 'Unknown'))
        if speaker_name not in speaker_groups: speaker_groups[speaker_name] = []
        speaker_groups[speaker_name].append(entry)

    speaker_names = list(speaker_groups.keys())
    if len(speaker_names) == 0:
        speaker_1_name, speaker_2_name = "Speaker 1", "Speaker 2"
        speaker_1_memories = speaker_2_memories = "No memories available."
    elif len(speaker_names) == 1:
        speaker_1_name, speaker_2_name = speaker_names[0], "Speaker 2"
        speaker_1_memories = format_related_memories(speaker_groups[speaker_1_name])
        speaker_2_memories = "No memories available."
    else:
        speaker_1_name, speaker_2_name = speaker_names[0], speaker_names[1]
        speaker_1_memories = format_related_memories(speaker_groups[speaker_1_name])
        speaker_2_memories = format_related_memories(speaker_groups[speaker_2_name])

    if enable_summary:
        session_summaries = format_summaries(summaries) if summaries else "No session summaries available."
        prompt = ANSWER_PROMPT_StructMem.format(speaker_1_name=speaker_1_name, speaker_1_memories=speaker_1_memories,
                                                speaker_2_name=speaker_2_name, speaker_2_memories=speaker_2_memories,
                                                session_summaries=session_summaries, question=question)
    else:
        prompt = ANSWER_PROMPT.format(speaker_1_name=speaker_1_name, speaker_1_memories=speaker_1_memories,
                                      speaker_2_name=speaker_2_name, speaker_2_memories=speaker_2_memories,
                                      question=question)
    return prompt


# ============ Sample Processing ============
def process_sample(sample: Dict, entry_loader: QdrantEntryLoader, retriever: VectorRetriever, llm_client: OpenAI,
                   judge_client: OpenAI, llm_model: str, judge_model: str, allow_categories: List[int],
                   total_limit: int, retrieval_mode: str, enable_summary: bool = False, summary_limit: int = 5,
                   qdrant_dir: str = "") -> Dict:
    sample_id = sample['sample_id']
    logger.info(f"\n{'=' * 80}\nProcessing sample: {sample_id}\n{'=' * 80}")
    sample_token_stats = {'total_prompt_tokens': 0, 'total_completion_tokens': 0, 'total_tokens': 0, 'api_calls': 0}

    # Falls back to the SQLite reader in retrievers.py if Qdrant cannot be opened
    entries = entry_loader.load_entries(sample_id, with_vectors=True)
    summaries = []
    if enable_summary:
        summaries = entry_loader.load_summaries(sample_id, with_vectors=True)

    if not entries:
        logger.warning(f"[{sample_id}] Warning: no topic or memory entries found; returning empty results.")
        return {'sample_id': sample_id, 'error': 'No entries loaded', 'results': [], 'token_stats': sample_token_stats}

    qa_results = []
    for qa_idx, qa in enumerate(sample['qa']):
        category = qa['category']
        if int(category) == 5 or category not in allow_categories: continue

        question, reference = qa['question'], qa['answer']
        logger.info(f"\n[{sample_id}] Q: {question}")
        time_start = time.time()

        retrieved_summaries = []
        if enable_summary and summaries:
            retrieved_summaries = retrieve_summaries(summaries, retriever, question, summary_limit)

        trace_paths = []
        # Blend graph-linked and vector-retrieved memories by quota
        if retrieval_mode == 'kg':
            retrieved_entries, trace_paths, kg_tokens = retrieve_kg_augmented(entries, retriever, question, total_limit,
                                                                              qdrant_dir, sample_id, llm_client,
                                                                              llm_model)
            sample_token_stats['total_prompt_tokens'] += kg_tokens['prompt_tokens']
            sample_token_stats['total_completion_tokens'] += kg_tokens['completion_tokens']
            sample_token_stats['total_tokens'] += kg_tokens['total_tokens']
            sample_token_stats['api_calls'] += kg_tokens['api_calls']
        else:
            retrieved_entries = retrieve_combined(entries, retriever, question, total_limit)

        retrieval_time = time.time() - time_start
        if not retrieved_entries: continue

        user_prompt = build_prompt_with_speaker_memories(question, retrieved_entries, enable_summary=enable_summary,
                                                         summaries=retrieved_summaries if enable_summary else None)

        # Prepend the graph reasoning paths to the prompt context
        if retrieval_mode == 'kg' and trace_paths:
            path_context = "Knowledge Graph Reasoning Paths discovered:\n" + "\n".join(
                f"- {p}" for p in trace_paths[:10])
            user_prompt = path_context + "\n\n" + user_prompt

        token_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        try:
            response = llm_client.chat.completions.create(model=llm_model,
                                                          messages=[{"role": "system", "content": user_prompt}],
                                                          temperature=0.0)
            generated_answer = response.choices[0].message.content
            if hasattr(response, 'usage') and response.usage:
                token_usage['prompt_tokens'] = response.usage.prompt_tokens
                token_usage['completion_tokens'] = response.usage.completion_tokens
                token_usage['total_tokens'] = response.usage.total_tokens
                sample_token_stats['total_prompt_tokens'] += token_usage['prompt_tokens']
                sample_token_stats['total_completion_tokens'] += token_usage['completion_tokens']
                sample_token_stats['total_tokens'] += token_usage['total_tokens']
                sample_token_stats['api_calls'] += 1
        except Exception:
            generated_answer = ""

        try:
            label = evaluate_llm_judge(question, reference, generated_answer, client_obj=judge_client,
                                       model_name=judge_model)
            metrics = {'judge_correct': int(label), 'judge_response': 'CORRECT' if int(label) == 1 else 'WRONG'}
        except Exception:
            metrics = {'judge_correct': 0, 'judge_response': ''}

        qa_results.append({
            'question': question, 'prediction': generated_answer, 'reference': reference,
            'category': category, 'retrieved_count': len(retrieved_entries),
            'retrieval_time': retrieval_time, 'metrics': metrics, 'token_usage': token_usage
        })

    return {'sample_id': sample_id, 'results': qa_results, 'token_stats': sample_token_stats}


# ============ Main Execution ============
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument('--qdrant-dir', type=str, default=DEFAULT_QDRANT_DIR)
    parser.add_argument('--output-dir', type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument('--total-limit', type=int, default=DEFAULT_RETRIEVAL_LIMIT)
    parser.add_argument('--retrieval-mode', type=str, choices=['combined', 'kg'], default='kg')
    parser.add_argument('--allow-categories', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--embedder', type=str, choices=['huggingface', 'openai'], default='huggingface')
    parser.add_argument('--embedding-model-path', type=str, default=DEFAULT_EMBEDDING_MODEL_PATH)
    parser.add_argument('--enable-summary', action='store_true', help="Enable StructMem topic summaries")
    parser.add_argument('--summary-limit', type=int, default=5)
    parser.add_argument('--llm-api-key', type=str, required=True)
    parser.add_argument('--llm-base-url', type=str, required=True)
    parser.add_argument('--llm-model', type=str, required=True)
    parser.add_argument('--judge-api-key', type=str, required=True)
    parser.add_argument('--judge-base-url', type=str, required=True)
    parser.add_argument('--judge-model', type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    entry_loader = QdrantEntryLoader(args.qdrant_dir,
                                     summary_suffix="_summary") if args.enable_summary else QdrantEntryLoader(
        args.qdrant_dir)

    if args.embedder == 'openai':
        embedder = TextEmbedderOpenAI(BaseTextEmbedderConfig(model='text-embedding-3-small', api_key=args.llm_api_key,
                                                             openai_base_url=args.llm_base_url, embedding_dims=1536))
    else:
        embedder = TextEmbedderHuggingface(BaseTextEmbedderConfig(model=args.embedding_model_path, embedding_dims=384,
                                                                  model_kwargs={"device": "cuda"}))

    retriever = VectorRetriever(embedder)
    llm_client = OpenAI(api_key=args.llm_api_key, base_url=args.llm_base_url)
    judge_client = OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)

    samples = parse_locomo_dataset(args.dataset)
    all_metrics, total_questions = [], 0

    for sample in tqdm(samples, desc="Evaluating"):
        res = process_sample(sample, entry_loader, retriever, llm_client, judge_client, args.llm_model,
                             args.judge_model, args.allow_categories, args.total_limit, args.retrieval_mode,
                             args.enable_summary, args.summary_limit, args.qdrant_dir)
        for qa in res.get('results', []):
            all_metrics.append(qa['metrics'].get('judge_correct', 0))
            total_questions += 1

        with open(os.path.join(args.output_dir, f"sample_{sample['sample_id']}.json"), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=2)

    if total_questions > 0:
        acc = np.mean(all_metrics)
        logger.info(f"\n{'=' * 50}\nULTIMATE ACCURACY: {acc:.2%} ({sum(all_metrics)}/{total_questions})\n{'=' * 50}")


if __name__ == "__main__":
    main()