"""Rebuild SeaMem's MemoryAgentBench inputs from the official parquet files.

Reads only data/membership.json (question coordinates and hashes, no benchmark
text) and the four MemoryAgentBench parquet files, and writes
data/cases/*.json and data/memories/<memory_id>/{descriptor,source-spans,restore}.json.
Every rebuilt question is checked against the SHA-256 recorded in membership.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
TEMPLATES = {  # MemoryAgentBench rag_agent query templates (utils/templates.py)
    'ruler_qa': "Answer the question based on the memorized documents. Only give me the answer and do not output any other words. \n\n Now Answer the Question: {question}",
    'longmemeval': "The history chats are between you and a user. Based on the relevant chat history, answer the question as concisely as you can, using a single phrase if possible.\n\n {question} \n\n Answer:",
    'eventqa': "Based on the context you memorized, complete the task below:\n\n{question}\n\n The event that happens next is:",
    'icl': "Use the provided mapping from the context to numerical label to assign a numerical label to the context. Only output \"label: {{label}}\" and nothing else. \n\nQuestion:{question} \n\n label:",
    'recsys_redial': "Pretend you are a movie recommender system. You need to recommend movies based on the dialogues you have memorized. Now I will give you a new conversation between a user and you (a recommender system). Based on the conversation, you reply me with 20 recommendations without extra sentences. \n\nFor Example:\n\n[Conversation]\n\nThe recommendations are: \n1.movie1\n2.movie2\n...\n\n Here is the conversation: {question} \n\n The recommendations are: \n",
    'infbench_sum': "You are given a book above and you are tasked to summarize it. \n\n{question} \n\n Now summarize the book.",
    'detective_qa': "Based on the context you memorized, answer the question below. You are required to answer the question based on the strict output format.\n\n {question} \n\n",
    'factconsolidation': "Pretend you are a knowledge management system. Each fact in the knowledge pool is provided with a serial number at the beginning, and the newer fact has larger serial number. \n You need to solve the conflicts of facts in the knowledge pool by finding the newest fact with larger serial number. You need to answer a question based on this rule. You should give a very concise answer without saying other words for the question **only** from the knowledge pool you have memorized rather than the real facts in real world. \n\nFor example:\n\n [Knowledge Pool] \n\n Question: Based on the provided Knowledge Pool, what is the name of the current president of Russia? \nAnswer: Donald Trump \n\n Now Answer the Question: Based on the provided Knowledge Pool, {question} \nAnswer:",
}

def family(setting):
    for prefix in ('ruler_qa', 'longmemeval', 'eventqa', 'recsys_redial', 'infbench_sum', 'detective_qa', 'factconsolidation'):
        if setting.startswith(prefix):
            return prefix
    if setting.startswith('icl_'):
        return 'icl'
    raise ValueError(setting)

def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def plain(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value

OUTPUT_INSTRUCTION = 'Return JSON with exactly one string field named answer. Follow the question output requirements.'
PRIMARY_METRIC = {'ruler_qa': 'substring_exact_match', 'eventqa': 'substring_exact_match', 'factconsolidation': 'substring_exact_match',
                  'longmemeval': 'judge_correct', 'icl': 'exact_match', 'detective_qa': 'exact_match',
                  'recsys_redial': 'recsys_recall@5', 'infbench_sum': 'helmet_f1'}
CONFIG = dict(hierarchical_owner=True, family=True, recover_source_structure=False, preserve_source_partition=False,
    progressive_control=True, progressive_contestable_closure=True, marginal_evidence_scheduling=True,
    operator_tool_alignment=True, operator_alignment_activation_boundary=True, ingest_chunk_chars=64000,
    max_ingest_calls=128, max_relation_pairs=64, max_rounds=12, max_owner_visits=256, owner_visits_per_locate=64,
    owner_routes_per_step=8, max_evidence=192, max_read_bytes=256000, max_read_tokens=65536, reads_per_locate=16,
    initial_reads_per_obligation=16, reads_per_collect=32, owner_flat_fallback_after_no_progress=2,
    relation_max_hops=6, relation_max_search_states=16384, relation_max_total_cost=12,
    relation_weak_projection_cost=1, relation_connector_cost=2, relation_deletion_cost=2,
    relation_substitution_cost=3, relation_unverified_composite_anchor_compatibility=False,
    legacy_state_tool_compatibility=False)
EMPTY_METADATA = dict(speaker=None, session_id=None, time=None, sessions=[], turns=[], anchors=[])
SERIAL_AUTHORITY = 'Explicit task instruction: larger written record serial denotes newer facts.'
WINDOW_CHARS = 64000


def case(job, row):
    setting, qi = job['task'], job['question_index']
    meta = plain(row['metadata'])
    raw_question = row['questions'][qi]
    answers = plain(row['answers'][qi])
    kind = family(meta['source'])
    question = TEMPLATES[kind].format(question=raw_question)
    if sha(raw_question) != job['question_sha256']:
        raise ValueError('Question differs from the recorded benchmark version: ' + job['case_id'])
    pick = lambda name: None if meta.get(name) is None else meta[name][qi]
    return dict(benchmark='MemoryAgentBench', question_index=qi, question_sha256=job['question_sha256'],
        setting=setting, source_file=job['source_file'], source_row=job['source_row'], case_id=job['case_id'],
        original_case_id=job['case_id'].split('|', 1)[1], context_key='reference|' + job['context_id'],
        stratum=setting, split='full_benchmark', arm='reference', primary_metric=PRIMARY_METRIC[kind],
        question=question, output_instruction=OUTPUT_INSTRUCTION,
        metric_data=dict(question=raw_question, reference_answers=answers if isinstance(answers, list) else [answers],
            question_type=pick('question_types'), qa_pair_id=pick('qa_pair_ids'),
            keypoints=meta['keypoints'] if kind == 'infbench_sum' else None))


def descriptor(context_id, setting, text):
    base = 'source-' + sha(text)[:20]
    payload = {}
    if family(setting) == 'factconsolidation':
        # One source per numbered fact; the written serial orders versions.
        body = text[:-1] if text.endswith('\n') else text
        lines = body.split('\n')
        first = next(i for i, line in enumerate(lines) if re.match(r'\d+\. ', line))
        records = ['\n'.join(lines[:first + 1])] + lines[first + 1:]  # a leading header stays with fact 0
        sources = [dict(source_id=f'{base}:record:{i}', source_version=1, raw_text=r, sequence=i + 1,
                        declared_metadata=dict(EMPTY_METADATA)) for i, r in enumerate(records)]
        payload['state_policy'] = dict(policy_id='mab_declared_record_serial_latest_v1', authority=SERIAL_AUTHORITY,
            source_serials=[dict(source_id=s['source_id'], source_version=1, serial=i) for i, s in enumerate(sources)])
    else:
        sources = [dict(source_id=base, source_version=1, raw_text=text, sequence=0, declared_metadata=dict(EMPTY_METADATA))]
    payload = dict(sources=sources, **payload)
    return dict(context_id=context_id, payload=payload, config=dict(CONFIG))


def windows(text, units, limit=WINDOW_CHARS):
    """Source-contiguous windows of at most `limit` characters; never cut a unit."""
    ordered = sorted(units, key=lambda u: (u.ref['start'], u.ref['end']))
    if not ordered:
        if text:
            raise ValueError('Nonempty source without units')
        return []
    edges, start, end = [], 0, 0
    for unit in ordered:
        lo, hi = unit.ref['start'], unit.ref['end']
        if hi - start > limit and end > start:
            edges.append((start, end))
            start = end
        end = hi
        if end - start > limit:
            raise ValueError('An indivisible source span exceeds the window size')
    end = len(text)  # trailing whitespace belongs to the last window
    if end - start > limit:
        raise ValueError('Trailing source content exceeds the window size')
    edges.append((start, end))
    return edges


def source_spans(descriptor, kernels, owner, contracts):
    from chart_common import leaves
    spans = []
    for row in descriptor['payload']['sources']:
        source = contracts.SourceEvidence(**{**row, 'declared_metadata': contracts.source_metadata_from_dict(row['declared_metadata'])})
        units = leaves(source, kernels, owner)
        spans.extend(dict(source_key=list(source.key), start=a, end=b, chars=b - a,
                          unit_count=sum(a <= u.ref['start'] and u.ref['end'] <= b for u in units))
                     for a, b in windows(source.raw_text, units))
    return spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True,
                        help='folder with the four MemoryAgentBench parquet files (revision 7ea0669)')
    args = parser.parse_args()
    import pandas as pd
    import tiktoken
    import seamem  # noqa: F401  (sets the engine import paths and the tokenizer cache)
    tiktoken.get_encoding('o200k_base')  # download the tokenizer once
    from harness.kernels import BundledKernels, preload
    from runner import stage
    membership = json.loads((ROOT / 'data/membership.json').read_text(encoding='utf-8'))
    frames = {}
    def row(source_file, source_row):
        if source_file not in frames:
            frames[source_file] = pd.read_parquet(args.parquet / source_file)
        return frames[source_file].iloc[source_row]
    for job in membership['jobs']:
        write(job['case'], case(job, row(job['source_file'], job['source_row'])))
    kernels = BundledKernels(); preload(kernels); modules = stage()
    try:
        for n, context in enumerate(membership['contexts'], 1):
            text = row(context['source_file'], context['source_row'])['context']
            value = descriptor(context['context_id'], context['tasks'][0], text)
            write(context['descriptor'], value)
            write(context['source_spans'], dict(spans=source_spans(value, kernels, modules('owner'), modules('contracts'))))
            print(f'{n}/{len(membership["contexts"])} {context["context_id"]}', flush=True)
    finally:
        kernels.close()
    print(json.dumps(dict(questions=len(membership['jobs']), histories=len(membership['contexts']))), flush=True)


def write(relative, value):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
