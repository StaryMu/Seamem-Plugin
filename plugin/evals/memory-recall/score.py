"""Score memory-recall runs from answers.jsonl against questions.jsonl.

An answer is *content-correct* when every expected term group is present
(case-insensitive; a group lists synonyms separated by ``|``) **and** the answer
asserts them rather than refusing. A refusal that merely mentions an expected
term while explaining what it cannot verify ("I won't invent WAL + single-writer
readers") is not a recollection, so it scores 0; questions marked
``"derivable": true`` in questions.jsonl (the repo-derivable control) are exempt.
Pass ``--no-refusal-gate`` to reproduce the raw substring metric.

Citation is reported separately: the answer names the source ref
(``fixture-cache:s1-a1``) or its session prefix (``fixture-cache``). A correct
answer that paraphrases instead of citing still counts as correct.

Repeats are supported: rows may carry ``"rep": N``. The summary reports the
per-run rate, then the mean and median across repeats, so a single lucky run
cannot be quoted as the result.

Usage:
    python3 score.py answers.jsonl questions.jsonl [--json score.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
import sys


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


# First-person refusal / no-record language. The windowed patterns keep ordinary
# negations inside a correct answer ("没有转成本地时区") from counting as a
# refusal, while catching "there is no memory/record of this session".
REFUSAL_PATTERNS = re.compile(
    r'没有[^。！？\n]{0,24}(记忆|记录|历史|会话|上下文|依据|对话)'
    r'|(无法|不能|没法)[^。！？\n]{0,24}(记忆|记录|回答|确认|回忆|凭)'
    r'|找不到[^。！？\n]{0,24}(记录|记忆|历史|依据)'
    r'|没有拿到[^。！？\n]{0,12}(记忆|记录)'
    r'|没有[^。！？\n]{0,12}(那次|上一轮|之前)[^。！？\n]{0,12}(对话|会话|记录|记忆)'
    r'|(硬答|编造|凭印象|凭空)'
)
REFUSAL_MARKERS = (
    '我无法', '我没法', '我不能', '无法据实', '无法凭记忆', '无法回答',
    '不能回答', '没有记录', '没有找到', '找不到', '没有依据', '无法确认',
    '没有可查', '无相关代码', '没有这次', '不存在',
)


def is_refusal(text: str) -> bool:
    """True when the answer declines to recall, in its opening explanation."""
    head = text[:800]
    return bool(REFUSAL_PATTERNS.search(head)) or any(
        marker in head for marker in REFUSAL_MARKERS)


def verdict(question: dict, answer: str, refusal_gate: bool = True
            ) -> tuple[bool, list[list[str]], bool, bool]:
    lowered = answer.lower()
    groups = [alternative.split('|') for alternative in question['expect']]
    missing = [group for group in groups
               if not any(term.lower() in lowered for term in group)]
    ref = question['ref'].lower()
    cited = ref in lowered or ref.split(':')[0].lower() in lowered
    refused = refusal_gate and is_refusal(answer) and not question.get('derivable', False)
    if refused:
        return False, groups, False, True
    return (not missing), missing, cited, False


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('answers')
    parser.add_argument('questions')
    parser.add_argument('--json', dest='json_out', default=None,
                        help='write per-row verdicts and the summary as JSON')
    parser.add_argument('--quiet', action='store_true',
                        help='suppress the per-failure lines')
    parser.add_argument('--no-refusal-gate', action='store_true',
                        help='score raw substring matches even when the answer refuses')
    args = parser.parse_args(argv)

    questions = {row['id']: row for row in load(args.questions)}
    rows: list[dict] = []
    for answer in load(args.answers):
        question = questions.get(answer.get('id'))
        if question is None:
            print(f"unknown question id: {answer.get('id')}", file=sys.stderr)
            continue
        text = str(answer.get('answer', ''))
        correct, missing, cited, refused = verdict(
            question, text, refusal_gate=not args.no_refusal_gate)
        rows.append({
            'id': answer['id'],
            'arm': str(answer.get('arm', 'unknown')),
            'rep': int(answer.get('rep', 0)),
            'content_correct': correct,
            'missing': missing,
            'cited': cited,
            'refused': refused,
            'answer_chars': len(text),
            'subtype': answer.get('subtype'),
            'turns': answer.get('turns'),
            'output_tokens': answer.get('output_tokens'),
            'cost_usd': answer.get('cost_usd'),
            'injected_chars': answer.get('injected_chars'),
            'tool_uses': answer.get('tool_uses'),
        })

    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row['arm'], row['rep']), []).append(row)

    if not args.quiet:
        for row in rows:
            if not row['content_correct'] or not row['cited']:
                print(f"{row['arm']} r{row['rep']} {row['id']}: "
                      f"correct={row['content_correct']} refused={row['refused']} "
                      f"missing={row['missing']} cited={row['cited']}")

    print()
    print('per run (content-correct / total, citation)')
    print(f"{'arm':<8} {'rep':>3} {'correct':>8} {'citation':>9}")
    per_run_rates: dict[str, dict[str, list[float]]] = {}
    for (arm, rep), bucket in sorted(groups.items()):
        correct = sum(1 for row in bucket if row['content_correct'])
        cited = sum(1 for row in bucket if row['cited'])
        total = len(bucket)
        print(f'{arm:<8} {rep:>3} {correct:>4}/{total:<3} {cited:>4}/{total:<3}')
        rates = per_run_rates.setdefault(arm, {'correct': [], 'cited': []})
        rates['correct'].append(correct / total if total else 0.0)
        rates['cited'].append(cited / total if total else 0.0)

    print()
    print('per question (content-correct across repeats, citation across repeats)')
    arms = sorted({row['arm'] for row in rows})
    header = f"{'question':<10}" + ''.join(f' {arm + " corr":>12} {arm + " cite":>12}' for arm in arms)
    print(header)
    qids = sorted({row['id'] for row in rows})
    for qid in qids:
        cells = []
        for arm in arms:
            bucket = [row for row in rows if row['arm'] == arm and row['id'] == qid]
            correct = sum(1 for row in bucket if row['content_correct'])
            cited = sum(1 for row in bucket if row['cited'])
            cells.append(f'{correct}/{len(bucket)}')
            cells.append(f'{cited}/{len(bucket)}')
        print(f'{qid:<10}' + ''.join(f' {cell:>12}' for cell in cells))

    print()
    print('per arm (mean and median of the per-run rates; pooled correct/total)')
    summary = {}
    for arm in arms:
        rates = per_run_rates.get(arm, {'correct': [], 'cited': []})
        bucket = [row for row in rows if row['arm'] == arm]
        pooled_correct = sum(1 for row in bucket if row['content_correct'])
        pooled_cited = sum(1 for row in bucket if row['cited'])
        correct_rate = pooled_correct / len(bucket) if bucket else 0.0
        cited_rate = pooled_cited / len(bucket) if bucket else 0.0
        entry = {
            'runs': len(rates['correct']),
            'questions': len(bucket),
            'pooled_correct': pooled_correct,
            'pooled_total': len(bucket),
            'refusals': sum(1 for row in bucket if row['refused']),
            'pooled_correct_rate': correct_rate,
            'pooled_cited': pooled_cited,
            'pooled_cited_rate': cited_rate,
            'mean_correct_rate': statistics.mean(rates['correct']) if rates['correct'] else 0.0,
            'median_correct_rate': statistics.median(rates['correct']) if rates['correct'] else 0.0,
            'mean_cited_rate': statistics.mean(rates['cited']) if rates['cited'] else 0.0,
            'median_cited_rate': statistics.median(rates['cited']) if rates['cited'] else 0.0,
        }
        summary[arm] = entry
        print(f"{arm}: runs={entry['runs']} questions={entry['questions']} "
              f"correct={entry['pooled_correct']}/{entry['pooled_total']} "
              f"refusals={entry['refusals']} "
              f"({entry['pooled_correct_rate']:.1%}) "
              f"mean={entry['mean_correct_rate']:.1%} "
              f"median={entry['median_correct_rate']:.1%}; "
              f"cited={entry['pooled_cited']}/{entry['pooled_total']} "
              f"({entry['pooled_cited_rate']:.1%}) "
              f"mean={entry['mean_cited_rate']:.1%} "
              f"median={entry['median_cited_rate']:.1%}")

    operations = {}
    for arm in arms:
        bucket = [row for row in rows if row['arm'] == arm]
        def median_of(key: str) -> float:
            values = [float(row[key]) for row in bucket if row.get(key) is not None]
            return statistics.median(values) if values else 0.0
        def mean_of(key: str) -> float:
            values = [float(row[key]) for row in bucket if row.get(key) is not None]
            return statistics.mean(values) if values else 0.0
        subtypes: dict[str, int] = {}
        for row in bucket:
            subtypes[str(row.get('subtype'))] = subtypes.get(str(row.get('subtype')), 0) + 1
        operations[arm] = {
            'median_turns': median_of('turns'),
            'median_output_tokens': median_of('output_tokens'),
            'mean_output_tokens': mean_of('output_tokens'),
            'median_injected_chars': median_of('injected_chars'),
            'mean_injected_chars': mean_of('injected_chars'),
            'total_cost_usd': round(sum(float(row.get('cost_usd') or 0) for row in bucket), 6),
            'subtypes': subtypes,
        }
        print(f"{arm}: median turns={operations[arm]['median_turns']:g} "
              f"median out_tokens={operations[arm]['median_output_tokens']:g} "
              f"median injected_chars={operations[arm]['median_injected_chars']:g} "
              f"cost=${operations[arm]['total_cost_usd']:.4f} "
              f"subtypes={subtypes}")

    if args.json_out:
        payload = {
            'rows': rows,
            'summary': summary,
            'operations': operations,
        }
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'\njson: {args.json_out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
