"""Aggregate SR and task-averaged GcS over an explicit task set."""
import argparse
from ..paths import configure_root
from fractions import Fraction
from pathlib import Path

from .common import canonical_id, category, definitions, read, write

KNOWN = {'completed', 'failed'}
UNKNOWN = {'evidence_insufficient', 'definition_unresolved', 'not_recomputed'}


def aggregate(rows, task_ids=None):
    defs = definitions()
    selected = set(defs) if task_ids is None else {canonical_id(t) for t in task_ids}
    if not selected:
        raise ValueError('The task set must not be empty')
    indexed = {}
    for original in rows:
        tid = canonical_id(original['task_id'])
        if tid in indexed:
            raise ValueError('Duplicate task result: ' + tid)
        indexed[tid] = original
    prepared = []
    for tid in sorted(selected):
        d, row = defs[tid], indexed.get(tid, {})
        ids = {u['id'] for u in d['milestones']}
        statuses = row.get('units') or {}
        if set(statuses) - ids:
            raise ValueError('Unexpected subtask IDs: ' + tid)
        if not set(statuses.values()) <= KNOWN | UNKNOWN:
            raise ValueError('Invalid subtask verdict: ' + tid)
        success = row.get('task_success')
        if success is not None and not isinstance(success, bool):
            raise ValueError('Task success must be boolean or null: ' + tid)
        done = sum(statuses.get(i) == 'completed' for i in ids)
        failed = sum(statuses.get(i) == 'failed' for i in ids)
        prepared.append(dict(task_id=tid, category=category(d['task_type']),
            task_type=d['task_type'], scene=d['scene'], task_success=success,
            completed=done, failed=failed, unknown=len(ids) - done - failed, total=len(ids)))

    def summarize(items):
        n = len(items)
        success = sum(r['task_success'] is True for r in items)
        scored = sum(r['task_success'] is not None for r in items)
        lower = sum((Fraction(r['completed'], r['total']) for r in items), Fraction()) / n
        upper = sum((Fraction(r['completed'] + r['unknown'], r['total']) for r in items), Fraction()) / n
        unknown = sum(r['unknown'] for r in items)
        return dict(tasks=n, scored_tasks=scored, successful_tasks=success,
            unscored_tasks=n - scored, success_rate=100 * success / n if scored == n else None,
            sr_bounds=[100 * success / n, 100 * (success + n - scored) / n],
            scored_spans=sum(r['total'] for r in items), unknown_spans=unknown,
            gcs=100 * float(lower) if unknown == 0 else None,
            gcs_bounds=[100 * float(lower), 100 * float(upper)],
            gcs_scored_tasks=sum(r['unknown'] == 0 for r in items))

    return dict(summary=summarize(prepared),
        by_category={c: summarize([r for r in prepared if r['category'] == c])
                     for c in sorted({r['category'] for r in prepared})},
        by_scene={s: summarize([r for r in prepared if r['scene'] == s])
                  for s in sorted({r['scene'] for r in prepared})},
        per_task=prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task-id', action='append', help='Repeat to select an explicit subset.')
    parser.add_argument('--benchmark-root', type=Path)
    args = parser.parse_args()
    configure_root(args.benchmark_root)
    data = read(args.scores)
    result = aggregate(data['rows'] if isinstance(data, dict) else data, args.task_id)
    write(args.output, result)
    import json
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
